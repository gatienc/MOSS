"""MOSS encoder: fine output grid, Lucas–Kanade registration, and padding/compile contracts."""

import pytest
import torch
import torch.nn.functional as F

from super_resolved_prediction.models.moss.components.aligner import (
    LucasKanadeAlign,
    Registration,
    lucas_kanade,
    translate,
)
from super_resolved_prediction.models.moss.components.moss import MOSS
from super_resolved_prediction.models.moss.components.utae_model import UTAEModel

C = 10  # every Sentinel-2 band, so the Gauss–Newton registration finds its 10 m bands

REGISTRATIONS: list[Registration] = ["projected", "gauss_newton", "none"]


def _moss(fine_scale: float = 2.0, registration: Registration = "none") -> MOSS:
    """Small 3-stage MOSS."""
    torch.manual_seed(0)
    return MOSS(
        input_dim=C,
        input_width=8,
        fine_width=8,
        utae_encoder_widths=[8, 8],
        utae_decoder_widths=[8, 8],
        n_head=2,
        d_model=8,
        d_k=2,
        fine_scale=fine_scale,
        registration=registration,
    ).eval()


def _series(t: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    days = torch.randperm(365, generator=generator)[:t].sort().values.float()
    return torch.rand(1, t, C, 8, 8, generator=generator), days[None]


def _padded_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A 3-date series collated with a 6-date one (zero frames, -1 days), and it alone."""
    input, days = _series(3)
    longer, longer_days = _series(6, seed=1)
    batch = torch.cat([torch.cat([input, torch.zeros(1, 3, C, 8, 8)], dim=1), longer])
    batch_days = torch.cat([torch.cat([days, torch.full((1, 3), -1.0)], dim=1), longer_days])
    return batch, batch_days, input, days


@pytest.mark.parametrize(
    ("fine_scale", "expected"), [(2.0, (14, 18)), (4 / 3, (9, 12)), (4.0, (28, 36))]
)
def test_features_are_on_the_output_grid(fine_scale: float, expected: tuple[int, int]) -> None:
    """``UTAEModel`` pads odd inputs for the fine grid and crops to the input extent times scale."""
    model = UTAEModel(_moss(fine_scale))
    with torch.no_grad():
        features = model.get_features(torch.rand(2, 4, C, 7, 9), torch.arange(4.0).expand(2, -1))
    assert features.shape == (2, 8, *expected)


@pytest.mark.parametrize(
    ("fine_scale", "size", "padded"), [(2.0, 10, 10), (2.0, 7, 8), (4 / 3, 7, 9), (4.0, 7, 7)]
)
def test_input_is_padded_only_when_the_output_grid_needs_it(
    fine_scale: float, size: int, padded: int
) -> None:
    """3 stages need an output grid divisible by 4: at 5 m, a 10 px input (20 px) is not padded."""
    model = UTAEModel(_moss(fine_scale))
    shapes = []
    model.encoder.register_forward_pre_hook(lambda _, args: shapes.append(args[0].shape[-1]))
    with torch.no_grad():
        model.get_features(torch.rand(1, 3, C, size, size), torch.arange(3.0)[None])
    assert shapes == [padded]


@pytest.mark.parametrize("registration", REGISTRATIONS)
def test_sample_output_does_not_depend_on_batch_padding(registration: Registration) -> None:
    utae = _moss(registration=registration)
    batch, batch_days, input, days = _padded_batch()
    with torch.no_grad():
        torch.testing.assert_close(
            utae(batch, temporal_embedding=batch_days)[:1],
            utae(input, temporal_embedding=days),
        )


@pytest.mark.parametrize("registration", REGISTRATIONS)
def test_placeholder_date_inside_the_series_changes_no_output(registration: Registration) -> None:
    utae = _moss(registration=registration)
    input, days = _series(6)
    with_placeholder = torch.cat([input[:, :3], torch.zeros(1, 1, C, 8, 8), input[:, 3:]], dim=1)
    placeholder_days = torch.cat([days[:, :3], days[:, 2:3] + 1, days[:, 3:]], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(
            utae(with_placeholder, temporal_embedding=placeholder_days),
            utae(input, temporal_embedding=days),
        )


@pytest.mark.parametrize("registration", REGISTRATIONS)
@pytest.mark.parametrize("training", [False, True])
def test_encoder_compiles_to_one_graph_on_a_padded_batch(
    training: bool, registration: Registration
) -> None:
    """A GroupNorm MOSS branches on no tensor value, so ``torch.compile`` has no breaks."""
    utae = _moss(registration=registration).train(training)
    batch, batch_days, _, _ = _padded_batch()

    explanation = torch._dynamo.explain(utae)(batch, temporal_embedding=batch_days)

    assert explanation.graph_break_count == 0, explanation.break_reasons


@pytest.mark.parametrize("registration", ["projected", "none"])
def test_compiled_encoder_trains_on_a_changing_batch_size(registration: Registration) -> None:
    """A second batch size (the last, smaller batch of an epoch) must not break the backward."""
    utae = _moss(registration=registration).train()
    utae.compile()
    for batch_size in (3, 2):
        series = torch.rand(batch_size, 4, C, 8, 8)
        days = torch.arange(4).float().repeat(batch_size, 1)
        utae(series, temporal_embedding=days).sum().backward()


def test_zero_translation_is_exact_under_bf16_autocast() -> None:
    """Fine-grid sampling coordinates stay in float32, so a zero shift keeps every pixel."""
    frames = torch.zeros(1, 1, 256, 256, dtype=torch.bfloat16)
    frames[..., ::2] = 1.0  # one-pixel stripes: any coordinate error mixes 0 and 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        translated = translate(frames, torch.zeros(1, 2, dtype=torch.bfloat16))
    assert translated.dtype == torch.bfloat16
    torch.testing.assert_close(translated, frames)


def test_lucas_kanade_features_solve_for_a_known_shift() -> None:
    """The normal equations built from the fixed features recover a small sub-pixel shift."""
    torch.manual_seed(0)
    ref = F.avg_pool2d(torch.rand(1, 3, 72, 72), 5, stride=1)[..., 8:-8, 8:-8]  # smooth, no border
    shift = torch.tensor([[0.3, -0.2]])  # (dy, dx)
    frame = translate(ref, shift)
    c = ref.shape[1]
    features = LucasKanadeAlign(channels=c).features(frame[:, None], ref)
    rgx, rgy, gxx, gyy, gxy = features.view(5, c).sum(1)
    dx, dy = torch.linalg.solve(
        torch.stack([torch.stack([gxx, gxy]), torch.stack([gxy, gyy])]), -torch.stack([rgx, rgy])
    )
    torch.testing.assert_close(torch.stack([dy, dx]), shift[0], atol=0.03, rtol=0)


def test_gauss_newton_lucas_kanade_recovers_a_known_shift() -> None:
    """The iterations recover a shift that one linearized step misses by more than the tolerance."""
    torch.manual_seed(0)
    ref = F.avg_pool2d(torch.rand(1, 4, 72, 72), 5, stride=1)[..., 8:-8, 8:-8]  # smooth, no border
    shift = torch.tensor([[0.6, -0.9]])  # (dy, dx)
    shifts = lucas_kanade(translate(ref, shift)[:, None], ref)
    torch.testing.assert_close(shifts, -shift, atol=0.01, rtol=0)
