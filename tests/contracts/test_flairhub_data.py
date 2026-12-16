"""FLAIR-HUB temporal subset and collation contracts."""

from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from super_resolved_prediction.datamodules.flairhub import FLAIRHUBTransforms
from super_resolved_prediction.datasets.flairhub import FLAIRHUB, FlairSample
from super_resolved_prediction.utils.dataset import pad_time_series_collate
from tests.helpers.flairhub import write_flairhub_fixture


def _sample(frames: int) -> FlairSample:
    """S2 frame ``t`` holds the value ``(t + 1) * 10000`` (1 after the /10000 normalization)."""
    s2 = torch.arange(1, frames + 1, dtype=torch.float32).mul(10000.0)
    dates = np.datetime64("2021-01-01") + np.arange(frames).astype("timedelta64[D]")
    sample: dict[str, Any] = {
        "s2": s2.view(frames, 1, 1, 1).expand(frames, 10, 4, 4).clone(),
        "date_s2": dates,
        "target": torch.zeros(1, 20, 20, dtype=torch.long),
    }
    return cast(FlairSample, sample)


def test_train_frames_keep_a_dated_s2_subset_and_evenly_spaced_val_dates() -> None:
    """Training keeps ``train_frames`` random S2 frames in date order, validation
    ``train_frames`` evenly spaced ones, and the uncapped test transform every frame."""
    train = FLAIRHUBTransforms(train=True, train_frames=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        sample = train(_sample(100))

    offsets = sample["temporal_enc_s2"]
    assert sample["s2"].shape[0] == offsets.shape[0] == 32
    assert torch.equal(offsets, offsets.sort().values)
    # Frame t was acquired t days after the reference date and holds the value t + 1.
    torch.testing.assert_close(sample["s2"][:, 0, 0, 0], offsets + 1.0)

    assert train(_sample(25))["s2"].shape[0] == 25
    val = FLAIRHUBTransforms(train=False, train_frames=32)(_sample(100))
    expected = torch.linspace(0, 99, 32).round()
    torch.testing.assert_close(val["temporal_enc_s2"], expected)
    torch.testing.assert_close(val["s2"][:, 0, 0, 0], expected + 1.0)
    assert FLAIRHUBTransforms(train=False)(_sample(100))["s2"].shape[0] == 100


def test_collate_pads_to_at_least_pad_t() -> None:
    """Training batches pad to ``pad_t`` even when every series is shorter."""
    samples = [
        {
            "s2": torch.ones(n, 10, 4, 4),
            "temporal_enc_s2": torch.arange(n, dtype=torch.float32),
            "target": torch.zeros(20, 20, dtype=torch.long),
        }
        for n in (3, 5)
    ]
    assert pad_time_series_collate(samples)["s2"].shape[1] == 5
    batch = pad_time_series_collate(samples, pad_t=8)
    assert batch["s2"].shape == (2, 8, 10, 4, 4)
    assert batch["temporal_enc_s2"][0, 3:].eq(-1).all()
    assert batch["temporal_enc_s2"][1, 5:].eq(-1).all()
    assert torch.count_nonzero(batch["s2"][1, 5:]) == 0


def test_land_cover_ignores_ambiguous_cosia_classes(tmp_path: Path) -> None:
    """Raw COSIA labels 15-18 load as the ignored -100; labels 0-14 are unchanged."""
    root = write_flairhub_fixture(tmp_path)
    dataset = FLAIRHUB(root, domain_years={"D004": ["2021"]})
    with rasterio.open(dataset.files[0]["target"]) as f:
        raw = torch.from_numpy(f.read(1)).long()
    assert raw.max() == 18 and raw.min() == 0
    expected = raw.masked_fill(raw >= 15, -100)
    assert torch.equal(dataset[0]["target"], expected)


def test_date_lookups_cover_the_split_patches(tmp_path: Path) -> None:
    root = write_flairhub_fixture(tmp_path)
    dataset = FLAIRHUB(root, domain_years={"D004": ["2021"]})
    assert dataset._dates.keys() == {f["patch_id"] for f in dataset.files}
    assert dataset.cmap.N == len(dataset.classes) == 15
    sample = dataset[0]
    dates = sample["date_s2"]
    assert len(dates) > 1 and (dates[1:] > dates[:-1]).all()
    plt.close(dataset.plot(sample))
    pred_sample = cast(
        FlairSample,
        {
            **sample,
            "target": torch.zeros_like(sample["target"]),
            "prediction": torch.ones_like(sample["target"]),
        },
    )
    fig = dataset.plot(pred_sample, show_titles=False)
    legend = fig.axes[-1].get_legend()
    assert legend is not None
    assert {text.get_text() for text in legend.get_texts()} == {
        dataset.classes[0],
        dataset.classes[1],
    }
    plt.close(fig)
