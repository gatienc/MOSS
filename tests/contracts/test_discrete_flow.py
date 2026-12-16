"""Numerical contracts for discrete segmentation flow matching."""

import math

import pytest
import torch
from torch import Tensor, nn

from super_resolved_prediction.models.flow_matching.components.discrete_flow import (
    classes_to_state,
    discrete_corrector_sample,
    discrete_euler_sample,
    discrete_flow_loss,
    mixture_state,
    sample_target_classes,
    sample_uniform_state,
)
from super_resolved_prediction.models.flow_matching.components.flow_heads import (
    BinarySegmentationFlowHead,
    SegmentationFlowHead,
)


class ConstantEndpoint(nn.Module):
    """Return fixed categorical endpoint logits and record evaluated times."""

    def __init__(self, logits: Tensor) -> None:
        super().__init__()
        self.logits = nn.Parameter(logits)
        self.times: list[Tensor] = []

    def forward(self, state: Tensor, time: Tensor) -> Tensor:
        self.times.append(time.detach().cpu())
        return self.logits.expand(time.shape[0], -1, *state.shape[-2:])


def test_uniform_multiclass_states_are_one_hot() -> None:
    head = SegmentationFlowHead(num_classes=3)
    state = sample_uniform_state(
        head, torch.zeros(2, 3, 4, 5), generator=torch.Generator().manual_seed(3)
    )

    assert state.shape == (2, 3, 4, 5)
    assert torch.all((state == 0) | (state == 1))
    torch.testing.assert_close(state.sum(dim=1), torch.ones(2, 4, 5))


def test_coarse_target_sampling_preserves_local_class_proportions() -> None:
    head = SegmentationFlowHead(num_classes=2, ignore_index=2)
    target = torch.empty(1, 2, 64, 64)
    target[:, 0].fill_(0.25)
    target[:, 1].fill_(0.75)
    valid = torch.ones(1, 64, 64, dtype=torch.bool)

    classes = sample_target_classes(
        head, target, valid, generator=torch.Generator().manual_seed(12)
    )

    assert classes.float().mean() == pytest.approx(0.75, abs=0.03)


def test_coarse_binary_target_sampling_preserves_foreground_probability() -> None:
    head = BinarySegmentationFlowHead()
    target = torch.full((1, 64, 64), 0.75)
    valid = torch.ones(1, 64, 64, dtype=torch.bool)

    classes = sample_target_classes(
        head, target, valid, generator=torch.Generator().manual_seed(12)
    )

    assert classes.float().mean() == pytest.approx(0.75, abs=0.03)


def test_mixture_path_keeps_noise_at_zero_and_target_at_one() -> None:
    head = SegmentationFlowHead(num_classes=3, ignore_index=3)
    initial = classes_to_state(head, torch.tensor([[[0, 1]], [[2, 1]]]))
    target = torch.tensor([[[2, 2]], [[1, 0]]])
    valid = torch.ones(2, 1, 2, dtype=torch.bool)

    state = mixture_state(
        head,
        initial,
        target,
        valid,
        torch.tensor([0.0, 1.0]),
        generator=torch.Generator().manual_seed(4),
    )

    torch.testing.assert_close(state[0], initial[0])
    torch.testing.assert_close(state[1], classes_to_state(head, target)[1])


def test_discrete_x_loss_is_the_plain_endpoint_cross_entropy() -> None:
    """Every sample contributes equally, whatever its mixture weight.

    Times zero and one make ``mixture_state`` deterministic: item one keeps its uniform source
    class one and item two sits on its target class one.
    """
    head = SegmentationFlowHead(num_classes=2, ignore_index=2)
    source = classes_to_state(head, torch.tensor([[1], [0]]))
    target = torch.tensor([[0], [1]])
    valid = torch.ones(2, 1, dtype=torch.bool)

    class ConstantLogits(nn.Module):
        def forward(self, state: Tensor, time: Tensor) -> Tensor:
            return torch.tensor([[[2.0], [-1.0]], [[2.0], [-1.0]]])

    loss = discrete_flow_loss(
        ConstantLogits(), head, source, target, valid, torch.tensor([0.0, 1.0])
    )

    # Item one predicts class one against target zero, item two matches target one.
    first = math.log(1.0 + math.exp(-3.0))
    second = math.log(math.exp(3.0) + 1.0)
    torch.testing.assert_close(loss, torch.tensor((first + second) / 2))


def test_discrete_loss_ignores_void_pixels() -> None:
    head = SegmentationFlowHead(num_classes=2, ignore_index=2)
    target = torch.tensor([[[0, 1, 2]]])
    valid = target.ne(2)
    model = ConstantEndpoint(torch.tensor([[[[0.5]], [[-0.5]]]]))

    loss = discrete_flow_loss(
        model,
        head,
        classes_to_state(head, torch.tensor([[[1, 0, 1]]])),
        target,
        valid,
        torch.tensor([0.5]),
        generator=torch.Generator().manual_seed(9),
    )
    loss.backward()

    assert model.logits.grad is not None
    expected = torch.nn.functional.cross_entropy(
        model.logits.expand(1, -1, 1, 3), target, ignore_index=2
    )
    torch.testing.assert_close(loss, expected)


def test_discrete_sampler_finishes_with_endpoint_draw() -> None:
    head = SegmentationFlowHead(num_classes=3)
    model = ConstantEndpoint(torch.tensor([[[[-100.0]], [[100.0]], [[-100.0]]]]))
    states: list[Tensor] = []
    times: list[Tensor] = []

    result = discrete_euler_sample(
        model,
        head,
        classes_to_state(head, torch.tensor([[[0]]])),
        steps=3,
        # The sampler intentionally accepts callbacks whose tuple result is ignored.
        on_state=lambda state, time: (states.append(state.clone()), times.append(time.clone())),  # ty: ignore[invalid-argument-type]
        generator=torch.Generator().manual_seed(1),
    )

    assert len(states) == 4
    torch.testing.assert_close(torch.stack(times), torch.linspace(0.0, 1.0, 4))
    assert len(model.times) == 3
    assert torch.cat(model.times).max().item() == pytest.approx(2 / 3)
    assert torch.equal(result.argmax(dim=1), torch.ones(1, 1, 1, dtype=torch.long))


def test_binary_discrete_sampler_returns_binary_states() -> None:
    head = BinarySegmentationFlowHead()
    model = ConstantEndpoint(torch.full((1, 1, 1, 1), 100.0))
    result = discrete_euler_sample(
        model,
        head,
        torch.zeros(2, 1, 3, 3),
        steps=2,
        generator=torch.Generator().manual_seed(1),
    )

    assert torch.all(result == 1)


def test_argmax_last_sampler_reads_out_the_endpoint_mode() -> None:
    """With ``argmax_last=True`` every pixel keeps the most probable class at the last step."""
    head = SegmentationFlowHead(num_classes=3)
    # Endpoint posterior: class 0 at 0.4, class 1 at 0.35, class 2 at 0.25 → mode is class 0,
    # while a stochastic draw picks class 1 or 2 with probability 0.6.
    logits = torch.log(torch.tensor([0.4, 0.35, 0.25])).reshape(1, 3, 1, 1)
    model = ConstantEndpoint(logits)
    state0 = classes_to_state(head, torch.zeros(1, 1, 1, dtype=torch.long))

    draws = [
        discrete_euler_sample(
            model,
            head,
            state0,
            steps=1,
            argmax_last=False,
            generator=torch.Generator().manual_seed(i),
        )
        .argmax(dim=1)
        .item()
        for i in range(20)
    ]
    assert set(draws) != {0}, "stochastic read-out must not collapse to the mode"
    decoded = discrete_euler_sample(model, head, state0, steps=1, argmax_last=True)
    assert decoded.shape == state0.shape
    assert decoded.argmax(dim=1).item() == 0
    assert decoded.argmax(dim=1).item() in draws


@pytest.mark.parametrize("strength", [0.0, 10.0])
def test_corrector_sampler_visits_every_grid_time_and_reads_out_the_mode(strength: float) -> None:
    head = SegmentationFlowHead(num_classes=3)
    model = ConstantEndpoint(torch.tensor([[[[-100.0]], [[100.0]], [[-100.0]]]]))
    times: list[float] = []

    result = discrete_corrector_sample(
        model,
        head,
        classes_to_state(head, torch.zeros(2, 4, 4, dtype=torch.long)),
        steps=4,
        on_state=lambda state, time: times.append(float(time)),
        generator=torch.Generator().manual_seed(1),
        strength=strength,
    )

    assert times == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    model_times = torch.cat(model.times)
    assert model_times.max().item() == pytest.approx(0.75, abs=1e-6)
    assert (len(model.times) == 3 + 1) if strength == 0.0 else (len(model.times) > 4)
    assert torch.equal(result.argmax(dim=1), torch.ones(2, 4, 4, dtype=torch.long))
