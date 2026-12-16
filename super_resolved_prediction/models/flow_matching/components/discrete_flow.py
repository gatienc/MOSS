"""Discrete categorical states and sampling for segmentation flow matching."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from super_resolved_prediction.models.flow_matching.components.flow_heads import (
    BinarySegmentationFlowHead,
    SegmentationFlowHead,
)

SegmentationHead = BinarySegmentationFlowHead | SegmentationFlowHead
FlowModel = Callable[[Tensor, Tensor], Tensor]
StateCallback = Callable[[Tensor, Tensor], None]


def _draw_classes(
    head: SegmentationHead,
    probabilities: Tensor,
    valid: Tensor | None,
    *,
    generator: torch.Generator | None,
) -> Tensor:
    """Draw one Bernoulli or multinomial class per pixel.

    When ``valid`` is given, invalid pixels get probability one on class zero so the multinomial
    draw stays well defined; callers mask those pixels.
    """
    if head.channels == 1:
        foreground = probabilities if probabilities.ndim == 3 else probabilities[:, 0]
        return torch.bernoulli(foreground, generator=generator).long()
    if valid is not None:
        probabilities = probabilities.clone()
        probabilities[:, 0].masked_fill_(~valid, 1.0)
    flat = probabilities.movedim(1, -1).reshape(-1, head.num_classes)
    shape = probabilities.shape[:1] + probabilities.shape[-2:]
    return torch.multinomial(flat, 1, generator=generator).reshape(shape)


def sample_target_classes(
    head: SegmentationHead,
    target: Tensor,
    valid: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return one categorical target class at every valid pixel.

    Native integer targets already contain hard classes. Pooled working grids contain floating-
    point class proportions, so this function samples one class from each pixel's local
    distribution.
    """
    if not target.is_floating_point():
        return target
    classes = _draw_classes(head, target, valid, generator=generator)
    return classes.masked_fill(~valid, head.ignore_index)


def classes_to_state(head: SegmentationHead, classes: Tensor) -> Tensor:
    """Encode integer classes as one binary or one-hot flow state."""
    classes = classes.clamp(0, head.num_classes - 1)
    if head.channels == 1:
        return classes[:, None].float()
    return F.one_hot(classes, head.num_classes).movedim(-1, 1).float()


def sample_uniform_state(
    head: SegmentationHead,
    source: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample independent uniform classes on the flow grid."""
    classes = torch.randint(
        head.num_classes,
        source.shape[:1] + source.shape[-2:],
        device=source.device,
        generator=generator,
    )
    return classes_to_state(head, classes)


def mixture_state(
    head: SegmentationHead,
    initial: Tensor,
    target: Tensor,
    valid: Tensor,
    kappa: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample the linear discrete mixture path between noise and target classes.

    ``kappa`` holds the per-sample mixture weight: each pixel switches to the target class with
    probability ``kappa``.
    """
    target_state = classes_to_state(head, target)
    select_target = (
        torch.rand(valid.shape, device=initial.device, generator=generator) < kappa[:, None, None]
    )
    select_target &= valid
    return torch.where(select_target[:, None], target_state, initial)


def discrete_flow_loss(
    flow_model: FlowModel,
    head: SegmentationHead,
    initial: Tensor,
    target: Tensor,
    valid: Tensor,
    kappa: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Endpoint cross-entropy over a discrete mixture state (Gat et al., 2024, Eq.

    28).
    """
    state = mixture_state(head, initial, target, valid, kappa, generator=generator)
    values = head.x_loss_values(flow_model(state, kappa), target, valid)
    return values.masked_select(valid).sum() / valid.sum().clamp_min(1)


def _sample_endpoint_state(
    head: SegmentationHead,
    probabilities: Tensor,
    *,
    generator: torch.Generator | None,
    argmax: bool = False,
) -> Tensor:
    """Draw a valid discrete state from endpoint probabilities.

    With ``argmax`` the per-pixel mode replaces the categorical draw, so every pixel keeps its most
    probable class instead of being rounded stochastically.
    """
    if argmax:
        if head.channels == 1:
            foreground = probabilities if probabilities.ndim == 3 else probabilities[:, 0]
            classes = (foreground >= 0.5).long()
        else:
            classes = probabilities.argmax(dim=1)
        return classes_to_state(head, classes)
    classes = _draw_classes(head, probabilities, None, generator=generator)
    return classes_to_state(head, classes)


@torch.inference_mode()
def discrete_euler_sample(
    model: FlowModel,
    head: SegmentationHead,
    initial: Tensor,
    *,
    steps: int,
    on_state: StateCallback | None = None,
    generator: torch.Generator | None = None,
    argmax_last: bool = True,
) -> Tensor:
    """Sample a discrete flow with categorical Euler updates on a uniform mixture-weight grid.

    Intermediate steps propose classes stochastically with mixture-weight rounding, exactly as in
    the paper's generative sampler. The last step has unit mixture weight and reads out the
    predicted endpoint distribution: as the per-pixel mode with ``argmax_last=True`` (the MAP
    read-out used for segmentation evaluation, the default), or stochastically with
    ``argmax_last=False``.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    times = torch.linspace(0.0, 1.0, steps + 1, device=initial.device)
    state = initial.float().clone()
    amp_dtype = torch.bfloat16 if initial.device.type == "cuda" else torch.float32
    if on_state is not None:
        on_state(state, times[0])
    for index, start in enumerate(times[:-1]):
        end = times[index + 1]
        time = start.expand(state.shape[0])
        with torch.autocast(
            device_type=initial.device.type,
            dtype=amp_dtype,
            enabled=initial.device.type == "cuda",
        ):
            probabilities = head.prediction(model(state, time))
        mixture_weight = (end - start) / (1.0 - start)
        if mixture_weight < 1.0:
            proposal = _sample_endpoint_state(
                head, probabilities, generator=generator, argmax=False
            )
            replace = (
                torch.rand(
                    state.shape[:1] + state.shape[-2:], device=state.device, generator=generator
                )
                < mixture_weight
            )
            state = torch.where(replace[:, None], proposal, state)
        else:
            # Unit mixture weight: the endpoint read-out. With ``argmax_last`` this is the
            # per-pixel mode of the predicted posterior instead of a categorical draw.
            state = _sample_endpoint_state(
                head, probabilities, generator=generator, argmax=argmax_last
            )
        if on_state is not None:
            on_state(state, end)
    return state


@torch.inference_mode()
def discrete_corrector_sample(
    model: FlowModel,
    head: SegmentationHead,
    initial: Tensor,
    *,
    steps: int,
    on_state: StateCallback | None = None,
    generator: torch.Generator | None = None,
    argmax_last: bool = True,
    strength: float = 10.0,
) -> Tensor:
    """Sample a discrete flow with the corrector velocity of Gat et al. (2024, eq. 26).

    The time is the mixture weight ``s`` (the model's time input). With
    ``beta = strength * (s * (1 - s)) ** 0.25`` (the paper's scheduler, ``a = b = 0.25``) and
    ``alpha = 1 + beta``, a pixel jumps to a class drawn from the posterior at rate
    ``alpha / (1 - s)`` and to a uniform class (the source) at rate ``beta / s``. A step ends at
    the next of the ``steps`` grid times or after ``1 / (total rate)``, whichever comes first,
    so the transition probabilities stay valid and ``on_state`` sees every grid time like in
    ``discrete_euler_sample``. The model runs once per step: more than ``steps`` times for a
    large ``strength``. The last step reads out the posterior at the end of the loop.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    state = initial.float().clone()
    amp_dtype = torch.bfloat16 if initial.device.type == "cuda" else torch.float32

    def posterior(time: float) -> Tensor:
        with torch.autocast(
            device_type=initial.device.type,
            dtype=amp_dtype,
            enabled=initial.device.type == "cuda",
        ):
            return head.prediction(
                model(state, torch.full((state.shape[0],), time, device=state.device))
            )

    def notify(time: float) -> None:
        if on_state is not None:
            on_state(state, torch.tensor(time, device=state.device))

    grid_step, time = 1.0 / steps, 0.0
    notify(time)

    def chance() -> Tensor:
        return torch.rand(
            state.shape[:1] + state.shape[-2:], device=state.device, generator=generator
        )[:, None]

    while time < 1.0 - grid_step - 1e-9:
        beta = strength * (time * (1.0 - time)) ** 0.25
        forward = (1.0 + beta) / (1.0 - time)
        backward = beta / time if time > 0.0 else 0.0
        boundary = (math.floor(time / grid_step + 1e-9) + 1) * grid_step
        step = min(1.0 / (forward + backward), boundary - time)
        proposal = _sample_endpoint_state(head, posterior(time), generator=generator)
        noise = sample_uniform_state(head, state, generator=generator)
        draw = chance()
        state = torch.where(
            draw < step * forward,
            proposal,
            torch.where(draw < step * (forward + backward), noise, state),
        )
        reached_boundary = step == boundary - time
        time = boundary if reached_boundary else time + step
        if reached_boundary:
            notify(time)
    state = _sample_endpoint_state(head, posterior(time), generator=generator, argmax=argmax_last)
    notify(1.0)
    return state
