"""Exponential moving average of the weights, held by validation and the checkpoints."""

from typing import Any

import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import WeightAveraging
from lightning.pytorch.trainer.states import TrainerFn
from torch import Tensor


class EMACallback(WeightAveraging):
    """EMA updated after each optimizer step with the decay ``min(decay, (1 + n) / (10 + n))``.

    The warm-up (``n`` previous updates) keeps the initial weights out of the average. Validation,
    the monitors and the checkpoints' ``state_dict`` use the EMA weights; resuming a fit restores
    the raw ones from ``current_model_state``. Lightning reloads them whenever the averaged model
    exists, which would make the post-fit test score the raw weights, so only a fit restores them.
    """

    def __init__(self, decay: float = 0.999) -> None:
        def ema(averaged: list[Tensor], current: list[Tensor], num_averaged: Tensor) -> None:
            n = int(num_averaged)
            weight = 1.0 - min(decay, (1 + n) / (10 + n))
            if torch.is_floating_point(averaged[0]):
                torch._foreach_lerp_(averaged, current, weight)
            else:  # integer buffers (BatchNorm's num_batches_tracked) take the current value
                torch._foreach_copy_(averaged, current)

        super().__init__(multi_avg_fn=ema)

    def on_load_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        if trainer.state.fn == TrainerFn.FITTING:
            super().on_load_checkpoint(trainer, pl_module, checkpoint)
