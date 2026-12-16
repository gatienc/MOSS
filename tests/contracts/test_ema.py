"""Contract for the weight EMA: the warmed-up decay."""

from typing import Any

import torch
from lightning import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.utilities.types import STEP_OUTPUT

from super_resolved_prediction.callbacks.ema import EMACallback


class _Model(BoringModel):
    """Record the weights after each optimizer step."""

    def __init__(self) -> None:
        super().__init__()
        self.steps: list[torch.Tensor] = []

    def on_train_batch_end(self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int) -> None:
        self.steps.append(self.layer.weight.detach().clone())


def test_ema_warms_up(tmp_path) -> None:
    """After two updates the warm-up weighs the new weights 9/11."""
    ema = EMACallback(decay=0.99)
    model = _Model()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=0,
        callbacks=[ema],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(model)

    # The first update copies; the second keeps 1 - 9/11 of the average (decay (1 + 1) / (10 + 1)).
    assert ema._average_model is not None
    average = ema._average_model.module.get_parameter("layer.weight")
    torch.testing.assert_close(average, torch.lerp(model.steps[0], model.steps[1], 9 / 11))
