"""Lightning callback that persists the W&B run ID inside checkpoints for seamless resume."""

import wandb
from lightning import Callback, LightningModule, Trainer


class WandbResumeCallback(Callback):
    """Persist identifiers needed to resume the same local and W&B run."""

    def __init__(self, run_id: str) -> None:
        self._run_id = run_id

    def on_save_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict
    ) -> None:
        checkpoint["run_id"] = self._run_id
        checkpoint["wandb_run_id"] = wandb.run.id if wandb.run else None
