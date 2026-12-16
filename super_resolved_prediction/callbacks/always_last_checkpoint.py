"""ModelCheckpoint variant whose ``last.ckpt`` always tracks the current weights.

Lightning only writes ``last.ckpt`` when a monitored top-k save triggers in the same saving hook;
with a monitor that rarely improves, the last checkpoint can silently go stale for hundreds of
epochs. This subclass refreshes ``last.ckpt`` at every saving opportunity regardless of monitor
movement.
"""

from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint


class AlwaysLastModelCheckpoint(ModelCheckpoint):
    """``ModelCheckpoint`` with an always-fresh ``last.ckpt``."""

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        super().on_train_epoch_end(trainer, pl_module)
        self._refresh_last_checkpoint(trainer)

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        super().on_validation_end(trainer, pl_module)
        self._refresh_last_checkpoint(trainer)

    def _refresh_last_checkpoint(self, trainer: Trainer) -> None:
        """Write ``last.ckpt`` unless saving is disabled or this hook already refreshed it."""
        if not self.save_last or self._should_skip_saving_checkpoint(trainer):
            return
        if trainer.global_step == self._last_global_step_saved:
            return
        previous = self._last_global_step_saved
        self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))
        # Restore Lightning's own bookkeeping: ``_save_checkpoint`` stamped the current global
        # step into ``_last_global_step_saved``, which would make the parent hooks believe a
        # top-k save already happened in this hook and skip it.
        self._last_global_step_saved = previous
