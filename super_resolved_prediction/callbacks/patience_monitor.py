"""Log the epochs left before early stopping and before the next plateau LR reduction."""

from lightning import Callback, LightningModule, Trainer
from torch.optim.lr_scheduler import ReduceLROnPlateau


class PatienceMonitorCallback(Callback):
    """Log ``early_stopping_patience_remaining`` and ``scheduler_patience_remaining``.

    Logged at each training epoch start, the first hook where early stopping and the epoch
    scheduler have both processed the previous validation. The loggers are called directly:
    ``LightningModule.log`` in this hook would only flush at the epoch end, after the next update.
    """

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del pl_module
        metrics = {
            "early_stopping_patience_remaining": float(callback.patience - callback.wait_count)
            for callback in trainer.early_stopping_callbacks
        }
        for config in trainer.lr_scheduler_configs:
            if isinstance(config.scheduler, ReduceLROnPlateau):
                scheduler = config.scheduler
                metrics["scheduler_patience_remaining"] = float(
                    scheduler.patience - scheduler.num_bad_epochs
                )
        for logger in trainer.loggers:
            logger.log_metrics(metrics, step=trainer.global_step)
