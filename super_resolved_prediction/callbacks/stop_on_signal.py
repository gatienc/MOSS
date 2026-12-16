"""Gracefully stop fitting when an operator sends a dedicated signal."""

import logging
import signal
from types import FrameType
from typing import Any

from lightning import Callback, LightningModule, Trainer

log = logging.getLogger(__name__)


class StopOnSignalCallback(Callback):
    """Stop fitting after the current batch when receiving ``SIGUSR1``.

    ``SIGUSR2`` remains available to Submitit for checkpoint-and-requeue handling.
    """

    def __init__(self, signum: int = int(signal.SIGUSR1)) -> None:
        self._signum = signum
        self._stop_requested = False

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if stage == "fit":
            signal.signal(self._signum, self._request_stop)

    @property
    def stop_requested(self) -> bool:
        """Whether the operator requested that training stop."""
        return self._stop_requested

    def _request_stop(self, signum: int, frame: FrameType | None) -> None:
        del frame
        log.info(
            "Received %s; stopping training after the current batch.", signal.Signals(signum).name
        )
        self._stop_requested = True

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del pl_module, outputs, batch, batch_idx
        # DDP ranks receive the signal at different batches: they stop together on any request.
        if trainer.strategy.reduce_boolean_decision(self._stop_requested, all=False):
            self._stop_requested = True
            trainer.should_stop = True
