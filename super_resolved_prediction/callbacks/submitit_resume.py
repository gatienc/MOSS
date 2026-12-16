"""Checkpoint Lightning state before Submitit requeues a timed-out job."""

import logging
import signal
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any, cast

from lightning import Callback, LightningModule, Trainer

log = logging.getLogger(__name__)

type SignalHandler = Callable[[int, FrameType | None], None]


class SubmititResumeCallback(Callback):
    """Save ``last.ckpt`` on Submitit's ``SIGUSR2``, then delegate its requeue handler.

    The signal handler only records the request: the save is a collective under DDP, so every
    rank takes it at the same train or validation batch end, once any rank received the signal.
    Submitit requeues from rank 0 only.
    """

    def __init__(self, checkpoint_path: str | Path) -> None:
        self._checkpoint_path = Path(checkpoint_path)
        self._requested = False
        self._submitit_handler: SignalHandler | None = None

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        del trainer, pl_module
        if stage != "fit":
            return
        submitit_handler = signal.getsignal(signal.SIGUSR2)
        if not callable(submitit_handler):
            raise RuntimeError("Submitit SIGUSR2 handler was not installed")
        # The callable() guard above rules out the int (SIG_DFL/SIG_IGN) members of
        # signal.getsignal()'s return union, so the cast only drops what was just excluded.
        self._submitit_handler = cast(SignalHandler, submitit_handler)
        signal.signal(signal.SIGUSR2, self._request)

    def _request(self, signum: int, frame: FrameType | None) -> None:
        del signum, frame
        log.info("Received SIGUSR2; saving %s at the next batch end.", self._checkpoint_path)
        self._requested = True

    def _checkpoint_and_requeue(self, trainer: Trainer) -> None:
        if not trainer.strategy.reduce_boolean_decision(self._requested, all=False):
            return
        assert self._submitit_handler is not None
        log.info("Saving %s before Submitit requeues.", self._checkpoint_path)
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(self._checkpoint_path)
        if trainer.is_global_zero:
            self._submitit_handler(signal.SIGUSR2, None)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del pl_module, outputs, batch, batch_idx
        self._checkpoint_and_requeue(trainer)

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del pl_module, outputs, batch, batch_idx, dataloader_idx
        self._checkpoint_and_requeue(trainer)
