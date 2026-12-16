"""Early stopping that waits, like the flow plateau scheduler, for warmup and joint transition."""

from lightning import Trainer
from lightning.pytorch.callbacks import EarlyStopping

from super_resolved_prediction.models.flow_matching.segmentation_flow_matching import (
    MOSSFlowLitModule,
)


class DelayedEarlyStopping(EarlyStopping):
    """``EarlyStopping`` that counts only once the flow module's ``plateau_tracking`` starts.

    During the MOSS-Joint loss transition the refined metric can stall for many epochs before the
    plateau scheduler may lower the LR; stopping then would end a run that never had an LR drop.
    """

    def _run_early_stopping_check(self, trainer: Trainer) -> None:
        module = trainer.lightning_module
        assert isinstance(module, MOSSFlowLitModule)
        if module.plateau_tracking():
            super()._run_early_stopping_check(trainer)
