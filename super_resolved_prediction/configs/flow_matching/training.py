"""Shared flow-matching training configuration definitions."""

from hydra_zen import builds, make_config
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import ReduceLROnPlateau

from super_resolved_prediction.callbacks.always_last_checkpoint import (
    AlwaysLastModelCheckpoint,
)
from super_resolved_prediction.callbacks.delayed_early_stopping import (
    DelayedEarlyStopping,
)
from super_resolved_prediction.models.flow_matching.components.joint_lite import (
    JointLiteTraining,
)
from super_resolved_prediction.models.flow_matching.components.kappa_schedulers import (
    CubicKappaScheduler,
)
from super_resolved_prediction.models.moss.components.lr_schedulers import LinearWarmup

from ..callbacks import (
    ModelSummaryConfig,
    PatienceMonitorCallbackConfig,
    StopOnSignalCallbackConfig,
)

# Epoch budget of every MOSS-Flow / MOSS-Joint recipe, whatever the dataset.
FLOW_MAX_EPOCHS = 500

# kappa(t) = t^2 (a=0, b=2): the discrete flow recipes' default schedule.
CubicKappaSchedulerConfig = builds(CubicKappaScheduler, a=0.0, b=2.0, populate_full_signature=True)

FlowReduceLROnPlateauSchedulerConfig = builds(
    ReduceLROnPlateau,
    factor=0.2,
    min_lr=1e-6,
    zen_partial=True,
    populate_full_signature=True,
)

LinearWarmupConfig = builds(
    LinearWarmup,
    populate_full_signature=True,
)

# MOSS-Lite trained with the flow: its loss weight transitions from 0.9 to 0.1 over 100 epochs.
JointLiteTrainingConfig = builds(
    JointLiteTraining,
    criterion="${loss.criterion}",
    transition_epochs=100.0,
    start=0.9,
    end=0.1,
    populate_full_signature=True,
)

FlowModelCheckpointConfig = builds(
    AlwaysLastModelCheckpoint,
    dirpath="${paths.output_dir}/checkpoints",
    filename="epoch_{epoch:03d}",
    monitor="val/flow_loss",
    save_last=True,
    auto_insert_metric_name=False,
    every_n_epochs=1,
    populate_full_signature=True,
)

# Counts only after warmup and the MOSS-Joint transition, when the plateau scheduler starts.
FlowEarlyStoppingConfig = builds(
    DelayedEarlyStopping,
    monitor="val/flow_loss",
    patience=50,
    min_delta=1e-4,
    # A resumed fit re-enters the finished epoch's end hook without running validation, so a
    # train-epoch-end check would find no ``val/flow_loss`` and raise.
    check_on_train_epoch_end=False,
    populate_full_signature=True,
)

FlowMatchingCallbacksConfig = make_config(
    model_checkpoint=FlowModelCheckpointConfig,
    early_stopping=FlowEarlyStoppingConfig,
    model_summary=ModelSummaryConfig,
    stop_on_signal=StopOnSignalCallbackConfig,
    patience_monitor=PatienceMonitorCallbackConfig,
    ema=None,
)


# The second checkpoint of a MOSS-Joint run: the best MOSS-Lite head. The recipe sets its monitor.
LiteModelCheckpointConfig = builds(
    ModelCheckpoint,
    dirpath="${paths.output_dir}/checkpoints",
    filename="lite_epoch_{epoch:03d}",
    monitor="val/lite/miou",
    mode="max",
    auto_insert_metric_name=False,
    populate_full_signature=True,
)

MOSSJointCallbacksConfig = make_config(
    bases=(FlowMatchingCallbacksConfig,), lite_checkpoint=LiteModelCheckpointConfig
)


def moss_joint_experiment(flow: DictConfig, metric: str, loss: str, callbacks: str) -> DictConfig:
    """Build the MOSS-Joint recipe of a MOSS-Flow recipe: MOSS-Lite and MOSS-Flow in one run.

    The ``joint_lite`` branch trains the MOSS-Lite head with the ``loss`` group criterion. The
    scheduler, early stopping and the main checkpoint follow the sampled ``val/refined_{metric}``;
    the ``callbacks`` preset (with ``LiteModelCheckpointConfig``) also keeps the best MOSS-Lite
    head (``val/lite/{metric}``).
    """
    refined = f"val/refined_{metric}"
    joint = OmegaConf.merge(
        flow,
        {
            "tags": [*(tag for tag in flow.tags if tag != "moss_flow"), "moss_joint"],
            "wandb": {"group": "moss_joint"},
            "optimized_metric": refined,
            # An improvement counts from 0.2 points: the smooth EMA curve otherwise keeps creeping
            # up by less, so the plateau scheduler and early stopping never trigger. After the
            # joint transition, the LR drops after 5 epochs without one, and training stops after 10.
            "callbacks": {
                "model_checkpoint": {"monitor": refined, "mode": "max"},
                "early_stopping": {
                    "monitor": refined,
                    "mode": "max",
                    "min_delta": 2e-3,
                    "patience": 10,
                },
                "lite_checkpoint": {"monitor": f"val/lite/{metric}"},
            },
            "scheduler": {
                "mode": "max",
                "threshold": 2e-3,
                "threshold_mode": "abs",
                "patience": 5,
            },
            # The MOSS-Lite labels have the flow's void label.
            "loss": {"criterion": {"ignore_index": "${model.flow_head.ignore_index}"}},
            "model": {"scheduler_monitor": refined},
        },
    )
    assert isinstance(joint, DictConfig)
    joint.defaults = [
        *(
            default
            for default in flow.defaults
            if "override /loss" not in default and "override /callbacks" not in default
        ),
        {"override /loss": loss},
        {"override /callbacks": callbacks},
        {"override /joint_lite": "default"},
    ]
    return joint


def moss_joint_ema_experiment(joint: DictConfig) -> DictConfig:
    """Build the MOSS-Joint recipe with the weight EMA (the callback's 0.999 decay)."""
    ema = OmegaConf.merge(joint, {"tags": [*joint.tags, "ema"]})
    assert isinstance(ema, DictConfig)
    ema.defaults = [{"/callbacks/ema": "default"}, *joint.defaults]  # overrides come last
    return ema
