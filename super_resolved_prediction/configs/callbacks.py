"""Shared callback configuration definitions."""

from hydra_zen import builds, make_config
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)

from super_resolved_prediction.callbacks.ema import EMACallback
from super_resolved_prediction.callbacks.patience_monitor import PatienceMonitorCallback
from super_resolved_prediction.callbacks.stop_on_signal import StopOnSignalCallback

ModelCheckpointConfig = builds(
    ModelCheckpoint,
    dirpath="${paths.output_dir}/checkpoints",
    filename="epoch_{epoch:03d}",
    monitor="val/miou",
    mode="max",
    save_last=True,
    auto_insert_metric_name=False,
    every_n_epochs=1,
    populate_full_signature=True,
)

EarlyStoppingConfig = builds(
    EarlyStopping,
    monitor="val/acc",
    patience=15,
    mode="max",
    min_delta=1e-3,
    populate_full_signature=True,
)

ModelSummaryConfig = builds(ModelSummary, max_depth=-1, populate_full_signature=True)
LearningRateMonitorConfig = builds(
    LearningRateMonitor, logging_interval="step", populate_full_signature=True
)
# Every training preset includes it, so SIGUSR1 stops a run and tests its best checkpoint.
StopOnSignalCallbackConfig = builds(StopOnSignalCallback, populate_full_signature=True)
PatienceMonitorCallbackConfig = builds(PatienceMonitorCallback, populate_full_signature=True)
# Opt-in, in the presets' `ema` slot (`+callbacks/ema=default`).
EMACallbackConfig = builds(EMACallback, decay=0.999, populate_full_signature=True)

DefaultCallbacksConfig = make_config(
    model_checkpoint=ModelCheckpointConfig,
    early_stopping=EarlyStoppingConfig,
    model_summary=ModelSummaryConfig,
    learning_rate_monitor=LearningRateMonitorConfig,
    stop_on_signal=StopOnSignalCallbackConfig,
    patience_monitor=PatienceMonitorCallbackConfig,
    ema=None,  # `+callbacks/ema=default` fills it
)
