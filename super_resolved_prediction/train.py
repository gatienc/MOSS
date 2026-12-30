"""Training script using hydra-zen configs."""

import logging
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from hydra_zen import instantiate
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

# Import the registry to register configs with Hydra's ConfigStore via ZenStore
import super_resolved_prediction.configs.registry  # noqa: F401
from super_resolved_prediction.callbacks.stop_on_signal import StopOnSignalCallback
from super_resolved_prediction.callbacks.submitit_resume import SubmititResumeCallback
from super_resolved_prediction.callbacks.wandb_resume import WandbResumeCallback
from super_resolved_prediction.utils import (
    compute_model_stats,
    configure_wandb_cache,
    disable_fid_for_debug,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_final_metrics,
    log_hyperparameters,
    log_model_stats,
    log_run_status,
    setup_logging,
    task_wrapper,
)
from super_resolved_prediction.utils.logging.logging_utils import ModelStats
from super_resolved_prediction.utils.pretrained import load_pretrained_weights
from super_resolved_prediction.utils.resume import (
    apply_resume_plan,
    read_resume_plan,
    resume_submitit_job,
    submitit_checkpoint_path,
)

log = logging.getLogger(__name__)

MODEL_CONFIG_FILENAME = "model_config.yaml"


def _normalise_cli_args(args: list[str]) -> list[str]:
    """Translate repository convenience flags into Hydra overrides."""
    overrides = {"--no-requeue": "submitit.max_num_timeout=0"}
    return [overrides.get(arg, arg) for arg in args]


def _save_model_config(cfg: DictConfig) -> Path:
    """Save the resolved model and data configuration next to checkpoints."""
    checkpoint_dir = Path(str(cfg.paths.output_dir)) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config_path = checkpoint_dir / MODEL_CONFIG_FILENAME
    inference_config = OmegaConf.create(
        {
            "model": OmegaConf.to_container(cfg.model, resolve=True),
            "data": OmegaConf.to_container(cfg.data, resolve=True),
        }
    )
    OmegaConf.save(inference_config, config_path, resolve=True)
    return config_path


def _index_slurm_run(cfg: DictConfig) -> None:
    """Link ``<log_dir>/<task_name>/slurm/<SLURM_JOB_ID>`` to the run directory for job monitors.

    A requeue or a later run in the same allocation relinks the job to its own directory.
    """
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id is None or os.environ.get("SLURM_PROCID", "0") != "0":
        return
    link = Path(str(cfg.paths.log_dir)) / str(cfg.task_name) / "slurm" / job_id
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(Path(str(cfg.paths.output_dir)).resolve(), target_is_directory=True)


def _prepare_run(cfg: DictConfig) -> Path | None:
    """Apply run-wide settings and restore a previous run's identity when needed."""
    disable_fid_for_debug(cfg)
    configure_wandb_cache(cfg.paths.log_dir, debug=cfg.get("wandb_debug", False))
    if cfg.get("seed"):
        # Multi-GPU runs are one Slurm task per GPU. Each rank draws its own flow noise (kappa,
        # noise classes, condition dropout); DDP broadcasts rank 0's initial weights.
        L.seed_everything(cfg.seed + int(os.environ.get("SLURM_PROCID", "0")), workers=True)
    torch.set_float32_matmul_precision("high")

    # Submitit may first discover a durable checkpoint; then one trusted metadata read restores
    # both identities before the resolved model/data config is persisted beside it.
    requeued_checkpoint_path = resume_submitit_job(cfg)
    apply_resume_plan(cfg, read_resume_plan(cfg))
    _save_model_config(cfg)
    _index_slurm_run(cfg)
    return requeued_checkpoint_path


def _build_modules(
    cfg: DictConfig,
) -> tuple[LightningDataModule, LightningModule, Any | None, ModelStats]:
    """Instantiate data, model, optional visualization, and model statistics."""
    datamodule: LightningDataModule = instantiate(cfg.data)
    model: LightningModule = instantiate(cfg.model)
    if cfg.get("pretrained_ckpt_path") and not cfg.get("ckpt_path"):
        load_pretrained_weights(
            model,
            str(cfg.pretrained_ckpt_path),
            scope=cfg.get("pretrained_scope", "encoder_and_refine"),
        )
    test_visualizer = instantiate(cfg.test_visualizer) if cfg.get("test_visualizer") else None
    return datamodule, model, test_visualizer, compute_model_stats(model, datamodule)


def _build_trainer(
    cfg: DictConfig, requeued_checkpoint_path: Path | None
) -> tuple[Trainer, list[Callback], list[Logger], StopOnSignalCallback]:
    """Construct the trainer with operational callbacks and loggers."""
    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks"))
    stop_callback = next(
        (callback for callback in callbacks if isinstance(callback, StopOnSignalCallback)), None
    )
    if stop_callback is None:
        # This operational callback is enabled for every training recipe, including recipes that
        # intentionally select no configured callbacks.
        stop_callback = StopOnSignalCallback()
        callbacks.append(stop_callback)
    if os.environ.get("SUBMITIT_EXECUTOR") == "slurm":
        callbacks.append(SubmititResumeCallback(submitit_checkpoint_path(cfg)))
        if requeued_checkpoint_path is not None:
            log.info("Resuming requeued Submitit job from %s", requeued_checkpoint_path)

    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))
    if not logger and any(isinstance(cb, LearningRateMonitor) for cb in callbacks):
        # LearningRateMonitor refuses a logger-free Trainer at on_train_start.
        log.info("No logger configured — dropping LearningRateMonitor callback")
        callbacks = [cb for cb in callbacks if not isinstance(cb, LearningRateMonitor)]
    callbacks.append(WandbResumeCallback(run_id=cfg.run_id))
    trainer: Trainer = instantiate(cfg.trainer, callbacks=callbacks, logger=logger)
    return trainer, callbacks, logger, stop_callback


def _run_fit(
    cfg: DictConfig,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
    stop_callback: StopOnSignalCallback,
) -> bool:
    """Fit the model and report whether an operator requested a graceful stop."""
    if not cfg.get("train"):
        return False
    log.info("Fitting model...")
    # Project checkpoints contain Hydra objects and are trusted local artifacts.
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=cfg.get("ckpt_path"),
        weights_only=False if cfg.get("ckpt_path") else None,
    )
    return stop_callback.stop_requested


def _run_test(
    cfg: DictConfig,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
    test_visualizer: Any | None,
    stop_requested: bool,
) -> None:
    """Test a selected checkpoint and optionally generate rank-zero visualizations."""
    if not (cfg.get("test") or stop_requested):
        return
    if stop_requested and not cfg.get("test"):
        log.info("Operator requested a stop; evaluating the best checkpoint...")
    ckpt_path = _test_checkpoint_path(trainer)
    for name, value in cfg.test_sampling.items():
        assert hasattr(model, name), name
        setattr(model, name, value)
    log.info("Testing model...")
    trainer.test(
        model=model,
        datamodule=datamodule,
        ckpt_path=ckpt_path,
        weights_only=False if ckpt_path else None,
    )

    if test_visualizer is not None and trainer.global_rank == 0:
        # With strategies like ddp_spawn, setup() only runs in spawned subprocesses.
        datamodule.setup("test")
        test_visualizer(
            model=model,
            datamodule=datamodule,
            output_dir=cfg.paths.output_dir,
            ckpt_path=ckpt_path,
        )


@task_wrapper
def train(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepare a run, build its components, then fit, test, and report metrics."""
    requeued_checkpoint_path = _prepare_run(cfg)
    datamodule, model, test_visualizer, model_stats = _build_modules(cfg)
    trainer, callbacks, logger, stop_callback = _build_trainer(cfg, requeued_checkpoint_path)
    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "test_visualizer": test_visualizer,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }
    if logger:
        log_hyperparameters(object_dict, model_stats)
        log_model_stats(logger, model_stats)

    stop_requested = _run_fit(cfg, trainer, model, datamodule, stop_callback)
    train_metrics = trainer.callback_metrics
    _run_test(cfg, trainer, model, datamodule, test_visualizer, stop_requested)

    metric_dict = {**train_metrics, **trainer.callback_metrics}
    log_final_metrics(logger, metric_dict)
    log_run_status(logger, "completed")
    return metric_dict, object_dict


def _test_checkpoint_path(trainer: Trainer) -> str | None:
    """Select a checkpoint for testing, preferring best and then last."""
    if not isinstance(trainer.checkpoint_callback, ModelCheckpoint):
        log.info("No ModelCheckpoint callback; testing with current weights")
        return None
    checkpoint = trainer.checkpoint_callback.best_model_path
    if checkpoint:
        return checkpoint
    if checkpoint := trainer.checkpoint_callback.last_model_path:
        log.info("No best checkpoint configured; testing with last checkpoint")
        return checkpoint
    log.warning("No best or last checkpoint found; testing with current weights")
    return None


def main(cfg: DictConfig) -> float | None:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    extras(cfg)

    metric_dict, _ = train(cfg)

    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    return metric_value


@hydra.main(version_base="1.3", config_path=None, config_name="train")
def hydra_entry(cfg: DictConfig) -> None:
    """Hydra CLI entry point.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    setup_logging()
    main(cfg)


def cli() -> None:
    """Run training after processing repository-specific CLI convenience flags."""
    original_argv = sys.argv
    sys.argv = [original_argv[0], *_normalise_cli_args(original_argv[1:])]
    try:
        hydra_entry()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    cli()
