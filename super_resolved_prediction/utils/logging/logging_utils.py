import logging
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
from lightning import LightningDataModule, LightningModule
from lightning.pytorch.loggers import Logger, WandbLogger
from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import OmegaConf
from torch.utils.flop_counter import FlopCounterMode

from super_resolved_prediction.utils.logging.jsonl_logger import JsonlLogger

log = logging.getLogger(__name__)


def configure_wandb_cache(log_dir: str | Path, *, debug: bool = False) -> Path | None:
    """Persist W&B core/XPU diagnostics for SLURM jobs.

    W&B normally writes ``xpu-debug-*.log`` under the node user's cache directory, outside the run
    directory uploaded by ``wandb sync``. On SLURM, redirect that cache to a per-job/task directory
    under the project's logs so NVML failures remain available after the allocation. Debug logging
    is opt-in because ``WANDB_DEBUG=1`` also makes wandb-core verbose, not only the XPU sidecar. An
    explicitly configured ``WANDB_CACHE_DIR`` always takes precedence.

    :param log_dir: Project log directory used as the parent of ``wandb-cache``.
    :param debug: Enable verbose W&B core/XPU diagnostics.
    :return: Effective W&B cache directory, or ``None`` outside SLURM.
    """
    if debug:
        os.environ["WANDB_DEBUG"] = "1"
    else:
        os.environ.pop("WANDB_DEBUG", None)
    cache_dir = os.environ.get("WANDB_CACHE_DIR")
    if not (job_id := os.environ.get("SLURM_JOB_ID")):
        return Path(cache_dir) if cache_dir else None

    if cache_dir:
        return Path(cache_dir)

    task_id = os.environ.get("SLURM_PROCID", "0")
    cache_dir_path = Path(log_dir) / "wandb-cache" / job_id / f"task-{task_id}"
    cache_dir_path.mkdir(parents=True, exist_ok=True)
    cache_dir_path = cache_dir_path.resolve()
    os.environ["WANDB_CACHE_DIR"] = str(cache_dir_path)
    log.info(
        "W&B diagnostic cache: %s (XPU logs: %s)",
        cache_dir_path,
        cache_dir_path / "wandb" / "logs" / "xpu-debug-*.log",
    )
    return cache_dir_path


class ModelStats(NamedTuple):
    """Parameter counts and FLOPs for a model, as logged by both train and eval."""

    n_total: int
    n_trainable: int
    flops: int | None


def compute_model_stats(model: LightningModule, datamodule: LightningDataModule) -> ModelStats:
    """Count parameters and FLOPs of one test sample at ``datamodule.flops_frames`` S2 dates.

    Parameter counts are computed before touching the datamodule. Flow-matching models do not have
    a representative FLOP count yet, so they return after counting parameters without setting up
    the test data or instantiating its loader.

    :param model: The LightningModule; it must provide ``model_step(batch)`` for FLOP counting.
    :param datamodule: DataModule used to provide the test batch for non-flow models.
    :return: Parameter and FLOP counts; flow-matching FLOPs are ``None``.
    """
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model parameters: {n_total:,} total, {n_trainable:,} trainable")

    from super_resolved_prediction.models.flow_matching.segmentation_flow_matching import (
        MOSSFlowLitModule,
    )

    if isinstance(model, MOSSFlowLitModule):
        # TODO: count full-source inference plus the configured sampling trajectory.
        log.info("Model FLOPs: unavailable for flow matching")
        return ModelStats(n_total=n_total, n_trainable=n_trainable, flops=None)

    datamodule.setup("test")
    # One sample with exactly ``flops_frames`` dates: test batches vary in size and length.
    test_batch = next(iter(datamodule.test_dataloader()))
    test_batch = {k: v[:1] if isinstance(v, torch.Tensor) else v for k, v in test_batch.items()}
    for key in ("s2", "temporal_enc_s2") & test_batch.keys():
        dates = torch.arange(cast(Any, datamodule).flops_frames) % test_batch[key].shape[1]
        test_batch[key] = test_batch[key][:, dates]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        with FlopCounterMode(mods=model, display=False) as mode:
            model_step = cast(Callable[[Any], Any], model.model_step)
            model_step(test_batch)
    model.train(was_training)
    flops = mode.get_total_flops()
    log.info(f"Model FLOPs: {flops:,}")

    return ModelStats(n_total=n_total, n_trainable=n_trainable, flops=flops)


@rank_zero_only
def log_model_stats(logger: list[Logger], stats: ModelStats) -> None:
    """Write parameter/FLOP counts to every logger's summary facility.

    :param logger: Instantiated loggers, as produced by ``instantiate_loggers``.
    :param stats: Counts returned by :func:`compute_model_stats`.
    """
    summary = {
        "model/params_total": stats.n_total,
        "model/params_trainable": stats.n_trainable,
        "model/flops": stats.flops,
    }
    for lg in logger:
        if isinstance(lg, JsonlLogger):
            lg.log_summary(summary)
        elif isinstance(lg, WandbLogger):
            lg.experiment.summary["model/params_total"] = stats.n_total
            lg.experiment.summary["model/params_trainable"] = stats.n_trainable
            lg.experiment.summary["model/flops"] = stats.flops


def log_final_metrics(logger: list[Logger], metrics: dict[str, Any]) -> None:
    """Write final callback metrics to the local JSONL summary."""
    for lg in logger:
        if isinstance(lg, JsonlLogger):
            lg.log_summary({"final_metrics": metrics})


def log_run_status(logger: list[Logger], status: str) -> None:
    """Append the final task-level status after all train/eval post-processing."""
    for lg in logger:
        if isinstance(lg, JsonlLogger):
            lg.log_status(status)


def log_media_references(logger: list[Logger], key: str, paths: list[Path]) -> None:
    """Write local visualization paths to the JSONL run record."""
    for lg in logger:
        if isinstance(lg, JsonlLogger):
            lg.log_media(key, paths)


def _get_git_commit_hash() -> str | None:
    """Return the current git commit hash, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


@rank_zero_only
def log_hyperparameters(object_dict: dict[str, Any], stats: ModelStats) -> None:
    """Save config and the authoritative model parameter counts to Lightning loggers.

    :param object_dict: A dictionary containing ``cfg`` and ``trainer`` objects.
    :param stats: Counts returned by :func:`compute_model_stats`; parameter counts are not
        recomputed here.
    """
    hparams = {}

    cfg = cast(dict[str, Any], OmegaConf.to_container(object_dict["cfg"], resolve=True))
    trainer = object_dict["trainer"]

    if not trainer.logger:
        log.warning("Logger not found! Skipping hyperparameter logging...")
        return

    hparams["model"] = cfg["model"]

    hparams["model/params/total"] = stats.n_total
    hparams["model/params/trainable"] = stats.n_trainable
    hparams["model/params/non_trainable"] = stats.n_total - stats.n_trainable

    hparams["data"] = cfg["data"]
    hparams["trainer"] = cfg["trainer"]

    hparams["callbacks"] = cfg.get("callbacks")
    hparams["extras"] = cfg.get("extras")

    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")
    hparams["seed"] = cfg.get("seed")

    # git commit hash for reproducibility
    hparams["git/commit_hash"] = _get_git_commit_hash()

    # send hparams to all loggers
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)
