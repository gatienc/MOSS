"""Checkpoint resume planning for training orchestration."""

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, ListConfig, open_dict


@dataclass(frozen=True)
class ResumePlan:
    """Checkpoint metadata needed before constructing loggers and persisting config."""

    ckpt_path: Path | None
    run_id: str | None = None
    wandb_run_id: str | None = None


def _wandb_logger_config(logger_cfg: DictConfig | ListConfig | None) -> DictConfig | None:
    """Return this project's explicit W&B logger config from a logger or logger bundle."""
    if isinstance(logger_cfg, ListConfig):
        logger_configs = logger_cfg
    elif isinstance(logger_cfg, DictConfig):
        logger_configs = [logger_cfg] if "_target_" in logger_cfg else logger_cfg.values()
    else:
        return None
    wandb_target = f"{WandbLogger.__module__}.{WandbLogger.__qualname__}"
    return next(
        (
            logger_config
            for logger_config in logger_configs
            if logger_config.get("_target_") == wandb_target
        ),
        None,
    )


def read_resume_plan(cfg: DictConfig) -> ResumePlan:
    """Resolve the checkpoint and read its trusted local metadata once."""
    ckpt_path = Path(str(cfg.ckpt_path)) if cfg.get("ckpt_path") else None
    if ckpt_path is None:
        return ResumePlan(None)
    # Checkpoints are trusted local project files; metadata extraction intentionally allows the
    # full checkpoint format while Lightning's implicit load uses the same trusted policy.
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return ResumePlan(
        ckpt_path=ckpt_path,
        run_id=checkpoint.get("run_id"),
        wandb_run_id=checkpoint.get("wandb_run_id"),
    )


def apply_resume_plan(cfg: DictConfig, plan: ResumePlan) -> None:
    """Apply checkpoint identities before saving the resolved configuration.

    ``continue_run=false`` keeps the fresh run and W&B ids: the resume starts a new run.
    """
    if not cfg.continue_run:
        return
    if plan.run_id:
        with open_dict(cfg):
            cfg.run_id = plan.run_id
    wandb_logger = _wandb_logger_config(cfg.get("logger"))
    if wandb_logger is not None and plan.wandb_run_id:
        wandb_logger.id = plan.wandb_run_id
        wandb_logger.resume = "must"


def submitit_checkpoint_path(cfg: DictConfig) -> Path:
    """Return the durable checkpoint path for one Submitit job."""
    return Path(str(cfg.paths.output_dir)) / "checkpoints" / "last.ckpt"


def resume_submitit_job(cfg: DictConfig) -> Path | None:
    """Select the previous timeout checkpoint when Submitit re-enters a requeued job."""
    if os.environ.get("SUBMITIT_EXECUTOR") != "slurm" or cfg.get("ckpt_path"):
        return None
    checkpoint_path = submitit_checkpoint_path(cfg)
    if checkpoint_path.is_file():
        with open_dict(cfg):
            cfg.ckpt_path = str(checkpoint_path)
        return checkpoint_path
    return None
