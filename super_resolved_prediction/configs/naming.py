"""Shared automatic run-name configuration."""

import hashlib
import os
from secrets import choice
from string import ascii_lowercase, digits

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf


def auto_run_label(*, _root_: DictConfig) -> str:
    """Build a descriptive label from a composed experiment configuration.

    The Submitit launcher resolves ``run_name`` at sweeper setup from the full config, before
    ``HydraConfig`` is set; the task function receives the config without its ``hydra`` node, after
    ``HydraConfig`` is set. Group choices are read from whichever one is available.
    """
    choices = OmegaConf.select(_root_, "hydra.runtime.choices")
    if choices is None:
        choices = HydraConfig.get().runtime.choices
    experiment, data, model = choices.get("experiment"), choices["data"], choices["model"]
    head, loss = choices["head"], choices["loss"]
    batch_size = OmegaConf.select(_root_, "data.batch_size")
    max_epochs = OmegaConf.select(_root_, "trainer.max_epochs")
    target_gsd = OmegaConf.select(_root_, "model.target_gsd")

    model_label = model.removesuffix(f"_{data}")
    # Experiment recipes already carry the dataset identity (e.g. ``geosr_road_detection_moss_lite``),
    # so adding ``data`` separately makes every generated name repeat it.
    experiment_label = (experiment or data).removeprefix("geosr_")
    parts = [experiment_label, model_label, head, loss, f"bs{batch_size}"]
    if target_gsd is not None:
        target_gsd_label = (
            str(int(target_gsd)) if float(target_gsd).is_integer() else str(target_gsd)
        )
        parts.append(f"tg{target_gsd_label}m")
    parts.append(f"e{max_epochs}")
    return "_".join(str(part) for part in parts)


def new_run_id() -> str:
    """Create a run ID stable across a Submitit requeue."""
    if job_id := os.environ.get("SLURM_JOB_ID"):
        return hashlib.blake2s(job_id.encode(), digest_size=4).hexdigest()
    return "".join(choice(ascii_lowercase + digits) for _ in range(8))


def register_resolvers() -> None:
    """Register resolvers used by the top-level runnable configs."""
    OmegaConf.register_new_resolver("auto_run_label", auto_run_label, replace=True)
    OmegaConf.register_new_resolver("new_run_id", new_run_id, replace=True, use_cache=True)
