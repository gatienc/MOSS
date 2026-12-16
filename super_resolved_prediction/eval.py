"""Evaluation script using hydra-zen configs."""

import logging
from typing import Any

import hydra
import lightning as L
import torch
from hydra_zen import instantiate
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

# Import the registry to register configs with Hydra's ConfigStore via ZenStore
import super_resolved_prediction.configs.registry  # noqa: F401
from super_resolved_prediction.utils import (
    compute_model_stats,
    configure_wandb_cache,
    disable_fid_for_debug,
    extras,
    instantiate_loggers,
    log_final_metrics,
    log_hyperparameters,
    log_model_stats,
    log_run_status,
    setup_logging,
    task_wrapper,
)

log = logging.getLogger(__name__)


def _model_from_checkpoint(
    model_cfg: DictConfig, ckpt_path: str, overrides: dict[str, Any]
) -> LightningModule:
    """Build the model from the checkpoint's own init args.

    Checkpoints embed every ``__init__`` argument (``save_hyperparameters`` without ignores), so
    ``load_from_checkpoint`` rebuilds the exact trained architecture even after config changes;
    only ``model_cfg._target_`` selects the class. ``overrides`` replaces init arguments, such as
    the sampling ones of a flow-matching module.
    """
    model_cls = hydra.utils.get_class(model_cfg._target_)
    # Hydra returns a dynamic LightningModule class; ty cannot see its classmethod.
    return model_cls.load_from_checkpoint(  # ty: ignore[unresolved-attribute]
        ckpt_path,
        map_location="cpu",
        weights_only=False,
        strict=False,
        **overrides,
    )


@task_wrapper
def evaluate(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluates given checkpoint on a datamodule testset.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Tuple[dict, dict] with metrics and dict with all instantiated objects.
    """
    if not cfg.ckpt_path:
        raise ValueError("ckpt_path is required (pass ckpt_path=/path/to/model.ckpt)")

    disable_fid_for_debug(cfg)
    configure_wandb_cache(cfg.paths.log_dir, debug=cfg.get("wandb_debug", False))
    torch.set_float32_matmul_precision("high")

    datamodule: LightningDataModule = instantiate(cfg.data)
    overrides = {**cfg.test_sampling, **cfg.model_overrides}
    if cfg.get("task_name") == "debug":
        overrides.setdefault("fid_metric", False)
        overrides.setdefault("compile", False)
    model: LightningModule = _model_from_checkpoint(cfg.model, cfg.ckpt_path, overrides)
    test_visualizer = instantiate(cfg.test_visualizer) if cfg.get("test_visualizer") else None
    model_stats = compute_model_stats(model, datamodule)

    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))
    trainer: Trainer = instantiate(cfg.trainer, callbacks=[], logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "test_visualizer": test_visualizer,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log_hyperparameters(object_dict, model_stats)
        log_model_stats(logger, model_stats)

    log.info("Testing model...")
    samplings = []
    for seed in range(cfg.seed, cfg.seed + cfg.samplings):
        L.seed_everything(seed, workers=True)
        samplings.append(trainer.test(model=model, datamodule=datamodule)[0])

    if test_visualizer is not None and trainer.global_rank == 0:
        datamodule.setup("test")
        test_visualizer(
            model=model,
            datamodule=datamodule,
            output_dir=cfg.paths.output_dir,
        )

    metric_dict: dict[str, Any] = dict(trainer.callback_metrics)
    if cfg.samplings > 1:
        values = {name: torch.tensor([s[name] for s in samplings]) for name in samplings[0]}
        stats = {f"{name}/mean": v.mean().item() for name, v in values.items()} | {
            f"{name}/std": v.std().item() for name, v in values.items()
        }
        for lg in logger:
            lg.log_metrics(stats)
        metric_dict |= stats
    log_final_metrics(logger, metric_dict)
    log_run_status(logger, "completed")

    return metric_dict, object_dict


def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    evaluate(cfg)


@hydra.main(version_base="1.3", config_path=None, config_name="eval")
def hydra_entry(cfg: DictConfig) -> None:
    """Hydra CLI entry point.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    setup_logging()
    main(cfg)


if __name__ == "__main__":
    hydra_entry()
