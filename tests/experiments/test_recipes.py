"""CPU train/validation/test contracts for every registered Hydra experiment."""

from pathlib import Path

import lightning as L
import pytest
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

from super_resolved_prediction.callbacks.patience_monitor import PatienceMonitorCallback
from super_resolved_prediction.callbacks.stop_on_signal import StopOnSignalCallback
from super_resolved_prediction.train import train
from tests.helpers.experiments import (
    FDR_SEED,
    FDRStateCallback,
    configure_fdr,
    registered_experiments,
)


@pytest.mark.parametrize("recipe", registered_experiments())
def test_experiment_runs_full_lifecycle(recipe: str, tmp_path: Path) -> None:
    """Each recipe composes for train/eval and optimizes its intended parameters on CPU."""
    L.seed_everything(FDR_SEED, workers=True)
    with initialize(version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"experiment={recipe}"])
        # Resolve eval's instantiated components, but leave runtime-only fields lazy. Actual
        # checkpoint reload is covered by representative cases in tests/lifecycle/test_checkpoints.py.
        eval_cfg = compose(config_name="eval", overrides=[f"experiment={recipe}"])
        for key in ("model", "data"):
            OmegaConf.to_container(eval_cfg[key], resolve=True, throw_on_missing=True)

    configure_fdr(cfg, recipe, tmp_path)
    cfg.trainer.fast_dev_run = True
    metrics, objects = train(cfg)

    assert {name.split("/", 1)[0] for name in metrics if "/" in name} >= {"train", "val", "test"}
    assert cfg.optimized_metric in metrics
    for name, value in metrics.items():
        assert torch.isfinite(torch.as_tensor(value)).all(), name

    model = objects["model"]
    batch = next(iter(objects["datamodule"].test_dataloader()))
    model.eval()
    with torch.inference_mode():
        loss, prediction, target = model.model_step(batch)
    assert torch.isfinite(loss)
    assert torch.isfinite(prediction).all()
    assert prediction.shape == target.shape

    # SIGUSR1 must stop every recipe gracefully so a timed-out job still tests its checkpoint.
    assert any(isinstance(cb, StopOnSignalCallback) for cb in objects["callbacks"])
    assert any(isinstance(cb, PatienceMonitorCallback) for cb in objects["callbacks"])
    state = next(cb for cb in objects["callbacks"] if isinstance(cb, FDRStateCallback))
    assert objects["trainer"].global_step == 1
    assert any(
        not torch.equal(state.before[name], state.after[name])
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            torch.testing.assert_close(state.before[name], state.after[name], rtol=0, atol=0)
