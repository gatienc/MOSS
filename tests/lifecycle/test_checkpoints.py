"""Checkpoint lifecycle coverage not exercised by fast-dev-run recipes."""

import os
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import super_resolved_prediction.configs.registry  # noqa: F401
from super_resolved_prediction.eval import evaluate
from super_resolved_prediction.models.flow_matching.segmentation_flow_matching import (
    MOSSFlowLitModule,
)
from super_resolved_prediction.train import MODEL_CONFIG_FILENAME, train
from tests.helpers.experiments import FDRStateCallback, tiny_checkpoint_config


def test_train_resumes_from_last_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A representative recipe saves and resumes its last checkpoint."""
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)
    initial_cfg = tiny_checkpoint_config("train", tmp_path / "initial", max_epochs=1)
    _, initial_objects = train(initial_cfg)

    checkpoint = tmp_path / "initial" / "run" / "checkpoints" / "last.ckpt"
    assert checkpoint.is_file()
    model_config = OmegaConf.load(checkpoint.parent / MODEL_CONFIG_FILENAME)
    assert model_config.model._target_ == initial_cfg.model._target_
    assert model_config.data._target_ == initial_cfg.data._target_
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["global_step"] == initial_objects["trainer"].global_step == 1
    assert saved["run_id"] == initial_cfg.run_id
    assert saved["optimizer_states"]
    initial_callback = next(
        callback
        for callback in initial_objects["callbacks"]
        if isinstance(callback, FDRStateCallback)
    )
    assert initial_callback.global_step_before == 0

    resumed_cfg = tiny_checkpoint_config("train", tmp_path / "resumed", max_epochs=2)
    resumed_cfg.ckpt_path = str(checkpoint)
    metrics, resumed_objects = train(resumed_cfg)

    assert "train/loss" in metrics
    assert "val/miou" in metrics
    assert resumed_objects["trainer"].global_step == 2
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ
    resumed_callback = next(
        callback
        for callback in resumed_objects["callbacks"]
        if isinstance(callback, FDRStateCallback)
    )
    assert resumed_callback.global_step_before == saved["global_step"]
    restored_optimizer = resumed_callback.optimizer_state_before
    saved_optimizer = saved["optimizer_states"][0]
    assert saved_optimizer["state"]
    assert restored_optimizer["param_groups"] == saved_optimizer["param_groups"]
    assert restored_optimizer["state"].keys() == saved_optimizer["state"].keys()
    for parameter_id, state in saved_optimizer["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, restored_optimizer["state"][parameter_id][name])


@pytest.mark.parametrize(
    "recipe",
    [
        "geosr_road_detection_moss_lite",
        "geosr_road_detection_moss_flow",
        "geosr_road_detection_moss_joint",
    ],
)
def test_evaluate_loads_a_training_checkpoint(tmp_path: Path, recipe: str) -> None:
    """Reloading preserves raw predictions, including flow trajectories with fixed noise."""
    _, train_objects = train(
        tiny_checkpoint_config("train", tmp_path / "initial", max_epochs=1, recipe=recipe)
    )
    checkpoint = tmp_path / "initial" / "run" / "checkpoints" / "last.ckpt"
    assert checkpoint.is_file()

    cfg = tiny_checkpoint_config("eval", tmp_path / "evaluation", max_epochs=1, recipe=recipe)
    cfg.ckpt_path = str(checkpoint)
    # Eval samples MOSS-Flow with the recipe's test_sampling; compare the trained sampling.
    if recipe.endswith(("_moss_flow", "_moss_joint")):
        cfg.model_overrides = {"sampling_steps": 1, "argmax_last": True}
    cfg.samplings = 2
    metrics, eval_objects = evaluate(cfg)

    assert any(name.startswith("test/") for name in metrics)
    assert {"test/miou/mean", "test/miou/std"} <= metrics.keys()
    assert ("test/lite/f1" in metrics) == recipe.endswith("_moss_joint")
    assert ("test/lite/chamfer-L1" in metrics) == recipe.endswith("_moss_joint")
    train_objects["datamodule"].setup("test")
    train_batch = next(iter(train_objects["datamodule"].test_dataloader()))
    train_objects["model"].eval()
    eval_objects["model"].eval()
    predictions = []
    for model in (train_objects["model"], eval_objects["model"]):
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            if isinstance(model, MOSSFlowLitModule):
                predictions.append(model.flow_visualization_step(train_batch)[0])
            else:
                predictions.append(
                    model(
                        train_batch["s2"],
                        target_size=train_batch["target"].shape[-2:],
                        temporal_embedding=train_batch["temporal_enc_s2"],
                    )
                )
    for name, parameter in train_objects["model"].state_dict().items():
        torch.testing.assert_close(parameter, eval_objects["model"].state_dict()[name])
    torch.testing.assert_close(*predictions, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "recipe", ["geosr_road_detection_moss_lite", "geosr_road_detection_moss_flow"]
)
def test_compiled_training_tests_its_best_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recipe: str
) -> None:
    """``model.compile`` keeps parameter names, so the post-fit test loads the checkpoint.

    The test stage then runs with the same in-place compilation. Dynamo is disabled to keep the
    test CPU-sized: parameter names depend on how the module is compiled (in place or wrapped),
    not on the generated kernels.
    """
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    cfg = tiny_checkpoint_config("train", tmp_path, max_epochs=1, recipe=recipe)
    cfg.model.compile = True
    cfg.test = True

    metrics, objects = train(cfg)

    assert any(name.startswith("test/") for name in metrics)
    model = objects["model"]
    assert not any("_orig_mod" in name for name in model.state_dict())
    compiled = (
        (model.utae.encoder, model.flow_model)
        if isinstance(model, MOSSFlowLitModule)
        else (model.model,)
    )
    assert all(module._compiled_call_impl is not None for module in compiled)


def test_ema_checkpoints_hold_the_averaged_weights(tmp_path: Path) -> None:
    """With EMA, checkpoints and the post-fit test hold the averaged weights; training resumes."""
    ema = ("+callbacks/ema=default", "callbacks.ema.decay=0.5")
    recipe = "geosr_road_detection_moss_joint"
    cfg = tiny_checkpoint_config(
        "train", tmp_path / "initial", max_epochs=2, recipe=recipe, overrides=ema
    )
    cfg.test = True
    _, objects = train(cfg)

    saved = torch.load(
        objects["trainer"].checkpoint_callback.best_model_path,
        map_location="cpu",
        weights_only=False,
    )
    assert any(
        not torch.equal(value, saved["current_model_state"][name])
        for name, value in saved["state_dict"].items()
    )
    for name, value in objects["model"].state_dict().items():
        torch.testing.assert_close(value, saved["state_dict"][name])

    resumed_cfg = tiny_checkpoint_config(
        "train", tmp_path / "resumed", max_epochs=3, recipe=recipe, overrides=ema
    )
    resumed_cfg.ckpt_path = str(tmp_path / "initial" / "run" / "checkpoints" / "last.ckpt")
    _, resumed_objects = train(resumed_cfg)
    assert resumed_objects["trainer"].global_step == 3
