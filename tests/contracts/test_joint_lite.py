"""Known-answer tests of MOSS-Joint (MOSS-Lite trained jointly inside MOSS-Flow)."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from hydra import compose, initialize
from hydra_zen import instantiate
from lightning import Trainer
from torch import nn

from super_resolved_prediction.callbacks.delayed_early_stopping import DelayedEarlyStopping
from super_resolved_prediction.models.flow_matching.components.joint_lite import (
    JointLiteTraining,
)
from tests.helpers.experiments import configure_fdr


def test_lite_weight_follows_a_half_cosine_then_stays_at_its_end_value() -> None:
    joint_lite = JointLiteTraining(nn.CrossEntropyLoss(), transition_epochs=50.0)

    weights = [joint_lite.lite_weight(epoch) for epoch in (0.0, 25.0, 50.0, 80.0)]

    assert weights == pytest.approx([0.9, 0.5, 0.1, 0.1])
    assert joint_lite.is_active(49.0) and not joint_lite.is_active(50.0)


def test_joint_training_loss_mixes_the_lite_and_flow_losses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """At epoch 50 of 100, both losses have weight 0.5."""
    recipe = "pastis_moss_joint"
    with initialize(version_base="1.3", config_path=None):
        cfg = compose(config_name="train", overrides=[f"experiment={recipe}"])
    configure_fdr(cfg, recipe, tmp_path)
    model = instantiate(cfg.model)
    model._trainer = SimpleNamespace(num_training_batches=4, current_epoch=50)
    logged: dict[str, float] = {}
    monkeypatch.setattr(model, "log", lambda name, value, **_: logged.__setitem__(name, value))
    # PASTIS: 10 m inputs and 1 m labels, the 1 m prediction grid of both heads.
    batch = {
        "s2": torch.randn(2, 3, 10, 16, 16),
        "temporal_enc_s2": torch.tensor([[10.0, 50.0, 90.0]] * 2),
        "target": torch.randint(0, 20, (2, 160, 160)),
    }

    loss = model.training_step(batch, batch_idx=0)

    assert logged["train/w_lite"] == pytest.approx(0.5)
    torch.testing.assert_close(
        loss, 0.5 * logged["train/lite_loss"] + 0.5 * logged["train/flow_loss"]
    )


def test_early_stopping_counts_only_after_the_joint_transition(tmp_path: Path) -> None:
    """A flat metric stops a patience-1 run at epoch 101, not during the 100-epoch transition."""
    recipe = "pastis_moss_joint"
    with initialize(version_base="1.3", config_path=None):
        cfg = compose(config_name="train", overrides=[f"experiment={recipe}"])
    configure_fdr(cfg, recipe, tmp_path)
    model = instantiate(cfg.model)
    trainer = SimpleNamespace(
        lightning_module=model,
        callback_metrics={"val/refined_miou": torch.tensor(0.5)},
        fast_dev_run=False,
        should_stop=False,
        current_epoch=0,
        strategy=SimpleNamespace(reduce_boolean_decision=lambda decision, all: decision),
    )
    model._trainer = trainer
    early_stopping = DelayedEarlyStopping(monitor="val/refined_miou", mode="max", patience=1)

    for epoch in range(95, 110):
        trainer.current_epoch = epoch
        early_stopping._run_early_stopping_check(cast(Trainer, trainer))
        if trainer.should_stop:
            break

    assert early_stopping.stopped_epoch == 101
