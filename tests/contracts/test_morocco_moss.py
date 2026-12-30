"""Contract tests for Morocco dataset, DataModule, recipes, and Open-Canopy weight transfer."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra import compose, initialize_config_module
from hydra_zen import instantiate

import super_resolved_prediction.configs.registry  # noqa: F401
from scripts.prepare_morocco_dataset import assign_spatial_folds
from super_resolved_prediction.datamodules.morocco import MoroccoDataModule
from super_resolved_prediction.datasets.morocco import (
    MOROCCO_IGNORE_INDEX,
    MoroccoDataset,
)
from super_resolved_prediction.utils.pretrained import load_pretrained_weights


def _make_synthetic_morocco_dir(tmp_path: Path) -> Path:
    root = tmp_path / "Morocco-S2-TS"
    root.mkdir()
    blocks = []
    specs = [
        # (bound_id, s2_h, s2_w, bbox_s2, fold, offset_days)
        ("b0000", 72, 74, [20, 20, 45, 50], -1, 772),  # pre-2017 train-only
        ("b0001", 110, 95, [15, 15, 90, 80], 0, 0),  # val fold 0 (larger than 60x60!)
        ("b0002", 68, 68, [25, 25, 40, 42], 1, 0),  # train fold 1
    ]
    rng = np.random.default_rng(42)
    for bid, h, w, bbox, fold, offset in specs:
        bdir = root / bid
        bdir.mkdir()
        s2 = rng.uniform(500.0, 3500.0, size=(20, 10, h, w)).astype(np.float32)
        np.save(bdir / "s2.npy", s2)
        lbl = np.full((h * 20, w * 20), MOROCCO_IGNORE_INDEX, dtype=np.int8)
        r0, c0, r1, c1 = bbox
        lbl[r0 * 20 : r1 * 20, c0 * 20 : c1 * 20] = 0
        # Add some binary tree crowns inside bound
        lbl[r0 * 20 + 20 : r0 * 20 + 140, c0 * 20 + 20 : c0 * 20 + 140] = 1
        np.save(bdir / "label_05m.npy", lbl)
        blocks.append(
            {
                "bound_id": bid,
                "tile_2km": "",
                "origin": "orig",
                "s2_shape": list(s2.shape),
                "label_05m_shape": list(lbl.shape),
                "s2_resolution_m": 10.0,
                "label_gsd_m": 0.5,
                "s2_bounds": [0.0, 0.0, w * 10.0, h * 10.0],
                "bound_pixel_bbox_s2": bbox,
                "dates": [f"2020{(i % 12) + 1:02d}{(i % 20) + 1:02d}" for i in range(20)],
                "area_ha": 10.0,
                "num_crowns": 100,
                "valid_pixels_05m": int((lbl != MOROCCO_IGNORE_INDEX).sum()),
                "tree_pixels_05m": int((lbl == 1).sum()),
                "canopy_cover": 0.1,
                "acquisition_date": "2020-06-01",
                "temporal_offset_days": offset,
                "window_clamped": offset > 0,
                "sensor": "WV03",
                "num_cutlines": 1,
                "centroid_x": 0.0,
                "centroid_y": 0.0,
                "cluster_id": fold + 2,
                "fold": fold,
            }
        )
    index = {
        "num_blocks": len(blocks),
        "num_folds": 5,
        "cluster_km": 15.0,
        "label_gsd_m": 0.5,
        "ignore_index": MOROCCO_IGNORE_INDEX,
        "assets": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
        "s2_mean": [2000.0] * 10,
        "s2_std": [1000.0] * 10,
        "blocks": blocks,
    }
    (root / "dataset_index.json").write_text(json.dumps(index))
    return root


def test_assign_spatial_folds_keeps_clusters_together_and_pre2017_train_only() -> None:
    records = [
        {
            "bound_id": "pre",
            "centroid_x": 0.0,
            "centroid_y": 0.0,
            "area_ha": 50.0,
            "num_crowns": 500,
            "temporal_offset_days": 56,
        },
        {
            "bound_id": "a1",
            "centroid_x": 100000.0,
            "centroid_y": 0.0,
            "area_ha": 30.0,
            "num_crowns": 300,
            "temporal_offset_days": 0,
        },
        {
            "bound_id": "a2",
            "centroid_x": 102000.0,
            "centroid_y": 1000.0,
            "area_ha": 20.0,
            "num_crowns": 200,
            "temporal_offset_days": 0,
        },
        {
            "bound_id": "b1",
            "centroid_x": 300000.0,
            "centroid_y": 0.0,
            "area_ha": 40.0,
            "num_crowns": 400,
            "temporal_offset_days": 0,
        },
    ]
    assigned = assign_spatial_folds(records, num_folds=2, cluster_km=15.0)
    assert assigned["pre"][1] == -1
    assert assigned["a1"][0] == assigned["a2"][0]
    assert assigned["a1"][1] == assigned["a2"][1]
    assert assigned["a1"][1] != assigned["b1"][1]


def test_morocco_dataset_eval_tiling_covers_every_pixel_once_and_supports_15m_and_05m(
    tmp_path: Path,
) -> None:
    root = _make_synthetic_morocco_dir(tmp_path)
    raw_lbl = np.load(root / "b0001" / "label_05m.npy")
    expected_valid = int((raw_lbl != MOROCCO_IGNORE_INDEX).sum())
    expected_trees = int((raw_lbl == 1).sum())

    # Native 0.5 m grid -> exact pixel-for-pixel coverage across non-overlapping tiles
    ds_05 = MoroccoDataset(root=root, split="val", fold=0, patch_size_s2=60, target_gsd=0.5)
    assert len(ds_05) == 4  # 75x65 S2 bbox tiled by 60x60 -> 2x2 tiles
    total_valid = 0
    total_trees = 0
    for i in range(len(ds_05)):
        sample = ds_05[i]
        assert sample["s2"].shape == (20, 10, 60, 60)
        assert sample["target"].shape == (1200, 1200)
        total_valid += int((sample["target"] != MOROCCO_IGNORE_INDEX).sum())
        total_trees += int((sample["target"] == 1).sum())
    assert total_valid == expected_valid
    assert total_trees == expected_trees

    # 1.5 m grid via nearest-neighbor resizing -> (400, 400), discrete values only
    ds_15 = MoroccoDataset(root=root, split="val", fold=0, patch_size_s2=60, target_gsd=1.5)
    sample_15 = ds_15[0]
    assert sample_15["s2"].shape == (20, 10, 60, 60)
    assert sample_15["target"].shape == (400, 400)
    assert set(sample_15["target"].unique().tolist()).issubset({MOROCCO_IGNORE_INDEX, 0, 1})

    # Plot works cleanly with ignore mask
    fig = ds_15.plot(sample_15)
    plt.close(fig)

    # Pre-2017 block only appears in train when enabled and within temporal offset cap
    ds_train_all = MoroccoDataset(root=root, split="train", fold=0, include_pre_2017_in_train=True)
    ds_train_s2 = MoroccoDataset(root=root, split="train", fold=0, include_pre_2017_in_train=False)
    ds_train_90d = MoroccoDataset(
        root=root, split="train", fold=0, max_train_temporal_offset_days=90
    )
    ds_train_cap = MoroccoDataset(
        root=root, split="train", fold=0, train_stride_s2=10, max_train_crops_per_block=2
    )
    assert {b["bound_id"] for b in ds_train_all.blocks} == {"b0000", "b0002"}
    assert {b["bound_id"] for b in ds_train_s2.blocks} == {"b0002"}
    assert {b["bound_id"] for b in ds_train_90d.blocks} == {"b0002"}
    assert len(ds_train_cap) == 4  # 2 train blocks * capped at 2 crops each


def test_morocco_datamodule_batches_and_recipes_compose(tmp_path: Path) -> None:
    root = _make_synthetic_morocco_dir(tmp_path)
    dm = MoroccoDataModule(
        data_dir=str(root),
        fold=0,
        batch_size=2,
        eval_batch_size=2,
        num_workers=0,
        pin_memory=False,
    )
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    assert batch["s2"].shape == (2, 16, 10, 60, 60)
    assert batch["temporal_enc_s2"].shape == (2, 16)
    assert batch["target"].shape == (2, 400, 400)
    assert batch["target_doy"].shape == (2,)
    assert torch.allclose(batch["target_doy"], torch.full((2,), 153.0))  # 2020-06-01 = DOY 153

    # Training-time DOY jitter perturbs train DOY within +/-10d while keeping val exact.
    dm_jit = MoroccoDataModule(
        data_dir=str(root),
        fold=0,
        batch_size=2,
        eval_batch_size=2,
        num_workers=0,
        pin_memory=False,
        target_doy_jitter_days=10.0,
    )
    dm_jit.setup("fit")
    tr_b = next(iter(dm_jit.train_dataloader()))
    va_b = next(iter(dm_jit.val_dataloader()))
    assert (tr_b["target_doy"] - 153.0).abs().max().item() <= 10.0 + 1e-4
    assert not torch.allclose(tr_b["target_doy"], torch.full_like(tr_b["target_doy"], 153.0))
    assert torch.allclose(va_b["target_doy"], torch.full_like(va_b["target_doy"], 153.0))

    with initialize_config_module(version_base="1.3", config_module="super_resolved_prediction"):
        cfg_lite = compose(config_name="train", overrides=["experiment=morocco_moss_lite"])
        cfg_joint = compose(config_name="train", overrides=["experiment=morocco_moss_joint"])
        cfg_05 = compose(
            config_name="train", overrides=["experiment=morocco_moss_lite", "data.target_gsd=0.5"]
        )
    assert cfg_lite.model.target_gsd == 1.5
    assert cfg_05.model.target_gsd == 0.5
    assert cfg_joint.model.flow_head.channels == 1


def test_pretrained_transfer_lite_and_joint_roundtrip(tmp_path: Path) -> None:
    with initialize_config_module(version_base="1.3", config_module="super_resolved_prediction"):
        cfg_lite = compose(
            config_name="train",
            overrides=["experiment=morocco_moss_lite", "model.compile=false"],
        )
        cfg_joint = compose(
            config_name="train",
            overrides=["experiment=morocco_moss_joint", "model.compile=false"],
        )
    lite = instantiate(cfg_lite.model)
    joint = instantiate(cfg_joint.model)

    # Save Stage-1 MOSS-Lite checkpoint and transfer into Stage-2 MOSS-Joint
    stage1_ckpt = tmp_path / "stage1_lite.ckpt"
    torch.save({"state_dict": lite.state_dict()}, stage1_ckpt)
    stats = load_pretrained_weights(joint, stage1_ckpt, scope="encoder_and_head")
    assert stats["encoder"] == 149
    assert stats["head"] == 16
    assert torch.equal(
        lite.model.encoder.in_conv.in_conv.conv.conv[0].weight,
        joint.utae.encoder.in_conv.in_conv.conv.conv[0].weight,
    )
    assert torch.equal(lite.model.seg_head.classifier.weight, joint.feature_head.classifier.weight)

    # If the real Jean Zay Open-Canopy checkpoint is present locally, verify real weight transfer!
    real_ckpt = Path("checkpoints/open_canopy_58306711/epoch_076.ckpt")
    if real_ckpt.exists():
        fresh_lite = instantiate(cfg_lite.model)
        before_cls = fresh_lite.model.seg_head.classifier.weight.clone()
        oc_stats = load_pretrained_weights(fresh_lite, real_ckpt, scope="encoder_and_refine")
        assert oc_stats["encoder"] == 149
        assert oc_stats["head"] == 14
        assert torch.equal(fresh_lite.model.seg_head.classifier.weight, before_cls)


def test_target_doy_film_identity_gradients_and_flow_integration() -> None:
    from super_resolved_prediction.models.moss.components.heads import (
        ProgressiveUpsampleHead,
        TargetDoyFiLM,
    )

    film = TargetDoyFiLM(channels=32, hidden_dim=64, num_harmonics=2)
    x = torch.randn(2, 32, 16, 16, requires_grad=True)
    doy = torch.tensor([15.0, 210.0])

    # Exact identity at zero initialization
    y = film(x, doy)
    assert torch.allclose(y, x, atol=1e-6)

    # First-step gradients are immediately non-zero for both gamma and beta projections
    (y * torch.randn_like(y)).sum().backward()
    out_proj = film.mlp[-1]
    assert isinstance(out_proj, torch.nn.Linear)
    assert out_proj.weight.grad is not None and out_proj.weight.grad.abs().sum().item() > 0.0
    assert out_proj.bias.grad is not None and out_proj.bias.grad.abs().sum().item() > 0.0

    # Annual periodicity: DOY 1 and DOY 366.25 produce identical modulation after non-zero weights
    with torch.no_grad():
        out_proj.weight.normal_(0.0, 0.1)
        out_proj.bias.normal_(0.0, 0.1)
        x_const = torch.randn(1, 32, 8, 8)
        y1 = film(x_const, torch.tensor([1.0]))
        y2 = film(x_const, torch.tensor([366.25]))
        assert torch.allclose(y1, y2, atol=1e-5)

    # ProgressiveUpsampleHead applies DOY FiLM after bilinear upsampling before both heads
    head = ProgressiveUpsampleHead(
        feature_dim=32, num_classes=1, last_refine_hidden_dim=[64, 32], use_target_doy_film=True
    )
    feats = torch.randn(2, 32, 12, 12)
    cond = head.forward_features(feats, (40, 40), target_doy=doy)
    assert cond.shape == (2, 32, 40, 40)
    assert head.classify(cond).shape == (2, 1, 40, 40)

    # Full Hydra composition + Open-Canopy encoder weight transfer with use_target_doy_film=true
    with initialize_config_module(version_base="1.3", config_module="super_resolved_prediction"):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=morocco_moss_joint_ema",
                "head.head.use_target_doy_film=true",
                "model.compile=false",
            ],
        )
    model = instantiate(cfg.model)
    assert model.feature_head.doy_film is not None
    real_ckpt = Path("checkpoints/open_canopy_58306711/epoch_076.ckpt")
    if real_ckpt.exists():
        stats = load_pretrained_weights(model, real_ckpt, scope="encoder")
        assert stats["encoder"] == 149
        # Output projection remains strictly zero-initialized after encoder warm-start
        out_lin = model.feature_head.doy_film.mlp[-1]
        assert float(out_lin.weight.abs().max()) == 0.0
        assert float(out_lin.bias.abs().max()) == 0.0


def test_3class_binlite_default_configs_compose_and_step() -> None:
    with initialize_config_module(version_base="1.3", config_module="super_resolved_prediction"):
        cfg_15 = compose(
            config_name="train",
            overrides=[
                "experiment=morocco_moss_joint_3class_binlite_ema",
                "model.compile=false",
            ],
        )
        cfg_05 = compose(
            config_name="train",
            overrides=[
                "experiment=morocco_moss_joint_3class_binlite_05m_ema",
                "model.compile=false",
            ],
        )

    assert cfg_15.data.num_classes == 3 and cfg_15.data.target_gsd == 1.5
    assert cfg_05.data.num_classes == 3 and cfg_05.data.target_gsd == 0.5
    assert cfg_05.data.patch_size_s2 == 60 and cfg_05.data.batch_size == 2
    assert cfg_05.trainer.accumulate_grad_batches == 6
    assert cfg_15.head.head.num_classes == 1 and cfg_15.head.head.norm == "batch"
    assert cfg_15.model.joint_lite.binary_target is True
    assert cfg_15.model.encoder.ltae_target_doy_rel_bias is True
    assert cfg_15.data.target_doy_jitter_days == 10.0
    assert cfg_05.model.encoder.ltae_target_doy_rel_bias is True
    assert cfg_05.model.flow_model.num_blocks == 6 and cfg_05.model.flow_model.max_channels == 64
    assert cfg_15.logger.wandb.project == "Morocco-trees"

    model = instantiate(cfg_15.model)
    assert model.flow_head.num_classes == 3
    assert model.feature_head.classifier.out_channels == 1
    assert model.joint_lite is not None and model.joint_lite.binary_target is True

    # Verify binary_target collapses {0, 1, 2} -> {0, 1} while preserving -100 ignore_index
    logits = torch.randn(2, 1, 8, 8)
    target = torch.tensor(
        [[[-100, 0, 1, 2] * 2 for _ in range(8)], [[0, 1, 2, -100] * 2 for _ in range(8)]]
    )
    loss, preds = model.joint_lite.step(logits, target)
    assert torch.isfinite(loss)
    assert set(preds.unique().tolist()).issubset({0, 1})
    bin_tgt = model.joint_lite.prepare_target(target)
    assert set(bin_tgt.unique().tolist()) == {-100, 0, 1}


def test_ltae_target_doy_conditioning_identity_gradients_and_transfer() -> None:
    from super_resolved_prediction.models.moss.components.ltae import LTAE2d

    torch.manual_seed(0)
    ltae_base = LTAE2d(
        in_channels=32, n_head=8, d_k=4, mlp=[64, 32], d_model=64, dropout=0.0, return_att=True
    ).eval()
    ltae_cond = LTAE2d(
        in_channels=32,
        n_head=8,
        d_k=4,
        mlp=[64, 32],
        d_model=64,
        dropout=0.0,
        return_att=True,
        target_doy_query=True,
        target_doy_rel_bias=True,
    ).eval()
    ltae_cond.load_state_dict(ltae_base.state_dict(), strict=False)

    x = torch.randn(2, 6, 32, 4, 4)
    te = torch.tensor(
        [[15.0, 60.0, 120.0, 180.0, 240.0, 310.0], [30.0, 90.0, 150.0, 210.0, 270.0, 340.0]]
    )
    td = torch.tensor([150.0, 300.0])

    out_base, att_base = ltae_base(x, temporal_embedding=te)
    out_cond, att_cond = ltae_cond(x, temporal_embedding=te, target_doy=td)
    assert torch.allclose(out_cond, out_base, atol=1e-6)
    assert torch.allclose(att_cond, att_base, atol=1e-6)

    # First backward pass must produce non-zero gradients for both zero-init output projections
    ltae_cond.train()
    out_tr, _ = ltae_cond(x, temporal_embedding=te, target_doy=td)
    out_tr.pow(2).mean().backward()
    assert ltae_cond.target_query_mlp is not None
    assert ltae_cond.rel_bias_mlp is not None
    assert float(ltae_cond.target_query_mlp[-1].weight.grad.abs().sum()) > 0.0
    assert float(ltae_cond.rel_bias_mlp[-1].weight.grad.abs().sum()) > 0.0

    # Hydra composition + full 163-tensor encoder_and_refine pretrained transfer
    with initialize_config_module(version_base="1.3", config_module="super_resolved_prediction"):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=morocco_moss_joint_3class_binlite_ema",
                "model.encoder.ltae_target_doy_query=true",
                "model.encoder.ltae_target_doy_rel_bias=true",
                "model.compile=false",
            ],
        )
    model = instantiate(cfg.model)
    real_ckpt = Path("checkpoints/open_canopy_58306711/epoch_076.ckpt")
    if real_ckpt.exists():
        stats = load_pretrained_weights(model, real_ckpt, scope="encoder_and_refine")
        assert stats["encoder"] == 149
        assert stats["head"] == 14
