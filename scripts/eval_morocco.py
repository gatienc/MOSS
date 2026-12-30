"""Evaluate Morocco MOSS checkpoints with pixel, spatial, object-count, and probabilistic metrics.

Reports:
- Pixel Tree F1 / Precision / Recall (+ per-class outer/inner F1 for 3-class models)
- Per-tile & per-block canopy cover %: MAE, RMSE, Bias, R², r, Fair CRPS, Spread--Skill Ratio
- Multi-scale (10 m, 25 m, 50 m) canopy fraction: Fair CRPS, Spread--Skill Ratio, FSS
- Object / tree count (binary CC + 3-class separated crowns): MAE, Bias, R², r, Fair CRPS, SSR
- Boundary Chamfer-L1 distance (meters, symmetric + directional)

Usage::

    CUDA_VISIBLE_DEVICES=1 uv run python -m scripts.eval_morocco \\
        --ckpt logs/train/runs/qljx0cl2/checkpoints/epoch_101.ckpt \\
        --fold 1 --sampler euler --steps 20 --num-draws 8
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from hydra import compose, initialize_config_module
from hydra_zen import instantiate
from omegaconf import OmegaConf

import super_resolved_prediction.configs.registry  # noqa: F401
from scripts._morocco_metrics import (
    compute_fss_from_fractions,
    count_3class_crowns,
    crown_size_distribution_metrics,
    extract_crown_areas_m2,
    fair_crps,
    local_canopy_fractions,
    regression_metrics,
    spread_skill_ratio,
)
from super_resolved_prediction.datamodules.morocco import MoroccoDataModule, NormStatsSource
from super_resolved_prediction.datasets.morocco import MOROCCO_IGNORE_INDEX
from super_resolved_prediction.models.flow_matching.components.discrete_flow import (
    sample_uniform_state,
)
from super_resolved_prediction.models.flow_matching.segmentation_flow_matching import (
    MOSSFlowLitModule,
)
from super_resolved_prediction.utils.metrics.chamfer_distance import ChamferDistance

DEFAULT_SCALES_M: tuple[float, ...] = (10.0, 25.0, 50.0)


def _binary_f1_stats(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return f1, prec, rec


def _load_model_and_meta(
    ckpt_path: Path,
    *,
    experiment: str | None,
    share_last_refine: bool,
    fold: int,
    data_dir: str,
    target_gsd: float | None,
    patch_size_s2: int | None,
    device: torch.device,
) -> tuple[MOSSFlowLitModule, int, NormStatsSource, float, int, bool]:
    mc_path = ckpt_path.parent / "model_config.yaml"
    if mc_path.exists() and experiment is None:
        cfg = OmegaConf.load(mc_path)
        cfg.model.compile = False
        num_classes = int(cfg.model.get("num_classes", cfg.data.get("num_classes", 2)))
        norm_stats = cast(NormStatsSource, str(cfg.data.get("norm_stats", "open_canopy")))
        resolved_gsd = float(
            target_gsd if target_gsd is not None else cfg.data.get("target_gsd", 1.5)
        )
        resolved_patch = int(
            patch_size_s2 if patch_size_s2 is not None else cfg.data.get("patch_size_s2", 60)
        )
        drop_cloudy = bool(cfg.data.get("drop_cloudy_frames", False))
    else:
        exp = experiment or "morocco_moss_joint"
        resolved_gsd = float(target_gsd if target_gsd is not None else 1.5)
        resolved_patch = int(patch_size_s2 if patch_size_s2 is not None else 60)
        overrides = [
            f"experiment={exp}",
            "model.compile=false",
            f"data.fold={fold}",
            f"data.data_dir={data_dir}",
            f"data.target_gsd={resolved_gsd}",
            f"data.patch_size_s2={resolved_patch}",
        ]
        if share_last_refine:
            overrides.append("+head.head.share_last_refine=true")
        with initialize_config_module(version_base="1.3", config_module="super_resolved_prediction"):
            cfg = compose(config_name="train", overrides=overrides)
        num_classes = int(cfg.model.get("num_classes", cfg.data.get("num_classes", 2)))
        norm_stats = cast(NormStatsSource, str(cfg.data.get("norm_stats", "open_canopy")))
        drop_cloudy = bool(cfg.data.get("drop_cloudy_frames", False))

    model = cast(MOSSFlowLitModule, instantiate(cfg.model).to(device).eval())
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    return model, num_classes, norm_stats, resolved_gsd, resolved_patch, drop_cloudy


def evaluate_checkpoint(
    ckpt_path: Path,
    *,
    experiment: str | None = None,
    share_last_refine: bool = False,
    fold: int = 1,
    data_dir: str = "data/Morocco-S2-TS",
    target_gsd: float | None = None,
    patch_size_s2: int | None = None,
    sampler: str = "euler",
    steps: int = 20,
    corrector_strength: float = 10.0,
    guidance_scale: float = 1.0,
    num_draws: int = 8,
    scales_m: tuple[float, ...] = DEFAULT_SCALES_M,
    device_str: str = "cuda",
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Score one MOSS-Joint/MOSS-Flow checkpoint across pixel, spatial, count, and CRPS metrics."""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model, num_classes, norm_stats, resolved_gsd, resolved_patch, drop_cloudy = _load_model_and_meta(
        ckpt_path,
        experiment=experiment,
        share_last_refine=share_last_refine,
        fold=fold,
        data_dir=data_dir,
        target_gsd=target_gsd,
        patch_size_s2=patch_size_s2,
        device=device,
    )
    target_gsd = resolved_gsd
    model.sampler = cast(Literal["euler", "corrector"], sampler)
    model.sampling_steps = steps
    model.corrector_strength = corrector_strength
    model.guidance_scale = guidance_scale
    model.argmax_last = True

    dm = MoroccoDataModule(
        data_dir=data_dir,
        fold=fold,
        num_classes=num_classes,
        patch_size_s2=resolved_patch,
        target_gsd=target_gsd,
        norm_stats=norm_stats,
        drop_cloudy_frames=drop_cloudy,
        eval_batch_size=1,
        test_batch_size=1,
        num_workers=4,
        pin_memory=device.type == "cuda",
    )
    dm.setup("test")
    assert dm.data_test is not None
    loader = dm.test_dataloader()

    # Accumulators
    draw0_tp = draw0_fp = draw0_fn = 0
    ens_tp = ens_fp = ens_fn = 0
    cls_stats = {c: [0, 0, 0] for c in range(1, num_classes)}
    lite_probs_all: list[np.ndarray] = []
    gt_all: list[np.ndarray] = []

    tile_gt_cov: list[float] = []
    tile_flow_cov_ens: list[np.ndarray] = []  # each (K,)
    tile_lite_cov: list[float] = []

    tile_gt_cc: list[float] = []
    tile_flow_cc_ens: list[np.ndarray] = []
    tile_gt_3c_cnt: list[float] = []
    tile_flow_3c_cnt_ens: list[np.ndarray] = []

    # Per-block accumulators preserving draw index k across tiles in the same block
    blk_valid: dict[str, int] = defaultdict(int)
    blk_gt_pos: dict[str, float] = defaultdict(float)
    blk_flow_pos: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(num_draws, dtype=np.float64))
    blk_lite_pos: dict[str, float] = defaultdict(float)
    blk_gt_cc: dict[str, float] = defaultdict(float)
    blk_flow_cc: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(num_draws, dtype=np.float64))
    blk_gt_3c: dict[str, float] = defaultdict(float)
    blk_flow_3c: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(num_draws, dtype=np.float64))

    scale_ens: dict[float, list[np.ndarray]] = {s: [] for s in scales_m}
    scale_gt: dict[float, list[np.ndarray]] = {s: [] for s in scales_m}
    gt_crown_areas: list[np.ndarray] = []
    pred_crown_areas: list[np.ndarray] = []
    gt_cls_px = np.zeros(num_classes, dtype=np.int64)
    pred_cls_px = np.zeros(num_classes, dtype=np.int64)
    chamfer = ChamferDistance(ignore_index=MOROCCO_IGNORE_INDEX, void_dilation=2, max_distance=20.0)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )
    with torch.no_grad(), amp_ctx:
        for idx, batch in enumerate(loader):
            tile = dm.data_test._eval_tiles[idx]
            bid = str(dm.data_test.blocks[tile.block_idx]["bound_id"])
            b_gpu = {k: v.to(device) for k, v in batch.items()}
            cond = model._condition_features(b_gpu)
            target = b_gpu["target"]  # (1, H, W)
            valid_t = target != MOROCCO_IGNORE_INDEX

            logits = model.feature_head.classify(cond)
            if logits.shape[1] > 1:
                lite_prob = (1.0 - logits.softmax(dim=1)[:, 0]).float()
            else:
                lite_prob = logits[:, 0].sigmoid().float()

            draws_cls: list[np.ndarray] = []
            for draw in range(num_draws):
                gen = torch.Generator(device=device).manual_seed(idx * 1000 + draw)
                initial = sample_uniform_state(model.flow_head, cond, generator=gen)
                endpoint = model._sample_flow(cond, initial, generator=gen)
                decoded = model.decode(endpoint)  # (1, H, W)
                draws_cls.append(decoded[0].cpu().numpy().astype(np.uint8))

            draws_arr = np.stack(draws_cls, axis=0)  # (K, H, W)
            draws_tree = draws_arr > 0
            gt_np = target[0].cpu().numpy().astype(np.int8)
            valid_np = valid_t[0].cpu().numpy()
            gt_tree_np = gt_np > 0
            lite_np = lite_prob[0].cpu().numpy()

            # Pixel metrics (Draw 0 and ensemble-mean >= 0.5)
            tv_raw = gt_np[valid_np]
            tv_tree = gt_tree_np[valid_np]
            d0_tree = draws_tree[0][valid_np]
            draw0_tp += int((d0_tree & tv_tree).sum())
            draw0_fp += int((d0_tree & (~tv_tree)).sum())
            draw0_fn += int(((~d0_tree) & tv_tree).sum())

            ens_prob = draws_tree.mean(axis=0)
            ens_bin = ens_prob[valid_np] >= 0.5
            ens_tp += int((ens_bin & tv_tree).sum())
            ens_fp += int((ens_bin & (~tv_tree)).sum())
            ens_fn += int(((~ens_bin) & tv_tree).sum())

            if num_classes > 2:
                d0_raw = draws_arr[0][valid_np]
                for c in range(1, num_classes):
                    cls_stats[c][0] += int(((d0_raw == c) & (tv_raw == c)).sum())
                    cls_stats[c][1] += int(((d0_raw == c) & (tv_raw != c)).sum())
                    cls_stats[c][2] += int(((d0_raw != c) & (tv_raw == c)).sum())

            # Canopy cover % ensembles (tile & block)
            n_val = int(valid_np.sum())
            gt_pos = float(tv_tree.sum())
            fl_pos_k = draws_tree[:, valid_np].sum(axis=1).astype(np.float64)  # (K,)
            lt_pos = float(lite_np[valid_np].sum())
            tile_gt_cov.append(100.0 * gt_pos / max(n_val, 1))
            tile_flow_cov_ens.append(100.0 * fl_pos_k / max(n_val, 1))
            tile_lite_cov.append(100.0 * lt_pos / max(n_val, 1))

            blk_valid[bid] += n_val
            blk_gt_pos[bid] += gt_pos
            blk_flow_pos[bid] += fl_pos_k
            blk_lite_pos[bid] += lt_pos

            # Multi-scale local canopy fractions (10 m, 25 m, 50 m)
            for sc_m in scales_m:
                w_px = max(1, round(sc_m / target_gsd))
                ef, gf = local_canopy_fractions(draws_tree, gt_tree_np, valid_np, window_px=w_px)
                if ef.shape[0] > 0:
                    scale_ens[sc_m].append(ef)
                    scale_gt[sc_m].append(gf)

            # Object / tree counts & crown area distributions per tile & per block
            gt_areas = extract_crown_areas_m2(gt_np, valid_np, gsd=target_gsd)
            gt_crown_areas.append(gt_areas)
            gt_cc = float(gt_areas.size)
            fl_areas_list = [
                extract_crown_areas_m2(draws_arr[k], valid_np, gsd=target_gsd)
                for k in range(num_draws)
            ]
            pred_crown_areas.extend(fl_areas_list)
            fl_cc_k = np.asarray([float(a.size) for a in fl_areas_list], dtype=np.float64)
            for c in range(num_classes):
                gt_cls_px[c] += int((tv_raw == c).sum())
                pred_cls_px[c] += int((draws_arr[:, valid_np] == c).sum())
            tile_gt_cc.append(gt_cc)
            tile_flow_cc_ens.append(fl_cc_k)
            blk_gt_cc[bid] += gt_cc
            blk_flow_cc[bid] += fl_cc_k

            if num_classes > 2:
                gt_3c = float(count_3class_crowns(gt_np, valid_np))
                fl_3c_k = np.asarray(
                    [count_3class_crowns(draws_arr[k], valid_np) for k in range(num_draws)],
                    dtype=np.float64,
                )
                tile_gt_3c_cnt.append(gt_3c)
                tile_flow_3c_cnt_ens.append(fl_3c_k)
                blk_gt_3c[bid] += gt_3c
                blk_flow_3c[bid] += fl_3c_k

            # Boundary Chamfer-L1 (m) on binary tree masks across all K draws
            gt_bin_t = torch.where(
                valid_t[0], (target[0] > 0).long(), torch.full_like(target[0], MOROCCO_IGNORE_INDEX)
            ).cpu()
            draws_bin_t = torch.from_numpy(draws_tree.astype(np.int64))
            chamfer.update(
                draws_bin_t,
                gt_bin_t.unsqueeze(0).expand(num_draws, -1, -1),
                gsd=target_gsd,
            )

            lite_probs_all.append(lite_np[valid_np])
            gt_all.append(tv_tree.astype(np.int8))

    # Aggregate all metrics
    f1_d0, prec_d0, rec_d0 = _binary_f1_stats(draw0_tp, draw0_fp, draw0_fn)
    f1_ens, prec_ens, rec_ens = _binary_f1_stats(ens_tp, ens_fp, ens_fn)

    gt_t = np.asarray(tile_gt_cov, dtype=np.float64)
    fl_t_ens = np.stack(tile_flow_cov_ens, axis=0)  # (N_tiles, K)
    lt_t = np.asarray(tile_lite_cov, dtype=np.float64)
    fl_tile_m = regression_metrics(fl_t_ens.mean(axis=1), gt_t)
    fl_tile_crps = fair_crps(fl_t_ens, gt_t)
    fl_tile_ssr = spread_skill_ratio(fl_t_ens, gt_t)
    lt_tile_m = regression_metrics(lt_t, gt_t)

    bids = sorted(blk_valid.keys())
    blk_gt = np.asarray([100.0 * blk_gt_pos[b] / blk_valid[b] for b in bids], dtype=np.float64)
    blk_fl_ens = np.stack([100.0 * blk_flow_pos[b] / blk_valid[b] for b in bids], axis=0)
    blk_lt = np.asarray([100.0 * blk_lite_pos[b] / blk_valid[b] for b in bids], dtype=np.float64)
    fl_blk_m = regression_metrics(blk_fl_ens.mean(axis=1), blk_gt)
    fl_blk_crps = fair_crps(blk_fl_ens, blk_gt)
    fl_blk_ssr = spread_skill_ratio(blk_fl_ens, blk_gt)
    lt_blk_m = regression_metrics(blk_lt, blk_gt)

    # Multi-scale local canopy fraction metrics (10 m, 25 m, 50 m)
    multiscale_res: dict[str, dict[str, float]] = {}
    for sc_m in scales_m:
        ef_all = (
            np.concatenate(scale_ens[sc_m], axis=0)
            if scale_ens[sc_m]
            else np.empty((0, num_draws))
        )
        gf_all = np.concatenate(scale_gt[sc_m], axis=0) if scale_gt[sc_m] else np.empty((0,))
        fss_m = compute_fss_from_fractions(ef_all, gf_all)
        ssr_m = spread_skill_ratio(ef_all * 100.0, gf_all * 100.0)
        multiscale_res[f"{int(sc_m)}m"] = {
            "n_windows": int(gf_all.shape[0]),
            "crps_pct": fair_crps(ef_all * 100.0, gf_all * 100.0),
            "rmse_pct": ssr_m["rmse"],
            "spread_pct": ssr_m["spread"],
            "ssr": ssr_m["ssr"],
            "fss_draw": fss_m["fss_draw_mean"],
            "fss_ens": fss_m["fss_ens_mean"],
        }

    # Tree / object count metrics (per-tile & per-block)
    gt_cc_t = np.asarray(tile_gt_cc, dtype=np.float64)
    fl_cc_t_ens = np.stack(tile_flow_cc_ens, axis=0)
    cc_tile_m = regression_metrics(fl_cc_t_ens.mean(axis=1), gt_cc_t)
    cc_tile_crps = fair_crps(fl_cc_t_ens, gt_cc_t)
    cc_tile_ssr = spread_skill_ratio(fl_cc_t_ens, gt_cc_t)

    gt_cc_b = np.asarray([blk_gt_cc[b] for b in bids], dtype=np.float64)
    fl_cc_b_ens = np.stack([blk_flow_cc[b] for b in bids], axis=0)
    cc_blk_m = regression_metrics(fl_cc_b_ens.mean(axis=1), gt_cc_b)
    cc_blk_crps = fair_crps(fl_cc_b_ens, gt_cc_b)
    cc_blk_ssr = spread_skill_ratio(fl_cc_b_ens, gt_cc_b)

    crown_3c_summary: dict[str, Any] | None = None
    if num_classes > 2 and tile_gt_3c_cnt:
        gt_3c_t = np.asarray(tile_gt_3c_cnt, dtype=np.float64)
        fl_3c_t_ens = np.stack(tile_flow_3c_cnt_ens, axis=0)
        crown_3c_summary = {
            "tile": {
                **regression_metrics(fl_3c_t_ens.mean(axis=1), gt_3c_t),
                "crps": fair_crps(fl_3c_t_ens, gt_3c_t),
                **spread_skill_ratio(fl_3c_t_ens, gt_3c_t),
                "gt_total": float(gt_3c_t.sum()),
                "pred_total": float(fl_3c_t_ens.mean(axis=1).sum()),
            },
        }

    chamfer_res = chamfer.compute()

    gt_areas_all = (
        np.concatenate(gt_crown_areas) if gt_crown_areas else np.empty((0,), dtype=np.float64)
    )
    pred_areas_all = (
        np.concatenate(pred_crown_areas) if pred_crown_areas else np.empty((0,), dtype=np.float64)
    )
    crown_size_res = crown_size_distribution_metrics(
        pred_areas_all, gt_areas_all, num_draws=num_draws
    )
    gt_px_tot = max(int(gt_cls_px.sum()), 1)
    pr_px_tot = max(int(pred_cls_px.sum()), 1)
    class_balance: dict[str, float] = {}
    for c in range(num_classes):
        class_balance[f"gt_cls{c}_pct"] = 100.0 * float(gt_cls_px[c]) / gt_px_tot
        class_balance[f"pred_cls{c}_pct"] = 100.0 * float(pred_cls_px[c]) / pr_px_tot
    if num_classes > 2:
        gt_out, gt_in = class_balance["gt_cls1_pct"], class_balance["gt_cls2_pct"]
        pr_out, pr_in = class_balance["pred_cls1_pct"], class_balance["pred_cls2_pct"]
        class_balance["gt_outer_to_inner"] = gt_out / gt_in if gt_in > 0 else float("nan")
        class_balance["pred_outer_to_inner"] = pr_out / pr_in if pr_in > 0 else float("nan")

    # MOSS-Lite oracle threshold F1
    lp_cat = np.concatenate(lite_probs_all)
    gt_cat = np.concatenate(gt_all)
    best_lite = (0.0, 0.5, 0.0, 0.0)
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        pred = lp_cat >= thr
        tp = int((pred & (gt_cat == 1)).sum())
        fp = int((pred & (gt_cat == 0)).sum())
        fn = int((~pred & (gt_cat == 1)).sum())
        tf1, tpr, tre = _binary_f1_stats(tp, fp, fn)
        if tf1 > best_lite[0]:
            best_lite = (tf1, thr, tpr, tre)

    # Print clean summary
    print(
        f"=== {ckpt_path} | classes={num_classes} | fold={fold} | "
        f"{sampler} steps={steps} str={corrector_strength} draws={num_draws} ==="
    )
    print(f"Pixel Tree F1 (Draw 1) : {f1_d0:.4f} (P={prec_d0:.4f}, R={rec_d0:.4f})")
    print(f"Pixel Tree F1 (Ens>=.5): {f1_ens:.4f} (P={prec_ens:.4f}, R={rec_ens:.4f})")
    if num_classes > 2:
        names = {1: "outer_tree", 2: "inner_tree"}
        for c, (ctp, cfp, cfn) in cls_stats.items():
            cf1, cpr, cre = _binary_f1_stats(ctp, cfp, cfn)
            print(f"  class {c} ({names.get(c, str(c)):10s}) : F1={cf1:.4f} (P={cpr:.4f}, R={cre:.4f})")
    print(
        f"MOSS-Lite best F1      : {best_lite[0]:.4f} @ thr={best_lite[1]:.2f} "
        f"(P={best_lite[2]:.4f}, R={best_lite[3]:.4f})"
    )
    print(
        f"Canopy % / tile  (n={len(gt_t):2d}) : MAE={fl_tile_m['mae']:.2f}% RMSE={fl_tile_m['rmse']:.2f}% "
        f"bias={fl_tile_m['bias']:+.2f}% R2={fl_tile_m['r2']:.3f} r={fl_tile_m['corr']:.3f} | "
        f"fCRPS={fl_tile_crps:.2f}% spread={fl_tile_ssr['spread']:.2f}% SSR={fl_tile_ssr['ssr']:.3f}"
    )
    print(
        f"Canopy % / block (n={len(blk_gt):2d}) : MAE={fl_blk_m['mae']:.2f}% RMSE={fl_blk_m['rmse']:.2f}% "
        f"bias={fl_blk_m['bias']:+.2f}% R2={fl_blk_m['r2']:.3f} r={fl_blk_m['corr']:.3f} | "
        f"fCRPS={fl_blk_crps:.2f}% spread={fl_blk_ssr['spread']:.2f}% SSR={fl_blk_ssr['ssr']:.3f}"
    )
    print(
        f"Canopy % Lite E[p]     : tile MAE={lt_tile_m['mae']:.2f}% R2={lt_tile_m['r2']:.3f} | "
        f"block MAE={lt_blk_m['mae']:.2f}% R2={lt_blk_m['r2']:.3f}"
    )
    print("Multi-scale canopy fraction (Fair CRPS, SSR, FSS):")
    for sc_lbl, sm in multiscale_res.items():
        print(
            f"  {sc_lbl:>4s} (M={sm['n_windows']:5d}) : "
            f"fCRPS={sm['crps_pct']:.2f}% RMSE={sm['rmse_pct']:.2f}% "
            f"spread={sm['spread_pct']:.2f}% SSR={sm['ssr']:.3f} | "
            f"FSS(draw)={sm['fss_draw']:.3f} FSS(ens)={sm['fss_ens']:.3f}"
        )
    print(
        f"Tree CC count / tile   : GT={gt_cc_t.sum():.0f} Pred={fl_cc_t_ens.mean(axis=1).sum():.0f} | "
        f"MAE={cc_tile_m['mae']:.1f} bias={cc_tile_m['bias']:+.1f} R2={cc_tile_m['r2']:.3f} r={cc_tile_m['corr']:.3f} | "
        f"fCRPS={cc_tile_crps:.1f} SSR={cc_tile_ssr['ssr']:.3f}"
    )
    print(
        f"Tree CC count / block  : MAE={cc_blk_m['mae']:.1f} bias={cc_blk_m['bias']:+.1f} "
        f"R2={cc_blk_m['r2']:.3f} r={cc_blk_m['corr']:.3f} | "
        f"fCRPS={cc_blk_crps:.1f} SSR={cc_blk_ssr['ssr']:.3f}"
    )
    if crown_3c_summary is not None:
        c3 = crown_3c_summary["tile"]
        print(
            f"3-class crowns / tile  : GT={c3['gt_total']:.0f} Pred={c3['pred_total']:.0f} | "
            f"MAE={c3['mae']:.1f} bias={c3['bias']:+.1f} R2={c3['r2']:.3f} r={c3['corr']:.3f} | "
            f"fCRPS={c3['crps']:.1f} SSR={c3['ssr']:.3f}"
        )
    print(
        f"Crown size dist (m²)   : med={crown_size_res['pred_median_m2']:.1f} vs GT {crown_size_res['gt_median_m2']:.1f} "
        f"(x{crown_size_res['median_ratio']:.2f}) | p90={crown_size_res['pred_p90_m2']:.1f} vs GT {crown_size_res['gt_p90_m2']:.1f} "
        f"(x{crown_size_res['p90_ratio']:.2f}) | count x{crown_size_res['count_ratio']:.2f} | "
        f"W1(log10)={crown_size_res['wasserstein_log10_area']:.3f}"
    )
    if num_classes > 2:
        print(
            f"3-class pixel share    : outer={class_balance['pred_cls1_pct']:.2f}% (GT {class_balance['gt_cls1_pct']:.2f}%) | "
            f"inner={class_balance['pred_cls2_pct']:.2f}% (GT {class_balance['gt_cls2_pct']:.2f}%) | "
            f"out/in={class_balance['pred_outer_to_inner']:.2f} (GT {class_balance['gt_outer_to_inner']:.2f})"
        )
    print(
        f"Boundary Chamfer-L1    : {chamfer_res['chamfer-L1']:.2f} m "
        f"(pred→GT={chamfer_res['chamfer-L1_pred_to_gt']:.2f} m, "
        f"GT→pred={chamfer_res['chamfer-L1_gt_to_pred']:.2f} m)"
    )

    results: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "num_classes": num_classes,
        "fold": fold,
        "sampler": sampler,
        "steps": steps,
        "corrector_strength": corrector_strength,
        "num_draws": num_draws,
        "pixel_f1_draw0": {"f1": f1_d0, "prec": prec_d0, "rec": rec_d0},
        "pixel_f1_ens": {"f1": f1_ens, "prec": prec_ens, "rec": rec_ens},
        "lite_best_f1": {
            "f1": best_lite[0],
            "thr": best_lite[1],
            "prec": best_lite[2],
            "rec": best_lite[3],
        },
        "canopy_tile": {**fl_tile_m, "crps": fl_tile_crps, **fl_tile_ssr},
        "canopy_block": {**fl_blk_m, "crps": fl_blk_crps, **fl_blk_ssr},
        "canopy_lite_tile": lt_tile_m,
        "canopy_lite_block": lt_blk_m,
        "multiscale": multiscale_res,
        "tree_count_tile": {
            **cc_tile_m,
            "crps": cc_tile_crps,
            **cc_tile_ssr,
            "gt_total": float(gt_cc_t.sum()),
            "pred_total": float(fl_cc_t_ens.mean(axis=1).sum()),
        },
        "tree_count_block": {**cc_blk_m, "crps": cc_blk_crps, **cc_blk_ssr},
        "crown_3class_count": crown_3c_summary,
        "crown_size_dist": crown_size_res,
        "class_balance": class_balance,
        "chamfer": chamfer_res,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--share-last-refine", action="store_true")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--data-dir", type=str, default="data/Morocco-S2-TS")
    parser.add_argument("--target-gsd", type=float, default=None)
    parser.add_argument("--patch-size-s2", type=int, default=None)
    parser.add_argument("--sampler", choices=("euler", "corrector"), default="euler")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--corrector-strength", type=float, default=10.0)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--num-draws", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    evaluate_checkpoint(
        args.ckpt,
        experiment=args.experiment,
        share_last_refine=args.share_last_refine,
        fold=args.fold,
        data_dir=args.data_dir,
        target_gsd=args.target_gsd,
        patch_size_s2=args.patch_size_s2,
        sampler=args.sampler,
        steps=args.steps,
        corrector_strength=args.corrector_strength,
        guidance_scale=args.guidance_scale,
        num_draws=args.num_draws,
        device_str=args.device,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
