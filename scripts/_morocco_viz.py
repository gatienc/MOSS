"""Inference, run-discovery, stitching, and plotting helpers for Morocco results visualization."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from hydra_zen import instantiate
from matplotlib.colors import Colormap, ListedColormap
from matplotlib.figure import Figure
from omegaconf import OmegaConf

from super_resolved_prediction.datamodules.morocco import (
    OPEN_CANOPY_S2_MEAN,
    OPEN_CANOPY_S2_STD,
    MoroccoDataModule,
)
from super_resolved_prediction.datasets.morocco import MOROCCO_IGNORE_INDEX, MoroccoDataset
from super_resolved_prediction.models.flow_matching.components.discrete_flow import (
    sample_uniform_state,
)
from super_resolved_prediction.models.flow_matching.segmentation_flow_matching import (
    MOSSFlowLitModule,
)
from super_resolved_prediction.models.moss.moss_lite import MOSSLiteLitModule

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "logs/train/runs"
DEFAULT_DATA_DIR = REPO_ROOT / "data/Morocco-S2-TS"
DEFAULT_RUN_ID = "qljx0cl2"

BINARY_MASK_CMAP = ListedColormap(("#111418", "#3ddc84")).with_extremes(bad="#333842")
THREE_CLASS_CMAP = ListedColormap(("#111418", "#facc15", "#22c55e")).with_extremes(bad="#333842")


def _mask_cmap_and_vmax(num_classes: int) -> tuple[Colormap, int]:
    if num_classes > 2:
        return THREE_CLASS_CMAP, num_classes - 1
    return BINARY_MASK_CMAP, 1


@dataclass(frozen=True)
class RunInfo:
    """Metadata describing one completed Morocco training run and its checkpoints."""

    run_id: str
    run_name: str
    run_dir: Path
    model_config_path: Path
    best_ckpt_path: Path
    all_ckpts: tuple[Path, ...]
    model_type: str
    is_flow: bool
    has_joint_lite: bool
    share_last_refine: bool
    num_classes: int
    fold: int
    target_gsd: float
    norm_stats: str
    best_val_loss: float | None
    best_epoch: int | None

    @property
    def label(self) -> str:
        tag = f"val={self.best_val_loss:.4f}" if self.best_val_loss is not None else "no-log"
        return f"{self.run_id} | {self.run_name} ({self.best_ckpt_path.name}, {tag})"


def discover_runs(runs_dir: Path = DEFAULT_RUNS_DIR) -> list[RunInfo]:
    """Discover all trained Morocco runs under ``runs_dir``, sorted best-first."""
    if not runs_dir.exists():
        return []
    found: list[RunInfo] = []
    for run_dir in sorted(runs_dir.iterdir()):
        ckpt_dir = run_dir / "checkpoints"
        mc_path = ckpt_dir / "model_config.yaml"
        if not mc_path.exists():
            continue
        epoch_ckpts = sorted(ckpt_dir.glob("epoch_*.ckpt"))
        all_ckpts = tuple(sorted(ckpt_dir.glob("*.ckpt")))
        if not all_ckpts:
            continue
        best_ckpt = epoch_ckpts[-1] if epoch_ckpts else all_ckpts[0]
        cfg = yaml.safe_load(mc_path.read_text())
        m_cfg = cfg.get("model", {})
        d_cfg = cfg.get("data", {})
        if "morocco" not in str(d_cfg.get("dataset_name", "")).lower():
            continue

        target_cls = str(m_cfg.get("_target_", "")).rsplit(".", 1)[-1]
        is_flow = "Flow" in target_cls
        has_joint_lite = bool(m_cfg.get("joint_lite") is not None)
        share_last_refine = bool(m_cfg.get("feature_head", {}).get("share_last_refine", False))

        run_name = run_dir.name
        best_val_loss: float | None = None
        best_epoch: int | None = None
        jsonl_path = run_dir / "run.jsonl"
        if jsonl_path.exists():
            lines = [json.loads(ln) for ln in jsonl_path.read_text().splitlines() if ln.strip()]
            if lines:
                run_name = str(lines[0].get("run_name", run_dir.name))
            metric_key = "val/flow_loss" if is_flow else "val/loss"
            vals = [
                r["m"] for r in lines if r.get("e") == "metrics" and metric_key in r.get("m", {})
            ]
            if vals:
                best_rec = min(vals, key=lambda rec: float(rec[metric_key]))
                best_val_loss = float(best_rec[metric_key])
                best_epoch = int(best_rec.get("epoch", -1))

        found.append(
            RunInfo(
                run_id=run_dir.name,
                run_name=run_name,
                run_dir=run_dir,
                model_config_path=mc_path,
                best_ckpt_path=best_ckpt,
                all_ckpts=all_ckpts,
                model_type=target_cls,
                is_flow=is_flow,
                has_joint_lite=has_joint_lite,
                share_last_refine=share_last_refine,
                num_classes=int(m_cfg.get("num_classes", d_cfg.get("num_classes", 2))),
                fold=int(d_cfg.get("fold", 1)),
                target_gsd=float(d_cfg.get("target_gsd", 1.5)),
                norm_stats=str(d_cfg.get("norm_stats", "open_canopy")),
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
            )
        )
    # Sort recommended default first, then flow models by lowest val loss, then lite models.
    found.sort(
        key=lambda r: (
            0 if r.run_id == DEFAULT_RUN_ID else 1,
            0 if r.is_flow else 1,
            r.best_val_loss if r.best_val_loss is not None else 999.0,
            r.run_id,
        )
    )
    return found


def load_training_curves(run: RunInfo) -> pd.DataFrame:
    """Load epoch-level validation metrics from a run's ``run.jsonl``."""
    jsonl_path = run.run_dir / "run.jsonl"
    if not jsonl_path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("e") != "metrics":
            continue
        m = rec.get("m", {})
        if "val/flow_loss" in m or "val/loss" in m:
            rows.append(
                {
                    "run_id": run.run_id,
                    "run_name": run.run_name,
                    "epoch": int(m.get("epoch", -1)),
                    "val_flow_loss": m.get("val/flow_loss"),
                    "val_lite_loss": m.get("val/lite/loss", m.get("val/loss")),
                    "val_refined_f1": m.get("val/refined_f1", m.get("val/f1")),
                    "val_refined_precision": m.get(
                        "val/refined_precision", m.get("val/precision")
                    ),
                    "val_refined_recall": m.get("val/refined_recall", m.get("val/recall")),
                }
            )
    return pd.DataFrame(rows)


S2_RGB_BLACK_DN = 150.0
S2_RGB_WHITE_DN = 3500.0
S2_FC_BLACK_DN = 150.0
S2_FC_WHITE_DN = 4500.0
S2_CLOUD_B02_MEDIAN_DN = 2200.0


def _scale_s2_reflectance(
    arr: np.ndarray,
    *,
    black_dn: float = S2_RGB_BLACK_DN,
    white_dn: float = S2_RGB_WHITE_DN,
) -> np.ndarray:
    """Fixed-reflectance Sentinel-2 L2A stretch shared across bands and dates.

    Preserves relative B04/B03/B02 (or B08/B04/B03) ratios for true color balance and eliminates
    frame-to-frame brightness flickering across a time series.
    """
    clean = np.nan_to_num(arr, nan=black_dn)
    return np.clip((clean - black_dn) / (white_dn - black_dn), 0.0, 1.0).astype(np.float32)


def denormalize_s2(
    s2_norm: np.ndarray,
    *,
    mean: tuple[float, ...] = OPEN_CANOPY_S2_MEAN,
    std: tuple[float, ...] = OPEN_CANOPY_S2_STD,
) -> np.ndarray:
    """Invert per-band z-score normalization back to Sentinel-2 L2A DN."""
    m = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, -1, 1, 1)
    return s2_norm * s + m


def s2_rgb_image(
    s2_dn: np.ndarray,
    frame_idx: int | None = None,
    *,
    white_dn: float = S2_RGB_WHITE_DN,
    black_dn: float = S2_RGB_BLACK_DN,
) -> np.ndarray:
    """Render physically calibrated Sentinel-2 True Color (B04, B03, B02) in ``[0, 1]``."""
    # Band order: B02(0)=Blue, B03(1)=Green, B04(2)=Red, ..., B08(6)=NIR
    if frame_idx is None:
        r = np.nanmedian(s2_dn[:, 2], axis=0)
        g = np.nanmedian(s2_dn[:, 1], axis=0)
        b = np.nanmedian(s2_dn[:, 0], axis=0)
    else:
        idx = max(0, min(int(frame_idx), s2_dn.shape[0] - 1))
        r, g, b = s2_dn[idx, 2], s2_dn[idx, 1], s2_dn[idx, 0]
    return _scale_s2_reflectance(np.stack([r, g, b], axis=-1), black_dn=black_dn, white_dn=white_dn)


def s2_rgb_stack_u8(
    s2_dn: np.ndarray,
    *,
    white_dn: float = S2_RGB_WHITE_DN,
    black_dn: float = S2_RGB_BLACK_DN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frames_u8, median_u8)`` True Color RGB stacks for fast client-side animation."""
    # (T, H, W, 3) with B04, B03, B02
    rgb_all = np.moveaxis(s2_dn[:, (2, 1, 0), :, :], 1, -1)
    frames_u8 = np.rint(
        _scale_s2_reflectance(rgb_all, black_dn=black_dn, white_dn=white_dn) * 255.0
    ).astype(np.uint8)
    med = np.nanmedian(rgb_all, axis=0)
    med_u8 = np.rint(
        _scale_s2_reflectance(med, black_dn=black_dn, white_dn=white_dn) * 255.0
    ).astype(np.uint8)
    return frames_u8, med_u8


def s2_false_color_stack_u8(
    s2_dn: np.ndarray,
    *,
    white_dn: float = S2_FC_WHITE_DN,
    black_dn: float = S2_FC_BLACK_DN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frames_u8, median_u8)`` False Color (NIR-R-G: B08, B04, B03) stacks."""
    fc_all = np.moveaxis(s2_dn[:, (6, 2, 1), :, :], 1, -1)
    frames_u8 = np.rint(
        _scale_s2_reflectance(fc_all, black_dn=black_dn, white_dn=white_dn) * 255.0
    ).astype(np.uint8)
    med = np.nanmedian(fc_all, axis=0)
    med_u8 = np.rint(
        _scale_s2_reflectance(med, black_dn=black_dn, white_dn=white_dn) * 255.0
    ).astype(np.uint8)
    return frames_u8, med_u8


def s2_median_ndvi(s2_dn: np.ndarray) -> np.ndarray:
    """Compute temporal-median NDVI ``(B08 - B04) / (B08 + B04)``."""
    b4 = np.nanmedian(s2_dn[:, 2], axis=0)
    b8 = np.nanmedian(s2_dn[:, 6], axis=0)
    return (b8 - b4) / (b8 + b4 + 1e-6)


def make_error_overlay(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Build an ``(H, W, 3)`` RGB error map: TP=green, FP=red, FN=cyan-blue, TN=dark, void=gray."""
    h, w = gt.shape
    rgb = np.full((h, w, 3), 0.08, dtype=np.float32)
    void = gt == MOROCCO_IGNORE_INDEX
    valid = ~void
    gt_pos = gt > 0
    pr_pos = pred > 0
    tp = valid & gt_pos & pr_pos
    fp = valid & (~gt_pos) & pr_pos
    fn = valid & gt_pos & (~pr_pos)
    rgb[void] = (0.24, 0.26, 0.30)
    rgb[tp] = (0.20, 0.88, 0.42)
    rgb[fp] = (0.95, 0.28, 0.25)
    rgb[fn] = (0.22, 0.62, 0.98)
    return rgb


@dataclass
class TileResult:
    """Cached inputs, ground truth, stochastic flow draws, and lite probabilities for one tile."""

    tile_idx: int
    bound_id: str
    block_idx: int
    num_classes: int
    win_r0: int
    win_c0: int
    own_r0: int
    own_c0: int
    own_r1: int
    own_c1: int
    dates: tuple[str, ...]
    s2_dn: np.ndarray  # (T, 10, 60, 60) float32 DN
    gt: np.ndarray  # (H, W) int8 {-100, 0, 1}
    flow_draws: np.ndarray  # (K, H, W) uint8 {0, 1}
    lite_prob: np.ndarray  # (H, W) float32 in [0, 1]
    valid_px: int
    gt_pos: int
    flow_pos_mean: float
    lite_pos_mean: float
    flow_draw0_f1: float
    flow_draw0_prec: float
    flow_draw0_rec: float


@dataclass
class EvalBundle:
    """Complete cached evaluation bundle across all tiles of one checkpoint + sampler setting."""

    ckpt_path: Path
    is_flow: bool
    has_joint_lite: bool
    fold: int
    target_gsd: float
    tiles: list[TileResult]
    tile_df: pd.DataFrame
    block_df: pd.DataFrame
    summary: dict[str, float]


def _f1_prec_rec(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return f1, prec, rec


def _canopy_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    err = pred - gt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(pred, gt)[0, 1]) if len(pred) > 1 and pred.std() > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "bias": bias, "r2": r2, "r": corr}


@lru_cache(maxsize=2)
def load_model_cached(
    model_config_path: str, ckpt_path: str
) -> tuple[torch.nn.Module, torch.device]:
    """Instantiate a saved Morocco MOSS model from ``model_config.yaml`` and load weights."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(model_config_path)
    cfg.model.compile = False
    model = instantiate(cfg.model)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model, device


def _is_flow_model(model: torch.nn.Module) -> bool:
    """Check MOSSFlowLitModule even after marimo reloads the model module."""
    return isinstance(model, MOSSFlowLitModule) or type(model).__name__ == "MOSSFlowLitModule"


@lru_cache(maxsize=8)
def evaluate_run_cached(
    model_config_path: str,
    ckpt_path: str,
    data_dir: str,
    fold: int,
    target_gsd: float,
    norm_stats: str,
    sampler: str,
    steps: int,
    corrector_strength: float,
    num_draws: int,
    max_tiles: int = 0,
) -> EvalBundle:
    """Run cached GPU/CPU inference on the held-out fold tiles and build metrics tables."""
    model, device = load_model_cached(model_config_path, ckpt_path)
    is_flow = _is_flow_model(model)
    has_joint_lite = bool(getattr(model, "joint_lite", None) is not None)
    num_classes = int(getattr(model, "num_classes", 2))
    cfg_meta = OmegaConf.load(model_config_path)
    patch_size_s2 = int(cfg_meta.data.get("patch_size_s2", 60))
    if is_flow:
        flow_model = cast(MOSSFlowLitModule, model)
        flow_model.sampler = cast(Literal["euler", "corrector"], sampler)
        flow_model.sampling_steps = steps
        flow_model.corrector_strength = corrector_strength
        flow_model.argmax_last = True

    dm = MoroccoDataModule(
        data_dir=data_dir,
        fold=fold,
        num_classes=num_classes,
        patch_size_s2=patch_size_s2,
        target_gsd=target_gsd,
        norm_stats=cast(Literal["open_canopy", "morocco"], norm_stats),
        eval_batch_size=1,
        test_batch_size=1,
        num_workers=0,
        pin_memory=False,
    )
    dm.setup("test")
    assert dm.data_test is not None
    ds: MoroccoDataset = dm.data_test
    s2_mean = ds.s2_mean if norm_stats == "morocco" else OPEN_CANOPY_S2_MEAN
    s2_std = ds.s2_std if norm_stats == "morocco" else OPEN_CANOPY_S2_STD

    tiles: list[TileResult] = []
    tot_tp = tot_fp = tot_fn = 0
    tot_avg_tp = tot_avg_fp = tot_avg_fn = 0
    n_limit = len(ds) if max_tiles <= 0 else min(len(ds), max_tiles)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )
    with torch.no_grad(), amp_ctx:
        for idx in range(n_limit):
            raw_sample = ds[idx]
            tile = ds._eval_tiles[idx]
            block = ds.blocks[tile.block_idx]
            bid = str(block["bound_id"])
            dates = tuple(str(d) for d in block["dates"])

            s2_t = raw_sample["s2"].unsqueeze(0).to(device)
            te_t = raw_sample["temporal_enc_s2"].unsqueeze(0).to(device)
            target_t = raw_sample["target"].unsqueeze(0).to(device)
            b_gpu = {"s2": s2_t, "temporal_enc_s2": te_t, "target": target_t}
            if "target_doy" in raw_sample:
                b_gpu["target_doy"] = raw_sample["target_doy"].unsqueeze(0).to(device)

            if is_flow:
                flow_model = cast(MOSSFlowLitModule, model)
                cond = flow_model._condition_features(b_gpu)
                lite_logits = flow_model.feature_head.classify(cond)
                if lite_logits.shape[1] > 1:
                    lite_prob_t = (1.0 - lite_logits.softmax(dim=1)[:, 0]).float()
                else:
                    lite_prob_t = lite_logits[:, 0].sigmoid().float()
                draws_list: list[np.ndarray] = []
                for draw in range(num_draws):
                    gen = torch.Generator(device=device).manual_seed(idx * 1000 + draw)
                    initial = sample_uniform_state(flow_model.flow_head, cond, generator=gen)
                    endpoint = flow_model._sample_flow(cond, initial, generator=gen)
                    draws_list.append(flow_model.decode(endpoint)[0].cpu().numpy().astype(np.uint8))
                flow_draws = np.stack(draws_list, axis=0)
            else:
                lite_model = cast(MOSSLiteLitModule, model)
                logits = lite_model(s2_t, target_t.shape[-2:], te_t)
                if num_classes > 2:
                    lite_prob_t = (1.0 - logits.softmax(dim=1)[:, 0]).float()
                    flow_draws = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
                else:
                    lite_prob_t = logits[:, 0].sigmoid().float()
                    flow_draws = (lite_prob_t >= 0.5).cpu().numpy().astype(np.uint8)

            gt_np = raw_sample["target"].cpu().numpy().astype(np.int8)
            lite_np = lite_prob_t[0].cpu().numpy().astype(np.float32)
            s2_dn = denormalize_s2(raw_sample["s2"].cpu().numpy(), mean=s2_mean, std=s2_std)

            valid = gt_np != MOROCCO_IGNORE_INDEX
            valid_px = int(valid.sum())
            gt_tree = gt_np[valid] > 0
            gt_pos = int(gt_tree.sum())
            draw0_tree = flow_draws[0][valid] > 0
            tp0 = int((draw0_tree & gt_tree).sum())
            fp0 = int((draw0_tree & (~gt_tree)).sum())
            fn0 = int(((~draw0_tree) & gt_tree).sum())
            f1_0, p_0, r_0 = _f1_prec_rec(tp0, fp0, fn0)
            tot_tp += tp0
            tot_fp += fp0
            tot_fn += fn0

            flow_mean = (flow_draws > 0).mean(axis=0)
            avg_pred = flow_mean >= 0.5
            tot_avg_tp += int((avg_pred[valid] & gt_tree).sum())
            tot_avg_fp += int((avg_pred[valid] & (~gt_tree)).sum())
            tot_avg_fn += int(((~avg_pred[valid]) & gt_tree).sum())

            tiles.append(
                TileResult(
                    tile_idx=idx,
                    bound_id=bid,
                    block_idx=tile.block_idx,
                    num_classes=num_classes,
                    win_r0=tile.win_r0,
                    win_c0=tile.win_c0,
                    own_r0=tile.own_r0,
                    own_c0=tile.own_c0,
                    own_r1=tile.own_r1,
                    own_c1=tile.own_c1,
                    dates=dates,
                    s2_dn=s2_dn,
                    gt=gt_np,
                    flow_draws=flow_draws,
                    lite_prob=lite_np,
                    valid_px=valid_px,
                    gt_pos=gt_pos,
                    flow_pos_mean=float(flow_mean[valid].sum()),
                    lite_pos_mean=float(lite_np[valid].sum()),
                    flow_draw0_f1=f1_0,
                    flow_draw0_prec=p_0,
                    flow_draw0_rec=r_0,
                )
            )

    px_area_ha = (target_gsd**2) / 1e4
    tile_rows = [
        {
            "tile_idx": t.tile_idx,
            "bound_id": t.bound_id,
            "valid_ha": round(t.valid_px * px_area_ha, 2),
            "gt_canopy_pct": round(100.0 * t.gt_pos / max(t.valid_px, 1), 2),
            "flow_canopy_pct": round(100.0 * t.flow_pos_mean / max(t.valid_px, 1), 2),
            "canopy_err_pct": round(100.0 * (t.flow_pos_mean - t.gt_pos) / max(t.valid_px, 1), 2),
            "lite_canopy_pct": round(100.0 * t.lite_pos_mean / max(t.valid_px, 1), 2),
            "flow_f1": round(t.flow_draw0_f1, 4),
            "flow_prec": round(t.flow_draw0_prec, 4),
            "flow_rec": round(t.flow_draw0_rec, 4),
            "valid_px": t.valid_px,
            "gt_pos": t.gt_pos,
            "flow_pos_mean": t.flow_pos_mean,
            "lite_pos_mean": t.lite_pos_mean,
        }
        for t in tiles
    ]
    tile_df = pd.DataFrame(tile_rows)

    blk = (
        tile_df.groupby("bound_id", as_index=False)
        .agg(
            n_tiles=("tile_idx", "count"),
            valid_px=("valid_px", "sum"),
            gt_pos=("gt_pos", "sum"),
            flow_pos_mean=("flow_pos_mean", "sum"),
            lite_pos_mean=("lite_pos_mean", "sum"),
        )
        .sort_values("valid_px", ascending=False)
    )
    blk["valid_ha"] = (blk["valid_px"] * px_area_ha).round(2)
    blk["gt_canopy_pct"] = (100.0 * blk["gt_pos"] / blk["valid_px"].clip(lower=1)).round(2)
    blk["flow_canopy_pct"] = (100.0 * blk["flow_pos_mean"] / blk["valid_px"].clip(lower=1)).round(
        2
    )
    blk["canopy_err_pct"] = (blk["flow_canopy_pct"] - blk["gt_canopy_pct"]).round(2)
    blk["lite_canopy_pct"] = (100.0 * blk["lite_pos_mean"] / blk["valid_px"].clip(lower=1)).round(
        2
    )

    f1_d0, p_d0, r_d0 = _f1_prec_rec(tot_tp, tot_fp, tot_fn)
    f1_avg, p_avg, r_avg = _f1_prec_rec(tot_avg_tp, tot_avg_fp, tot_avg_fn)
    tile_m = _canopy_metrics(
        tile_df["flow_canopy_pct"].to_numpy(), tile_df["gt_canopy_pct"].to_numpy()
    )
    blk_m = _canopy_metrics(blk["flow_canopy_pct"].to_numpy(), blk["gt_canopy_pct"].to_numpy())
    summary = {
        "flow_f1": f1_d0,
        "flow_prec": p_d0,
        "flow_rec": r_d0,
        "flow_avg_f1": f1_avg,
        "flow_avg_prec": p_avg,
        "flow_avg_rec": r_avg,
        "gt_global_pct": 100.0 * tile_df["gt_pos"].sum() / max(tile_df["valid_px"].sum(), 1),
        "flow_global_pct": 100.0
        * tile_df["flow_pos_mean"].sum()
        / max(tile_df["valid_px"].sum(), 1),
        "tile_mae": tile_m["mae"],
        "tile_rmse": tile_m["rmse"],
        "tile_bias": tile_m["bias"],
        "tile_r2": tile_m["r2"],
        "tile_r": tile_m["r"],
        "block_mae": blk_m["mae"],
        "block_r2": blk_m["r2"],
        "block_r": blk_m["r"],
    }
    return EvalBundle(
        ckpt_path=Path(ckpt_path),
        is_flow=is_flow,
        has_joint_lite=has_joint_lite,
        fold=fold,
        target_gsd=target_gsd,
        tiles=tiles,
        tile_df=tile_df,
        block_df=blk,
        summary=summary,
    )


def _crop_slices(
    s2_shape: tuple[int, int],
    hr_shape: tuple[int, int],
    *,
    cx_frac: float,
    cy_frac: float,
    zoom_m: float,
    tile_m: float = 600.0,
) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    """Compute aligned S2 and HR slices for a centered ``zoom_m x zoom_m`` window."""
    frac = min(max(zoom_m / tile_m, 0.1), 1.0)
    sh, sw = s2_shape
    hh, hw = hr_shape

    s2_h = max(4, round(sh * frac))
    s2_w = max(4, round(sw * frac))
    s2_r0 = min(max(round(cy_frac * sh - s2_h / 2), 0), sh - s2_h)
    s2_c0 = min(max(round(cx_frac * sw - s2_w / 2), 0), sw - s2_w)

    hr_r0 = round(s2_r0 * hh / sh)
    hr_r1 = round((s2_r0 + s2_h) * hh / sh)
    hr_c0 = round(s2_c0 * hw / sw)
    hr_c1 = round((s2_c0 + s2_w) * hw / sw)
    return (slice(s2_r0, s2_r0 + s2_h), slice(s2_c0, s2_c0 + s2_w)), (
        slice(hr_r0, hr_r1),
        slice(hr_c0, hr_c1),
    )


def plot_tile_qualitative(
    tile: TileResult,
    *,
    frame_idx: int | None = None,
    draw_idx: int = 0,
    pred_override: np.ndarray | None = None,
    pred_label: str | None = None,
    prob_mode: str = "flow_mean",
    lite_threshold: float = 0.15,
    zoom_m: float = 600.0,
    cx_frac: float = 0.5,
    cy_frac: float = 0.5,
) -> Figure:
    """Render a 2x3 qualitative panel for one tile at any zoom window."""
    s2_sl, hr_sl = _crop_slices(
        (tile.s2_dn.shape[2], tile.s2_dn.shape[3]),
        (tile.gt.shape[0], tile.gt.shape[1]),
        cx_frac=cx_frac,
        cy_frac=cy_frac,
        zoom_m=zoom_m,
    )
    rgb = s2_rgb_image(tile.s2_dn, frame_idx=frame_idx)[s2_sl]
    ndvi = s2_median_ndvi(tile.s2_dn)[s2_sl]
    gt = tile.gt[hr_sl]
    d_idx = max(0, min(draw_idx, tile.flow_draws.shape[0] - 1))
    pred = pred_override[hr_sl] if pred_override is not None else tile.flow_draws[d_idx][hr_sl]
    flow_mean = (tile.flow_draws > 0).mean(axis=0)[hr_sl]
    lite_prob = tile.lite_prob[hr_sl]
    mask_cmap, mask_vmax = _mask_cmap_and_vmax(tile.num_classes)

    valid = gt != MOROCCO_IGNORE_INDEX
    n_val = int(valid.sum())
    gt_tree = gt[valid] > 0
    pr_tree = pred[valid] > 0
    gt_pct = 100.0 * float(gt_tree.sum()) / max(n_val, 1)
    pr_pct = 100.0 * float(pr_tree.sum()) / max(n_val, 1)
    tp = int((pr_tree & gt_tree).sum())
    fp = int((pr_tree & (~gt_tree)).sum())
    fn = int(((~pr_tree) & gt_tree).sum())
    f1, prec, rec = _f1_prec_rec(tp, fp, fn)

    fig, axs = plt.subplots(2, 3, figsize=(13.5, 9.0), dpi=130)
    date_label = "Median RGB" if frame_idx is None else f"RGB ({tile.dates[frame_idx]})"
    axs[0, 0].imshow(rgb, interpolation="nearest")
    axs[0, 0].set_title(f"S2 {date_label} ({int(zoom_m)}m)")

    im_ndvi = axs[0, 1].imshow(ndvi, cmap="RdYlGn", vmin=-0.1, vmax=0.5, interpolation="nearest")
    axs[0, 1].set_title("S2 Median NDVI (-0.1..0.5)")
    fig.colorbar(im_ndvi, ax=axs[0, 1], fraction=0.046, pad=0.03)

    gt_masked = np.ma.masked_where(~valid, gt)
    axs[0, 2].imshow(gt_masked, vmin=0, vmax=mask_vmax, cmap=mask_cmap, interpolation="nearest")
    axs[0, 2].set_title(f"GT Crowns ({tile.bound_id} | {gt_pct:.1f}% canopy)")

    pred_masked = np.ma.masked_where(~valid, pred)
    axs[1, 0].imshow(pred_masked, vmin=0, vmax=mask_vmax, cmap=mask_cmap, interpolation="nearest")
    p_title = pred_label or f"MOSS-Flow Draw #{d_idx + 1}"
    axs[1, 0].set_title(f"{p_title} ({pr_pct:.1f}% canopy)")

    err_rgb = make_error_overlay(gt, pred)
    axs[1, 1].imshow(err_rgb, interpolation="nearest")
    axs[1, 1].set_title(f"Error (TP=grn FP=red FN=blu) | F1={f1:.3f} P={prec:.2f} R={rec:.2f}")

    if prob_mode == "lite_mask":
        lite_bin = (lite_prob >= lite_threshold).astype(np.uint8)
        lt_pct = 100.0 * float((lite_bin[valid] == 1).sum()) / max(n_val, 1)
        lt_tp = int(((lite_bin[valid] == 1) & gt_tree).sum())
        lt_fp = int(((lite_bin[valid] == 1) & (~gt_tree)).sum())
        lt_fn = int(((lite_bin[valid] == 0) & gt_tree).sum())
        lt_f1, _, _ = _f1_prec_rec(lt_tp, lt_fp, lt_fn)
        axs[1, 2].imshow(
            np.ma.masked_where(~valid, lite_bin),
            vmin=0,
            vmax=1,
            cmap=BINARY_MASK_CMAP,
            interpolation="nearest",
        )
        axs[1, 2].set_title(f"MOSS-Lite >= {lite_threshold:.2f} ({lt_pct:.1f}% | F1={lt_f1:.3f})")
    else:
        prob_arr = lite_prob if prob_mode == "lite_prob" else flow_mean
        prob_label = (
            "MOSS-Lite Soft Prob E[p]"
            if prob_mode == "lite_prob"
            else f"MOSS-Flow {tile.flow_draws.shape[0]}-Draw Mean Prob"
        )
        prob_masked = np.ma.masked_where(~valid, prob_arr)
        prob_cmap = plt.get_cmap("magma").with_extremes(bad="#333842")
        im_p = axs[1, 2].imshow(
            prob_masked, cmap=prob_cmap, vmin=0.0, vmax=0.6, interpolation="nearest"
        )
        axs[1, 2].set_title(
            f"{prob_label} (mean={100 * float(prob_arr[valid].mean()) if n_val else 0:.1f}%)"
        )
        fig.colorbar(im_p, ax=axs[1, 2], fraction=0.046, pad=0.03)

    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def plot_multi_draw_diversity(
    tile: TileResult,
    *,
    zoom_m: float = 300.0,
    cx_frac: float = 0.5,
    cy_frac: float = 0.5,
) -> Figure:
    """Show GT, up to 4 independent MOSS-Flow draws, and their pixelwise std (uncertainty)."""
    _, hr_sl = _crop_slices(
        (tile.s2_dn.shape[2], tile.s2_dn.shape[3]),
        (tile.gt.shape[0], tile.gt.shape[1]),
        cx_frac=cx_frac,
        cy_frac=cy_frac,
        zoom_m=zoom_m,
    )
    gt = tile.gt[hr_sl]
    valid = gt != MOROCCO_IGNORE_INDEX
    n_draws = min(tile.flow_draws.shape[0], 4)
    mask_cmap, mask_vmax = _mask_cmap_and_vmax(tile.num_classes)
    fig, axs = plt.subplots(1, n_draws + 2, figsize=(3.2 * (n_draws + 2), 3.6), dpi=130)

    axs[0].imshow(
        np.ma.masked_where(~valid, gt),
        vmin=0,
        vmax=mask_vmax,
        cmap=mask_cmap,
        interpolation="nearest",
    )
    axs[0].set_title(f"GT ({int(zoom_m)}m)")
    for d in range(n_draws):
        pr = tile.flow_draws[d][hr_sl]
        pct = 100.0 * float((pr[valid] > 0).sum()) / max(int(valid.sum()), 1)
        axs[d + 1].imshow(
            np.ma.masked_where(~valid, pr),
            vmin=0,
            vmax=mask_vmax,
            cmap=mask_cmap,
            interpolation="nearest",
        )
        axs[d + 1].set_title(f"Draw #{d + 1} ({pct:.1f}%)")

    std_map = (tile.flow_draws[:, hr_sl[0], hr_sl[1]] > 0).astype(np.float32).std(axis=0)
    std_cmap = plt.get_cmap("inferno").with_extremes(bad="#333842")
    im = axs[-1].imshow(
        np.ma.masked_where(~valid, std_map),
        cmap=std_cmap,
        vmin=0.0,
        vmax=0.5,
        interpolation="nearest",
    )
    axs[-1].set_title(f"Draw Std (K={tile.flow_draws.shape[0]})")
    fig.colorbar(im, ax=axs[-1], fraction=0.046, pad=0.03)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def plot_canopy_scatter(bundle: EvalBundle) -> Figure:
    """Plot predicted vs. ground-truth canopy cover % per tile and per block."""
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=130)
    s = bundle.summary

    for ax, df, title, subtitle in (
        (
            axs[0],
            bundle.tile_df,
            f"Per-Tile Canopy Cover (n={len(bundle.tile_df)})",
            f"MAE={s['tile_mae']:.2f}% | Bias={s['tile_bias']:+.2f}% | R²={s['tile_r2']:.3f} | r={s['tile_r']:.3f}",
        ),
        (
            axs[1],
            bundle.block_df,
            f"Per-Block Canopy Cover (n={len(bundle.block_df)})",
            f"MAE={s['block_mae']:.2f}% | R²={s['block_r2']:.3f} | r={s['block_r']:.3f}",
        ),
    ):
        gt = df["gt_canopy_pct"].to_numpy()
        fl = df["flow_canopy_pct"].to_numpy()
        lt = df["lite_canopy_pct"].to_numpy()
        lim = max(float(max(gt.max(), fl.max(), 10.0)) * 1.12, 15.0)
        ax.plot([0, lim], [0, lim], "--", color="#888888", lw=1.2, label="1:1 ideal")
        if bundle.has_joint_lite or not bundle.is_flow:
            ax.scatter(gt, lt, s=28, alpha=0.45, color="#f59e0b", label="MOSS-Lite E[p]")
        sizes = np.clip(df["valid_ha"].to_numpy() * 3.5 + 24.0, 24.0, 220.0)
        ax.scatter(
            gt,
            fl,
            s=sizes,
            alpha=0.82,
            color="#22c55e",
            edgecolors="#0f172a",
            linewidths=0.6,
            label="MOSS-Flow",
        )
        # Annotate top-6 largest or largest-error points
        err_order = np.argsort(-np.abs(fl - gt))[:6]
        for idx in err_order:
            ax.annotate(
                str(df.iloc[idx]["bound_id"]),
                (gt[idx], fl[idx]),
                fontsize=7.5,
                xytext=(4, 3),
                textcoords="offset points",
                alpha=0.85,
            )
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Ground-Truth Canopy Cover (%)")
        ax.set_ylabel("Predicted Canopy Cover (%)")
        ax.set_title(f"{title}\n{subtitle}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    return fig


def stitch_and_plot_block(
    bundle: EvalBundle,
    bound_id: str,
    *,
    draw_idx: int = 0,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Figure:
    """Stitch all non-overlapping eval tiles of ``bound_id`` into a seamless full-block view."""
    block_tiles = [t for t in bundle.tiles if t.bound_id == bound_id]
    if not block_tiles:
        raise ValueError(f"No tiles found for bound_id={bound_id!r}")

    min_r = min(t.own_r0 for t in block_tiles)
    min_c = min(t.own_c0 for t in block_tiles)
    max_r = max(t.own_r1 for t in block_tiles)
    max_c = max(t.own_c1 for t in block_tiles)
    s2_h, s2_w = max_r - min_r, max_c - min_c
    ratio = block_tiles[0].gt.shape[0] / block_tiles[0].s2_dn.shape[2]  # e.g. 400 / 60
    hr_h = round(s2_h * ratio)
    hr_w = round(s2_w * ratio)

    # Load full block S2 median RGB over [min_r:max_r, min_c:max_c]
    s2_full = np.load(data_dir / bound_id / "s2.npy", mmap_mode="r")
    s2_crop = np.asarray(s2_full[:, :, min_r:max_r, min_c:max_c], dtype=np.float32)
    rgb = s2_rgb_image(s2_crop, frame_idx=None)

    gt_full = np.full((hr_h, hr_w), MOROCCO_IGNORE_INDEX, dtype=np.int8)
    pred_full = np.zeros((hr_h, hr_w), dtype=np.uint8)
    d_idx = max(0, min(draw_idx, block_tiles[0].flow_draws.shape[0] - 1))

    for t in block_tiles:
        src_r0 = round((t.own_r0 - t.win_r0) * ratio)
        src_r1 = round((t.own_r1 - t.win_r0) * ratio)
        src_c0 = round((t.own_c0 - t.win_c0) * ratio)
        src_c1 = round((t.own_c1 - t.win_c0) * ratio)

        dst_r0 = round((t.own_r0 - min_r) * ratio)
        dst_c0 = round((t.own_c0 - min_c) * ratio)
        sub_gt = t.gt[src_r0:src_r1, src_c0:src_c1]
        sub_pr = t.flow_draws[d_idx][src_r0:src_r1, src_c0:src_c1]
        h_s = min(sub_gt.shape[0], hr_h - dst_r0)
        w_s = min(sub_gt.shape[1], hr_w - dst_c0)
        gt_full[dst_r0 : dst_r0 + h_s, dst_c0 : dst_c0 + w_s] = sub_gt[:h_s, :w_s]
        pred_full[dst_r0 : dst_r0 + h_s, dst_c0 : dst_c0 + w_s] = sub_pr[:h_s, :w_s]

    valid = gt_full != MOROCCO_IGNORE_INDEX
    n_val = int(valid.sum())
    gt_tree = gt_full[valid] > 0
    pr_tree = pred_full[valid] > 0
    gt_pct = 100.0 * float(gt_tree.sum()) / max(n_val, 1)
    pr_pct = 100.0 * float(pr_tree.sum()) / max(n_val, 1)
    tp = int((pr_tree & gt_tree).sum())
    fp = int((pr_tree & (~gt_tree)).sum())
    fn = int(((~pr_tree) & gt_tree).sum())
    f1, prec, rec = _f1_prec_rec(tp, fp, fn)
    mask_cmap, mask_vmax = _mask_cmap_and_vmax(block_tiles[0].num_classes)

    aspect = s2_w / max(s2_h, 1)
    fig_h = max(3.6, min(5.4, 4.4 / math.sqrt(max(aspect, 0.4))))
    fig, axs = plt.subplots(1, 4, figsize=(15.5, fig_h), dpi=130)
    axs[0].imshow(rgb, interpolation="nearest")
    axs[0].set_title(f"{bound_id} S2 Median RGB ({s2_w * 10}×{s2_h * 10} m)")

    axs[1].imshow(
        np.ma.masked_where(~valid, gt_full),
        vmin=0,
        vmax=mask_vmax,
        cmap=mask_cmap,
        interpolation="nearest",
    )
    axs[1].set_title(f"GT Crowns ({gt_pct:.1f}% canopy)")

    axs[2].imshow(
        np.ma.masked_where(~valid, pred_full),
        vmin=0,
        vmax=mask_vmax,
        cmap=mask_cmap,
        interpolation="nearest",
    )
    axs[2].set_title(f"MOSS-Flow Draw #{d_idx + 1} ({pr_pct:.1f}% canopy)")

    axs[3].imshow(make_error_overlay(gt_full, pred_full), interpolation="nearest")
    axs[3].set_title(f"Error | F1={f1:.3f} P={prec:.2f} R={rec:.2f}")
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def plot_training_curves(runs: list[RunInfo]) -> Figure:
    """Overlay validation flow loss and 3-step refined F1 across all discovered runs."""
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=130)
    for run in runs:
        df = load_training_curves(run)
        if df.empty:
            continue
        label = f"{run.run_id} ({run.run_name.removeprefix('morocco-moss-')})"
        if df["val_flow_loss"].notna().any():
            sub = df.dropna(subset=["val_flow_loss"])
            axs[0].plot(sub["epoch"], sub["val_flow_loss"], lw=1.6, label=label)
        if df["val_refined_f1"].notna().any():
            sub = df.dropna(subset=["val_refined_f1"])
            axs[1].plot(sub["epoch"], sub["val_refined_f1"], lw=1.6, label=label)

    axs[0].set_title("Validation Flow Loss ↓")
    axs[0].set_xlabel("Epoch")
    axs[0].set_ylabel("val/flow_loss")
    axs[0].grid(alpha=0.25)
    axs[0].legend(fontsize=8)

    axs[1].set_title("Validation Sampled Tree F1 ↑ (3-step Euler)")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("val/refined_f1")
    axs[1].grid(alpha=0.25)
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def s2_false_color_image(
    s2_dn: np.ndarray,
    frame_idx: int | None = None,
    *,
    white_dn: float = S2_FC_WHITE_DN,
    black_dn: float = S2_FC_BLACK_DN,
) -> np.ndarray:
    """Render physically calibrated false-color NIR-Red-Green (B08, B04, B03) in ``[0, 1]``."""
    if frame_idx is None:
        nir = np.nanmedian(s2_dn[:, 6], axis=0)
        red = np.nanmedian(s2_dn[:, 2], axis=0)
        grn = np.nanmedian(s2_dn[:, 1], axis=0)
    else:
        idx = max(0, min(int(frame_idx), s2_dn.shape[0] - 1))
        nir, red, grn = s2_dn[idx, 6], s2_dn[idx, 2], s2_dn[idx, 1]
    return _scale_s2_reflectance(
        np.stack([nir, red, grn], axis=-1), black_dn=black_dn, white_dn=white_dn
    )


def render_binary_mask_rgb_u8(
    mask: np.ndarray, valid: np.ndarray, *, num_classes: int = 2
) -> np.ndarray:
    """Render a 2-class or 3-class tree mask into an ``(H, W, 3)`` uint8 RGB image."""
    h, w = mask.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:] = (17, 20, 24)  # #111418 background
    out[~valid] = (51, 56, 66)  # #333842 ignore/void
    if num_classes > 2:
        out[valid & (mask == 1)] = (250, 204, 21)  # #facc15 outer tree ring
        out[valid & (mask == 2)] = (34, 197, 94)  # #22c55e inner tree core
    else:
        out[valid & (mask == 1)] = (61, 220, 132)  # #3ddc84 tree canopy
    return out


def build_live_viewer_payload(
    tile: TileResult,
    live_pred: np.ndarray,
    *,
    draw_num: int = 1,
    seed: int = 0,
    zoom_m: float = 600.0,
    cx_frac: float = 0.5,
    cy_frac: float = 0.5,
) -> dict[str, Any]:
    """Pack calibrated S2 animation frames + GT/Pred/Error RGB buffers for S2LiveViewerWidget."""
    s2_sl, hr_sl = _crop_slices(
        (tile.s2_dn.shape[2], tile.s2_dn.shape[3]),
        (tile.gt.shape[0], tile.gt.shape[1]),
        cx_frac=cx_frac,
        cy_frac=cy_frac,
        zoom_m=zoom_m,
    )
    s2_crop = tile.s2_dn[:, :, s2_sl[0], s2_sl[1]]
    rgb_frames, rgb_med = s2_rgb_stack_u8(s2_crop)
    fc_frames, fc_med = s2_false_color_stack_u8(s2_crop)

    # Flag bright cloudy frames using median Blue (B02) reflectance
    b02_meds = np.nanmedian(s2_crop[:, 0], axis=(1, 2))
    cloudy_flags = [bool(v > S2_CLOUD_B02_MEDIAN_DN) for v in b02_meds]
    dates_fmt = [f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else str(d) for d in tile.dates]

    gt = tile.gt[hr_sl]
    pred = live_pred[hr_sl]
    valid = gt != MOROCCO_IGNORE_INDEX
    n_val = int(valid.sum())
    gt_tree = gt[valid] > 0
    pr_tree = pred[valid] > 0
    gt_pct = 100.0 * float(gt_tree.sum()) / max(n_val, 1)
    pr_pct = 100.0 * float(pr_tree.sum()) / max(n_val, 1)
    tp = int((pr_tree & gt_tree).sum())
    fp = int((pr_tree & (~gt_tree)).sum())
    fn = int(((~pr_tree) & gt_tree).sum())
    f1, prec, rec = _f1_prec_rec(tp, fp, fn)

    gt_u8 = render_binary_mask_rgb_u8(gt, valid, num_classes=tile.num_classes)
    pred_u8 = render_binary_mask_rgb_u8(pred, valid, num_classes=tile.num_classes)
    err_u8 = np.rint(make_error_overlay(gt, pred) * 255.0).astype(np.uint8)

    return {
        "n_frames": int(rgb_frames.shape[0]),
        "s2_h": int(rgb_frames.shape[1]),
        "s2_w": int(rgb_frames.shape[2]),
        "hr_h": int(gt_u8.shape[0]),
        "hr_w": int(gt_u8.shape[1]),
        "dates": dates_fmt,
        "cloudy_flags": cloudy_flags,
        "s2_rgb_frames": np.ascontiguousarray(rgb_frames).tobytes(),
        "s2_rgb_median": np.ascontiguousarray(rgb_med).tobytes(),
        "s2_fc_frames": np.ascontiguousarray(fc_frames).tobytes(),
        "s2_fc_median": np.ascontiguousarray(fc_med).tobytes(),
        "gt_rgb": np.ascontiguousarray(gt_u8).tobytes(),
        "pred_rgb": np.ascontiguousarray(pred_u8).tobytes(),
        "err_rgb": np.ascontiguousarray(err_u8).tobytes(),
        "meta": {
            "tile_idx": int(tile.tile_idx),
            "bound_id": str(tile.bound_id),
            "num_classes": int(tile.num_classes),
            "zoom_m": int(round(zoom_m)),
            "draw_num": int(draw_num),
            "seed": int(seed),
            "gt_pct": round(gt_pct, 1),
            "pred_pct": round(pr_pct, 1),
            "f1": round(f1, 3),
            "prec": round(prec, 2),
            "rec": round(rec, 2),
            "n_cloudy": int(sum(cloudy_flags)),
        },
    }


@lru_cache(maxsize=64)
def get_tile_condition_cached(
    model_config_path: str,
    ckpt_path: str,
    data_dir: str,
    fold: int,
    target_gsd: float,
    norm_stats: str,
    tile_idx: int,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Compute and cache the MOSS encoder conditioning tensor for a single held-out tile."""
    model, device = load_model_cached(model_config_path, ckpt_path)
    num_classes = int(getattr(model, "num_classes", 2))
    patch_size_s2 = int(OmegaConf.load(model_config_path).data.get("patch_size_s2", 60))
    dm = MoroccoDataModule(
        data_dir=data_dir,
        fold=fold,
        num_classes=num_classes,
        patch_size_s2=patch_size_s2,
        target_gsd=target_gsd,
        norm_stats=cast(Literal["open_canopy", "morocco"], norm_stats),
        eval_batch_size=1,
        test_batch_size=1,
        num_workers=0,
        pin_memory=False,
    )
    dm.setup("test")
    assert dm.data_test is not None
    raw_sample = dm.data_test[tile_idx]
    s2_t = raw_sample["s2"].unsqueeze(0).to(device)
    te_t = raw_sample["temporal_enc_s2"].unsqueeze(0).to(device)
    target_shape = (int(raw_sample["target"].shape[-2]), int(raw_sample["target"].shape[-1]))

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )
    cond_batch: dict[str, torch.Tensor] = {"s2": s2_t, "temporal_enc_s2": te_t}
    if "target_doy" in raw_sample:
        cond_batch["target_doy"] = raw_sample["target_doy"].unsqueeze(0).to(device)
    with torch.no_grad(), amp_ctx:
        if _is_flow_model(model):
            cond = cast(MOSSFlowLitModule, model)._condition_features(cond_batch)
            return cond.detach().cpu(), target_shape
        logits = cast(MOSSLiteLitModule, model)(s2_t, target_shape, te_t)[:, 0]
        return logits.detach().cpu(), target_shape


def sample_tile_live(
    model_config_path: str,
    ckpt_path: str,
    data_dir: str,
    fold: int,
    target_gsd: float,
    norm_stats: str,
    tile_idx: int,
    sampler: str,
    steps: int,
    corrector_strength: float,
    seed: int,
) -> np.ndarray:
    """Generate one live prediction for ``tile_idx`` from a fresh random noise ``seed``."""
    model, device = load_model_cached(model_config_path, ckpt_path)
    cond_cpu, _ = get_tile_condition_cached(
        model_config_path, ckpt_path, data_dir, fold, target_gsd, norm_stats, tile_idx
    )
    if not _is_flow_model(model):
        return (cond_cpu[0].sigmoid() >= 0.5).numpy().astype(np.uint8)
    flow_model = cast(MOSSFlowLitModule, model)
    flow_model.sampler = cast(Literal["euler", "corrector"], sampler)
    flow_model.sampling_steps = int(steps)
    flow_model.corrector_strength = float(corrector_strength)
    flow_model.argmax_last = True

    cond = cond_cpu.to(device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )
    with torch.no_grad(), amp_ctx:
        gen = torch.Generator(device=device).manual_seed(int(seed))
        initial = sample_uniform_state(flow_model.flow_head, cond, generator=gen)
        endpoint = flow_model._sample_flow(cond, initial, generator=gen)
        return flow_model.decode(endpoint)[0].cpu().numpy().astype(np.uint8)


def plot_live_input_and_prediction(
    tile: TileResult,
    live_pred: np.ndarray,
    *,
    frame_idx: int | None = 0,
    s2_mode: str = "rgb",
    seed: int = 0,
    zoom_m: float = 600.0,
    cx_frac: float = 0.5,
    cy_frac: float = 0.5,
) -> Figure:
    """Render a crisp 1x4 qualitative panel: S2 input at date t, GT, live prediction, error map."""
    s2_sl, hr_sl = _crop_slices(
        (tile.s2_dn.shape[2], tile.s2_dn.shape[3]),
        (tile.gt.shape[0], tile.gt.shape[1]),
        cx_frac=cx_frac,
        cy_frac=cy_frac,
        zoom_m=zoom_m,
    )
    if s2_mode == "false_color":
        s2_img = s2_false_color_image(tile.s2_dn, frame_idx=frame_idx)[s2_sl]
        mode_tag = "NIR-R-G"
    else:
        s2_img = s2_rgb_image(tile.s2_dn, frame_idx=frame_idx)[s2_sl]
        mode_tag = "RGB"

    if frame_idx is None:
        s2_title = f"S2 Median {mode_tag} ({len(tile.dates)} dates, {int(zoom_m)}m)"
    else:
        idx = max(0, min(int(frame_idx), len(tile.dates) - 1))
        d = tile.dates[idx]
        d_fmt = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d
        s2_title = f"S2 {mode_tag} · {d_fmt} ({idx + 1}/{len(tile.dates)})"

    gt = tile.gt[hr_sl]
    pred = live_pred[hr_sl]
    valid = gt != MOROCCO_IGNORE_INDEX
    n_val = int(valid.sum())
    gt_pct = 100.0 * float((gt[valid] == 1).sum()) / max(n_val, 1)
    pr_pct = 100.0 * float((pred[valid] == 1).sum()) / max(n_val, 1)
    tp = int(((pred[valid] == 1) & (gt[valid] == 1)).sum())
    fp = int(((pred[valid] == 1) & (gt[valid] == 0)).sum())
    fn = int(((pred[valid] == 0) & (gt[valid] == 1)).sum())
    f1, prec, rec = _f1_prec_rec(tp, fp, fn)

    fig, axs = plt.subplots(1, 4, figsize=(16.5, 4.3), dpi=135)
    axs[0].imshow(s2_img, interpolation="nearest")
    axs[0].set_title(s2_title, fontsize=10)

    axs[1].imshow(
        np.ma.masked_where(~valid, gt),
        vmin=0,
        vmax=1,
        cmap=BINARY_MASK_CMAP,
        interpolation="nearest",
    )
    axs[1].set_title(f"GT Crowns ({tile.bound_id} | {gt_pct:.1f}%)", fontsize=10)

    axs[2].imshow(
        np.ma.masked_where(~valid, pred),
        vmin=0,
        vmax=1,
        cmap=BINARY_MASK_CMAP,
        interpolation="nearest",
    )
    axs[2].set_title(f"Live Prediction (seed #{seed} | {pr_pct:.1f}%)", fontsize=10)

    axs[3].imshow(make_error_overlay(gt, pred), interpolation="nearest")
    axs[3].set_title(
        f"Error (TP=grn FP=red FN=blu)\nF1={f1:.3f} · P={prec:.2f} · R={rec:.2f}", fontsize=9.5
    )

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig
