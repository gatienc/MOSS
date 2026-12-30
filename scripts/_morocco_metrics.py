"""Probabilistic and spatial verification metrics for Morocco tree-crown evaluation.

Includes:
- Fair (unbiased finite-ensemble) CRPS and Fortin et al. (2014) Spread--Skill Ratio.
- Multi-scale valid-masked local canopy fractions and Fractions Skill Score (FSS).
- Connected-component object counts (binary and 3-class outer/inner separated crowns).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as cc_label
from scipy.stats import wasserstein_distance

_STRUCT_8 = np.ones((3, 3), dtype=np.int8)


def fair_crps(ensemble: np.ndarray, obs: np.ndarray) -> float:
    """Compute mean fair (unbiased finite-ensemble) CRPS across ``N`` observations.

    Args:
        ensemble: Array of shape ``(N, K)`` (or ``(K,)`` for a single observation) containing ``K``
            exchangeable ensemble draws.
        obs: Array of shape ``(N,)`` (or scalar) containing ground-truth observations.

    Returns:
        Mean fair CRPS over the ``N`` observations. For ``K == 1`` this reduces to MAE.
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if ens.ndim == 1:
        ens = ens[None, :]
        y = np.asarray([float(y)], dtype=np.float64)
    if ens.shape[0] == 0:
        return float("nan")

    k = ens.shape[1]
    term1 = np.mean(np.abs(ens - y[:, None]), axis=1)
    if k < 2:
        return float(np.mean(term1))

    # Exact O(K log K) fair spread: (1 / (K * (K - 1))) * sum_i (2*i - K - 1) * x_(i)
    ens_sorted = np.sort(ens, axis=1)
    weights = (2.0 * np.arange(1, k + 1, dtype=np.float64) - k - 1.0) / (k * (k - 1))
    spread_term = ens_sorted @ weights
    return float(np.mean(term1 - spread_term))


def spread_skill_ratio(ensemble: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Compute ensemble-mean RMSE (skill), finite-ensemble RMS spread, and Spread--Skill Ratio.

    Uses the unbiased Fortin et al. (2014) correction ``sqrt((K + 1) / K * mean(var_ddof1))`` so a
    calibrated exchangeable ensemble has expected ``ssr == 1.0``.
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if ens.ndim == 1:
        ens = ens[None, :]
        y = np.asarray([float(y)], dtype=np.float64)
    if ens.shape[0] == 0:
        return {"rmse": float("nan"), "spread": float("nan"), "ssr": float("nan")}

    k = ens.shape[1]
    ens_mean = ens.mean(axis=1)
    rmse = float(np.sqrt(np.mean((ens_mean - y) ** 2)))
    if k < 2:
        return {"rmse": rmse, "spread": float("nan"), "ssr": float("nan")}

    sample_var = np.var(ens, axis=1, ddof=1)
    spread = float(np.sqrt(((k + 1.0) / k) * np.mean(sample_var)))
    ssr = spread / rmse if rmse > 1e-12 else float("nan")
    return {"rmse": rmse, "spread": spread, "ssr": ssr}


def regression_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, bias, R², and Pearson r between 1-D prediction and target arrays."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.size == 0:
        return {k: float("nan") for k in ("mae", "rmse", "bias", "r2", "corr")}
    err = p - g
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((g - g.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(p, g)[0, 1]) if len(p) > 1 and p.std() > 0 and g.std() > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "bias": bias, "r2": r2, "corr": corr}


def local_canopy_fractions(
    draws_tree: np.ndarray,
    gt_tree: np.ndarray,
    valid: np.ndarray,
    *,
    window_px: int,
    min_valid_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract non-overlapping multi-scale local canopy fractions (in ``[0, 1]``).

    Args:
        draws_tree: ``(K, H, W)`` float/bool binary tree indicator for ``K`` ensemble draws.
        gt_tree: ``(H, W)`` float/bool binary tree ground truth.
        valid: ``(H, W)`` bool valid-pixel mask (excludes ``-100`` ignore pixels).
        window_px: Square neighborhood side length in pixels (e.g. ``round(scale_m / gsd)``).
        min_valid_frac: Keep windows where at least this fraction of pixels is valid.

    Returns:
        ``(ens_fracs, gt_fracs)`` with shapes ``(M, K)`` and ``(M,)`` for all kept windows ``M``.
    """
    w = max(1, int(window_px))
    v_f = valid.astype(np.float32)
    gt_f = (gt_tree.astype(np.float32)) * v_f
    dr_f = draws_tree.astype(np.float32) * v_f[None, :, :]

    # Pool with stride=w so each window is an independent spatial cell (no overlap correlation).
    v_t = torch.from_numpy(v_f)[None, None]
    gt_t = torch.from_numpy(gt_f)[None, None]
    dr_t = torch.from_numpy(dr_f)[:, None]

    v_mean = F.avg_pool2d(v_t, kernel_size=w, stride=w)[0, 0]
    keep = v_mean >= min_valid_frac
    if not bool(keep.any()):
        return np.empty((0, draws_tree.shape[0]), dtype=np.float64), np.empty((0,), dtype=np.float64)

    denom = v_mean[keep]
    gt_frac = (F.avg_pool2d(gt_t, kernel_size=w, stride=w)[0, 0][keep] / denom).numpy().astype(np.float64)
    dr_pool = F.avg_pool2d(dr_t, kernel_size=w, stride=w)[:, 0]  # (K, H', W')
    ens_frac = (dr_pool[:, keep] / denom[None, :]).T.numpy().astype(np.float64)  # (M, K)
    return ens_frac, gt_frac


def compute_fss_from_fractions(ens_fracs: np.ndarray, gt_fracs: np.ndarray) -> dict[str, float]:
    """Compute single-draw mean FSS and ensemble-mean FSS from pooled local canopy fractions.

    ``FSS = 1 - sum((f - o)^2) / (sum(f^2) + sum(o^2))`` (Roberts & Lean 2008).
    """
    if ens_fracs.shape[0] == 0:
        return {"fss_draw_mean": float("nan"), "fss_ens_mean": float("nan")}

    gt_sq = float(np.sum(gt_fracs**2))
    draw_fss: list[float] = []
    for k in range(ens_fracs.shape[1]):
        fk = ens_fracs[:, k]
        denom = float(np.sum(fk**2)) + gt_sq
        mse = float(np.sum((fk - gt_fracs) ** 2))
        draw_fss.append(1.0 - mse / denom if denom > 1e-12 else 1.0)

    f_mean = ens_fracs.mean(axis=1)
    denom_m = float(np.sum(f_mean**2)) + gt_sq
    mse_m = float(np.sum((f_mean - gt_fracs) ** 2))
    fss_ens = 1.0 - mse_m / denom_m if denom_m > 1e-12 else 1.0
    return {"fss_draw_mean": float(np.mean(draw_fss)), "fss_ens_mean": fss_ens}


def count_tree_components(mask: np.ndarray, valid: np.ndarray) -> int:
    """Count 8-connected binary tree components (``mask > 0``) inside ``valid``."""
    binary = (mask > 0) & valid
    if not binary.any():
        return 0
    _, n_comp = cc_label(binary, structure=_STRUCT_8)
    return int(n_comp)


def count_3class_crowns(mask: np.ndarray, valid: np.ndarray) -> int:
    """Count separated tree crowns from a 3-class mask (``1=outer``, ``2=inner``).

    Each 8-connected ``inner`` component counts as one crown; any connected ``tree`` blob that has
    no ``inner`` pixel (small isolated trees) also counts as one crown.
    """
    inner = (mask == 2) & valid
    tree = (mask > 0) & valid
    if not tree.any():
        return 0
    _, n_inner = cc_label(inner, structure=_STRUCT_8)
    labeled_tree, n_tree = cc_label(tree, structure=_STRUCT_8)
    if n_inner == 0:
        return int(n_tree)
    # Count tree blobs that do NOT contain any inner pixel
    tree_ids_with_inner = set(np.unique(labeled_tree[inner]).tolist())
    tree_ids_with_inner.discard(0)
    n_outer_only = int(n_tree) - len(tree_ids_with_inner)
    return int(n_inner) + max(n_outer_only, 0)


def extract_crown_areas_m2(mask: np.ndarray, valid: np.ndarray, *, gsd: float) -> np.ndarray:
    """Return 8-connected binary tree component areas in square meters inside ``valid``."""
    binary = (mask > 0) & valid
    if not binary.any():
        return np.empty((0,), dtype=np.float64)
    labeled, n_comp = cc_label(binary, structure=_STRUCT_8)
    if n_comp == 0:
        return np.empty((0,), dtype=np.float64)
    px_counts = np.bincount(labeled.ravel())[1:]
    return px_counts.astype(np.float64) * (float(gsd) ** 2)


def crown_size_distribution_metrics(
    pred_areas_m2: np.ndarray,
    gt_areas_m2: np.ndarray,
    *,
    num_draws: int = 1,
) -> dict[str, float]:
    """Compare predicted vs. ground-truth crown area distributions (in ``m²``).

    ``pred_areas_m2`` may pool crowns across ``num_draws`` stochastic draws; ``pred_count`` is
    divided by ``num_draws`` so ``count_ratio`` compares per-draw crown counts against ``gt_count``.
    """
    pr = np.asarray(pred_areas_m2, dtype=np.float64)
    gt = np.asarray(gt_areas_m2, dtype=np.float64)
    k = max(1, int(num_draws))
    gt_n = float(gt.size)
    pr_n = float(pr.size) / k
    if gt.size == 0 or pr.size == 0:
        return {
            "gt_count": gt_n,
            "pred_count": pr_n,
            "count_ratio": pr_n / gt_n if gt_n > 0 else float("nan"),
            "gt_median_m2": float(np.median(gt)) if gt.size else float("nan"),
            "pred_median_m2": float(np.median(pr)) if pr.size else float("nan"),
            "median_ratio": float("nan"),
            "gt_p90_m2": float(np.percentile(gt, 90)) if gt.size else float("nan"),
            "pred_p90_m2": float(np.percentile(pr, 90)) if pr.size else float("nan"),
            "p90_ratio": float("nan"),
            "wasserstein_log10_area": float("nan"),
        }
    gt_med = float(np.median(gt))
    pr_med = float(np.median(pr))
    gt_p90 = float(np.percentile(gt, 90))
    pr_p90 = float(np.percentile(pr, 90))
    w1_log10 = float(wasserstein_distance(np.log10(pr), np.log10(gt)))
    return {
        "gt_count": gt_n,
        "pred_count": pr_n,
        "count_ratio": pr_n / gt_n,
        "gt_median_m2": gt_med,
        "pred_median_m2": pr_med,
        "median_ratio": pr_med / gt_med if gt_med > 0 else float("nan"),
        "gt_p90_m2": gt_p90,
        "pred_p90_m2": pr_p90,
        "p90_ratio": pr_p90 / gt_p90 if gt_p90 > 0 else float("nan"),
        "wasserstein_log10_area": w1_log10,
    }
