"""Contract tests for fair CRPS, Spread--Skill Ratio, FSS, and crown count metrics."""

from __future__ import annotations

import numpy as np
import pytest

from scripts._morocco_metrics import (
    compute_fss_from_fractions,
    count_3class_crowns,
    count_tree_components,
    crown_size_distribution_metrics,
    extract_crown_areas_m2,
    fair_crps,
    local_canopy_fractions,
    spread_skill_ratio,
)


def _naive_fair_crps(ensemble: np.ndarray, obs: np.ndarray) -> float:
    n, k = ensemble.shape
    vals = []
    for i in range(n):
        t1 = np.mean(np.abs(ensemble[i] - obs[i]))
        diffs = np.abs(ensemble[i, :, None] - ensemble[i, None, :])
        t2 = np.sum(diffs) / (2.0 * k * (k - 1))
        vals.append(t1 - t2)
    return float(np.mean(vals))


def test_fair_crps_matches_bruteforce_and_reduces_to_mae() -> None:
    rng = np.random.default_rng(42)
    ens = rng.normal(loc=10.0, scale=3.0, size=(25, 8))
    obs = rng.normal(loc=10.0, scale=3.0, size=(25,))
    assert fair_crps(ens, obs) == pytest.approx(_naive_fair_crps(ens, obs), rel=1e-12, abs=1e-12)

    # K = 1 reduces to MAE
    assert fair_crps(ens[:, :1], obs) == pytest.approx(float(np.mean(np.abs(ens[:, 0] - obs))))
    # Exact ensemble has zero CRPS
    exact = np.repeat(obs[:, None], 4, axis=1)
    assert fair_crps(exact, obs) == pytest.approx(0.0, abs=1e-12)


def test_spread_skill_ratio_is_calibrated_on_exchangeable_ensemble() -> None:
    rng = np.random.default_rng(123)
    mu = rng.uniform(0.0, 30.0, size=(4000, 1))
    # Draws and obs i.i.d. N(mu, 2^2) -> expected fair SSR == 1.0 even for small K=4
    ens = mu + rng.normal(0.0, 2.0, size=(4000, 4))
    obs = mu[:, 0] + rng.normal(0.0, 2.0, size=(4000,))
    res = spread_skill_ratio(ens, obs)
    assert 0.96 <= res["ssr"] <= 1.04


def test_local_canopy_fractions_and_fss_respect_valid_mask() -> None:
    gt = np.zeros((20, 20), dtype=bool)
    gt[2:6, 2:6] = True
    valid = np.ones((20, 20), dtype=bool)
    valid[:, 15:] = False  # masked column excluded

    draws_perfect = np.stack([gt, gt], axis=0)
    ef, gf = local_canopy_fractions(draws_perfect, gt, valid, window_px=10, min_valid_frac=0.5)
    assert ef.shape == (4, 2)
    fss = compute_fss_from_fractions(ef, gf)
    assert fss["fss_draw_mean"] == pytest.approx(1.0)
    assert fss["fss_ens_mean"] == pytest.approx(1.0)

    # Disjoint predictions have FSS == 0
    draws_wrong = np.zeros_like(draws_perfect)
    draws_wrong[:, 12:16, 12:15] = True
    ef_w, gf_w = local_canopy_fractions(draws_wrong, gt, valid, window_px=10, min_valid_frac=0.5)
    fss_w = compute_fss_from_fractions(ef_w, gf_w)
    assert fss_w["fss_draw_mean"] == pytest.approx(0.0)


def test_count_3class_crowns_separates_touching_trees_and_counts_small_outer_only() -> None:
    mask = np.zeros((12, 12), dtype=np.int8)
    valid = np.ones((12, 12), dtype=bool)
    # Two touching crowns sharing an outer border (1), with distinct inner cores (2)
    mask[1:4, 1:7] = 1
    mask[2, 2] = 2
    mask[2, 5] = 2
    # One small outer-only isolated tree (no inner core)
    mask[8:10, 8:10] = 1

    assert count_tree_components(mask, valid) == 2  # touching pair merged into 1 binary CC
    assert count_3class_crowns(mask, valid) == 3  # 2 inner cores + 1 outer-only crown


def test_crown_size_distribution_metrics_detects_confetti() -> None:
    gt_mask = np.zeros((20, 20), dtype=np.int8)
    valid = np.ones((20, 20), dtype=bool)
    # Two 4x4 crowns = 16 px each = 4.0 m² at 0.5 m GSD
    gt_mask[1:5, 1:5] = 1
    gt_mask[10:14, 10:14] = 2
    gt_areas = extract_crown_areas_m2(gt_mask, valid, gsd=0.5)
    assert gt_areas.tolist() == pytest.approx([4.0, 4.0])

    # Exact match has ratio=1.0 and W1=0.0
    exact = crown_size_distribution_metrics(gt_areas, gt_areas, num_draws=1)
    assert exact["count_ratio"] == pytest.approx(1.0)
    assert exact["median_ratio"] == pytest.approx(1.0)
    assert exact["wasserstein_log10_area"] == pytest.approx(0.0, abs=1e-12)

    # Confetti (8 tiny 1.0 m² dots over 2 draws -> 4/draw = 2x count, 0.25x median)
    confetti = np.full((8,), 1.0, dtype=np.float64)
    res = crown_size_distribution_metrics(confetti, gt_areas, num_draws=2)
    assert res["count_ratio"] == pytest.approx(2.0)
    assert res["median_ratio"] == pytest.approx(0.25)
    assert res["wasserstein_log10_area"] == pytest.approx(np.log10(4.0))
