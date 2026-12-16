"""Hand-computed correctness tests for the repository's Chamfer boundary metric."""

import numpy as np
import pytest
import torch

from super_resolved_prediction.utils.metrics.chamfer_distance import (
    ChamferDistance,
    _extract_boundaries,
)


def test_extract_boundaries_flags_neighbor_disagreements() -> None:
    """A pixel is a boundary if it differs from its left or top neighbor."""
    labels = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    expected = np.zeros((3, 3), dtype=bool)
    expected[[1, 1, 2], [1, 2, 1]] = True
    np.testing.assert_array_equal(_extract_boundaries(labels), expected)


def test_extract_boundaries_uniform_map_has_no_boundaries() -> None:
    """A constant label map has no boundaries."""
    labels = np.full((3, 3), 7)
    np.testing.assert_array_equal(_extract_boundaries(labels), np.zeros((3, 3), dtype=bool))


def test_chamfer_distance_perfect_alignment_is_zero() -> None:
    """Identical boundary sets give zero Chamfer distance in both directions."""
    meter = ChamferDistance()
    labels = torch.tensor([[[0, 1, 0]]])
    meter.update(labels, labels)
    assert meter.compute() == {
        "chamfer-L1": 0.0,
        "chamfer-L1_pred_to_gt": 0.0,
        "chamfer-L1_gt_to_pred": 0.0,
    }


def test_chamfer_distance_hand_computed() -> None:
    """Boundaries offset by one pixel produce a mean distance of 1 px each way."""
    meter = ChamferDistance()
    meter.update(torch.tensor([[[0, 1, 1]]]), torch.tensor([[[1, 1, 0]]]))
    assert meter.compute() == {
        "chamfer-L1": 1.0,
        "chamfer-L1_pred_to_gt": 1.0,
        "chamfer-L1_gt_to_pred": 1.0,
    }


def test_chamfer_distance_equals_edge_shift() -> None:
    """A straight edge shifted by ``d`` pixels, in either direction, is at distance ``d``."""
    edge = torch.tensor([[[0] * 4 + [1] * 8]])
    shifted = torch.tensor([[[0] * 7 + [1] * 5]])
    meter = ChamferDistance()
    meter.update(edge, shifted)
    meter.update(shifted, edge)
    assert meter.compute()["chamfer-L1"] == pytest.approx(3.0)


def test_chamfer_distance_scales_with_gsd() -> None:
    """Pixel distances are converted to meters via the grid's GSD."""
    meter = ChamferDistance()
    meter.update(torch.tensor([[[0, 1, 1]]]), torch.tensor([[[1, 1, 0]]]), gsd=2.0)
    assert meter.compute()["chamfer-L1"] == pytest.approx(2.0)


def test_chamfer_distance_excludes_void_pixels() -> None:
    """Boundary pixels on the target's void label are dropped from both sets."""
    meter = ChamferDistance(ignore_index=19)
    meter.update(torch.tensor([[[0, 1, 1]]]), torch.tensor([[[19, 1, 0]]]))
    result = meter.compute()
    assert result["chamfer-L1_pred_to_gt"] == pytest.approx(0.0)
    assert result["chamfer-L1_gt_to_pred"] == pytest.approx(0.5)
    assert result["chamfer-L1"] == pytest.approx(0.25)


def test_chamfer_distance_averages_per_image() -> None:
    """Each image has the same weight, independent of its number of boundary pixels."""
    meter = ChamferDistance()
    # Image 0: matching boundaries, 3 boundary pixels per set.
    # Image 1: boundaries offset by one pixel, 1 boundary pixel per set.
    preds = torch.tensor([[[0, 1, 0, 1]], [[0, 1, 1, 1]]])
    target = torch.tensor([[[0, 1, 0, 1]], [[1, 1, 0, 0]]])
    meter.update(preds, target)
    # Per image: 0 and 1. Pixel pooling would give (0 + 1) / (3 + 1) = 1/4.
    assert meter.compute()["chamfer-L1"] == pytest.approx(0.5)


def test_chamfer_distance_caps_each_pixel_distance() -> None:
    """Distances above ``max_distance`` (in meters) contribute ``max_distance``."""
    preds = torch.tensor([[[0, 1] + [1] * 20]])
    target = torch.tensor([[[0] * 20 + [1, 1]]])
    uncapped = ChamferDistance(max_distance=None)
    uncapped.update(preds, target, gsd=1.0)
    capped = ChamferDistance(max_distance=5.0)
    capped.update(preds, target, gsd=1.0)
    assert uncapped.compute()["chamfer-L1"] == pytest.approx(19.0)
    assert capped.compute()["chamfer-L1"] == pytest.approx(5.0)


def test_chamfer_distance_missing_boundary_contributes_threshold() -> None:
    """A target boundary with no predicted boundary at all contributes ``max_distance``."""
    meter = ChamferDistance(max_distance=10.0)
    meter.update(torch.tensor([[[0, 0, 0]]]), torch.tensor([[[0, 1, 1]]]), gsd=1.0)
    assert meter.compute() == {
        "chamfer-L1": 10.0,
        "chamfer-L1_pred_to_gt": 0.0,
        "chamfer-L1_gt_to_pred": 10.0,
    }
