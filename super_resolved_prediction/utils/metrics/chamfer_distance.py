"""Boundary Chamfer-L1 distance for semantic segmentation evaluation.

Computes the Chamfer distance between predicted and ground truth segmentation
boundaries using **plain Euclidean distance** (:math:`\\|a - b\\|_2`, not squared).
This is the Chamfer-L1 variant (as opposed to Chamfer-L2, which uses squared
Euclidean distances).

A pixel is considered a boundary pixel when its label differs from its left or its top
neighbor, so each class edge is one pixel thick and an edge shifted by ``d`` pixels is at
distance exactly ``d``. Distance transforms compute the displacement in both directions
(pred→GT and GT→pred).

Formulation
-----------
Forward direction (prediction → ground truth):

.. math::
    CD_{S \\rightarrow GT} = \\frac{1}{|B_S|} \\sum_{p \\in B_S}
        \\min\\left(g \\min_{q \\in B_{GT}} \\|p - q\\|_2, \\delta\\right)

Reverse direction (ground truth → prediction):

.. math::
    CD_{GT \\rightarrow S} = \\frac{1}{|B_{GT}|} \\sum_{q \\in B_{GT}}
        \\min\\left(g \\min_{p \\in B_S} \\|q - p\\|_2, \\delta\\right)

Symmetric (bidirectional) Chamfer-L1:

.. math::
    CD = \\frac{CD_{S \\rightarrow GT} + CD_{GT \\rightarrow S}}{2}

Where:
    - :math:`B_S`: set of boundary pixels in the predicted segmentation.
    - :math:`B_{GT}`: set of boundary pixels in the ground-truth segmentation.
    - :math:`\\|p - q\\|_2`: Euclidean distance between pixels :math:`p` and :math:`q`.
    - :math:`g`: ground sample distance of the grid (meters per pixel).
    - :math:`\\delta`: distance threshold in meters (``max_distance``, default 20 m).

The threshold stops one misclassified region, whose boundary has no match nearby,
from dominating the mean. A boundary set that is empty has no match at all, so each
pixel of the other set contributes :math:`\\delta`.

The terms are computed per image, and the reported values are the mean over images
(each image has the same weight, independent of its number of boundary pixels).

This is the Chamfer-L1 variant (plain Euclidean distance). The Chamfer-L2 variant
would use squared distances :math:`\\|p - q\\|_2^2` in the sum; we do not compute that.

Pixel distances are converted to meters at update time via the ``gsd`` argument
(ground sample distance, meters per pixel of the grid ``update`` is called on), so
reported values are in meters. Since input and target cover the same geographic
footprint, callers can derive the GSD of any prediction grid from the input GSD and
the shape ratio: ``gsd = input_gsd * input_width / pred_width``. With the default
``gsd=1.0`` the values are plain pixel distances.

Lower is better. :math:`CD = 0` means perfect boundary alignment.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt


def _extract_boundaries(label_map: np.ndarray) -> np.ndarray:
    """Extract boundary pixels from a 2-D label map.

    A pixel is a boundary pixel if it differs from its left or its top neighbor, so
    each edge between two pixels marks only the pixel on its right or bottom side.
    Prediction and target share the rule, which makes the offset of the marked side cancel.

    Args:
        label_map: ``(H, W)`` integer label array.

    Returns:
        ``(H, W)`` boolean array where ``True`` indicates a boundary pixel.
    """
    H, W = label_map.shape
    boundary = np.zeros((H, W), dtype=bool)

    boundary[:, 1:] |= label_map[:, :-1] != label_map[:, 1:]
    boundary[1:, :] |= label_map[:-1, :] != label_map[1:, :]

    return boundary


class ChamferDistance:
    """Boundary Chamfer distance accumulator.

    Computes the forward (pred→GT), reverse (GT→pred), and symmetric Chamfer distance
    between predicted and ground truth segmentation boundaries using distance transforms.

    All computation runs on CPU via numpy / scipy.

    Args:
        ignore_index: Void label of the target (predictions never carry it). Target
            pixels with this label are excluded from both boundary sets.
        void_dilation: Dilate the ignore-label mask by this many pixels (4-connected)
            before exclusion, so boundaries that merely hug a void region (e.g. patch
            borders, void polygon outlines) don't contribute to the distance. 0
            disables dilation; ignored when ``ignore_index`` is None.
        max_distance: Threshold, in meters, on the distance of one boundary pixel to
            the other boundary set. ``None`` disables it; images where only one
            boundary set is empty are then skipped, since their distance is infinite.

    Example::

        meter = ChamferDistance(ignore_index=19, void_dilation=2)
        for batch in dataloader:
            meter.update(preds, target, gsd=1.0)  # preds on a 1 m grid
        result = meter.compute()
        # {"chamfer-L1": 1.27, "chamfer-L1_pred_to_gt": 1.31, "chamfer-L1_gt_to_pred": 1.23}
    """

    def __init__(
        self,
        ignore_index: int | None = None,
        void_dilation: int = 0,
        max_distance: float | None = 20.0,
    ) -> None:
        self._ignore_index = ignore_index
        self._void_dilation = void_dilation
        self._max_distance = max_distance
        self.reset()

    def reset(self) -> None:
        """Reset accumulated statistics."""
        # Sums of per-image means, and the number of images in each sum.
        # Forward: pred → GT
        self._sum_pred_to_gt: float = 0.0
        self._images_pred: int = 0
        # Reverse: GT → pred
        self._sum_gt_to_pred: float = 0.0
        self._images_gt: int = 0
        # Symmetric
        self._sum_symmetric: float = 0.0
        self._images: int = 0

    def update(self, preds: torch.Tensor, target: torch.Tensor, gsd: float = 1.0) -> None:
        """Accumulate Chamfer distance statistics for a batch.

        Args:
            preds: ``(B, H, W)`` predicted class IDs (long).
            target: ``(B, H, W)`` ground truth class IDs (long).
            gsd: Ground sample distance of the ``preds``/``target`` grid, in meters
                per pixel. Distances are converted with ``pixel_distance * gsd`` before
                the threshold, so batches at different resolutions can be mixed.
        """
        preds_np = preds.cpu().numpy()
        target_np = target.cpu().numpy()

        for b in range(preds_np.shape[0]):
            pred_boundary = _extract_boundaries(preds_np[b])
            gt_boundary = _extract_boundaries(target_np[b])

            # Exclude boundary pixels on (or, with dilation, near) the target's void
            # pixels from both boundary sets: a boundary against void is a label
            # artifact, not a real class edge to match. Void only exists in the
            # target — predictions never carry it.
            if self._ignore_index is not None:
                void = target_np[b] == self._ignore_index
                if self._void_dilation > 0 and void.any():
                    void = binary_dilation(void, iterations=self._void_dilation)
                pred_boundary[void] = False
                gt_boundary[void] = False

            has_pred = bool(pred_boundary.any())
            has_gt = bool(gt_boundary.any())
            if not has_pred and not has_gt:
                continue
            # Without a threshold, a boundary with no match has an infinite distance.
            if self._max_distance is None and has_pred != has_gt:
                continue

            # Forward: each predicted boundary pixel → distance to nearest GT boundary.
            # Reverse: each GT boundary pixel → distance to nearest predicted boundary.
            cd_pred_to_gt = self._directional_mean(pred_boundary, gt_boundary, gsd)
            cd_gt_to_pred = self._directional_mean(gt_boundary, pred_boundary, gsd)
            if has_pred:
                self._sum_pred_to_gt += cd_pred_to_gt
                self._images_pred += 1
            if has_gt:
                self._sum_gt_to_pred += cd_gt_to_pred
                self._images_gt += 1

            # Symmetric: one direction missing → use the other as-is.
            if has_pred and has_gt:
                self._sum_symmetric += (cd_pred_to_gt + cd_gt_to_pred) / 2.0
            else:
                self._sum_symmetric += cd_pred_to_gt if has_pred else cd_gt_to_pred
            self._images += 1

    def _directional_mean(
        self, source_boundary: np.ndarray, other_boundary: np.ndarray, gsd: float
    ) -> float:
        """Mean thresholded distance, in meters, from ``source`` to ``other`` boundary pixels."""
        if not source_boundary.any():
            return 0.0
        if not other_boundary.any():
            # No match anywhere: every source pixel is at the threshold. The caller
            # skips this case when there is no threshold.
            return float(cast(float, self._max_distance))
        # Distance from any pixel to the nearest other boundary pixel.
        # ~boundary inverts the mask: True = interior, False = boundary.
        distances = distance_transform_edt(~other_boundary)[source_boundary] * gsd
        if self._max_distance is not None:
            distances = np.minimum(distances, self._max_distance)
        return float(distances.mean())

    def compute(self) -> dict[str, float]:
        """Compute the directional and symmetric Chamfer distances in meters.

        Each value is the mean of the per-image values over the images where it is
        defined (the source boundary set is not empty).

        Returns:
            Dict with:
                - ``"chamfer-L1"``: symmetric Chamfer distance (average of forward and reverse).
                - ``"chamfer-L1_pred_to_gt"``: forward direction (pred boundary → GT).
                - ``"chamfer-L1_gt_to_pred"``: reverse direction (GT boundary → pred).
            Values are in meters (assuming ``update`` was called with the grid's GSD),
            0.0 when no boundary pixels were seen.
        """
        cd_pred_to_gt = self._sum_pred_to_gt / self._images_pred if self._images_pred > 0 else 0.0
        cd_gt_to_pred = self._sum_gt_to_pred / self._images_gt if self._images_gt > 0 else 0.0
        cd = self._sum_symmetric / self._images if self._images > 0 else 0.0

        return {
            "chamfer-L1": cd,
            "chamfer-L1_pred_to_gt": cd_pred_to_gt,
            "chamfer-L1_gt_to_pred": cd_gt_to_pred,
        }
