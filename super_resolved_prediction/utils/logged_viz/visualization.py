"""Visualization utilities for remote sensing data."""

import numpy as np
import torch
from torch import Tensor


def s2_rgb(
    s2: Tensor,
    *,
    rgb_indices: tuple[int, int, int] = (2, 1, 0),
    white_reflectance: float = 0.30,
) -> np.ndarray:
    """Render raw Sentinel-2 L2A reflectance as a natural-colour RGB composite.

    The same fixed reflectance stretch is applied to every band and image, preserving relative
    B04/B03/B02 values and therefore colour consistency between acquisitions. Input values must be
    harmonized L2A digital numbers encoding surface reflectance multiplied by 10,000.

    Args:
        s2: Raw S2 tensor of shape ``(T, C, H, W)`` or ``(C, H, W)``.
        rgb_indices: Indices of B04/B03/B02 in the input band order. The default matches the
            10-band B02/B03/B04/... arrays used by the temporal datasets.
        white_reflectance: Surface reflectance mapped to display white. The default gives the
            common fixed 0--3,000 DN visualization range.

    Returns:
        RGB numpy array of shape ``(H, W, 3)`` in ``[0, 1]``.
    """
    if s2.dim() == 4:
        s2 = s2[0]
    rgb = torch.nan_to_num(s2[list(rgb_indices)].float(), nan=0.0)
    reflectance = rgb / 10_000.0
    display = torch.clamp(reflectance / white_reflectance, 0.0, 1.0)
    return display.permute(1, 2, 0).detach().cpu().numpy()
