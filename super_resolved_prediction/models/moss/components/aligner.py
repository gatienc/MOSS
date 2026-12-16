"""Lucas–Kanade registration of the dates of a series onto their temporal median.

The dates of a Sentinel-2 series are misregistered by a fraction of a pixel. ``UpsamplingInConv``
(``moss.py``) can translate each date's fine-grid features onto the per-pixel temporal median of
the valid dates, so the U-TAE skip connections average aligned dates. The shift is estimated on the
input grid and scaled to the fine grid: either learned (``LucasKanadeAlign``) from a learned 1×1
conv–ReLU–conv projection of the input bands onto one channel, or the Gauss–Newton estimate of the
10 m bands (``lucas_kanade``).
"""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# The 10 m bands (B02, B03, B04, B08) in the band order shared by every Sentinel-2 dataset.
S2_10M_BANDS = (0, 1, 2, 6)

# Shift estimate of ``UpsamplingInConv``: learned from a one-channel 1×1 projection of the input
# bands, the Gauss–Newton shift of the 10 m bands, or no registration (dates are not translated).
Registration = Literal["projected", "gauss_newton", "none"]


def temporal_median(x: Tensor, pad_mask: Tensor) -> Tensor:
    """Per-pixel median over the valid dates of a (B, T, C, H, W) stack, as (B, C, H, W).

    Inputs are assumed NaN-free; NaN only marks the padded dates (``True`` in the (B, T)
    ``pad_mask``) because ``nanmedian`` is torch's only median that skips entries.
    """
    masked = x.masked_fill(pad_mask[:, :, None, None, None], float("nan"))
    return masked.nanmedian(dim=1).values


def translate(x: Tensor, offsets: Tensor) -> Tensor:
    """Translate each (N, C, H, W) frame by its (N, 2) ``(dy, dx)`` pixel offset.

    Positive offsets move the content down/right; fractional offsets are bilinearly resampled with
    reflection padding, in float32.
    """
    n, _, h, w = x.shape
    offsets = offsets.float()
    # Content moving by +d means sampling the input at -d (normalized by 2/size). The grid is
    # built by hand, not with ``F.affine_grid``: its backward needs concrete sizes, which a
    # compiled model with a varying batch size no longer has.
    cols = (2 * torch.arange(w, device=x.device) + 1) / w - 1
    rows = (2 * torch.arange(h, device=x.device) + 1) / h - 1
    xs = cols - 2 * offsets[:, 1, None, None] / w  # (n, 1, w)
    ys = rows[:, None] - 2 * offsets[:, 0, None, None] / h  # (n, h, 1)
    grid = torch.stack((xs.expand(n, h, w), ys.expand(n, h, w)), dim=-1)
    # BF16 resolves only ~1/128 near ±1, about a pixel on a fine grid, so autocast must not
    # downcast the grid or the resampling.
    with torch.autocast(x.device.type, enabled=False):
        out = F.grid_sample(
            x.float(), grid, mode="bilinear", padding_mode="reflection", align_corners=False
        )
    return out.to(x.dtype)


def lucas_kanade(frames: Tensor, reference: Tensor, iterations: int = 5) -> Tensor:
    """Gauss–Newton Lucas–Kanade shifts that translate each date onto its sample's reference.

    If the content of a frame is displaced by a small ``d`` from the reference, ``frame −
    reference ≈ −d · ∇reference``, so the least-squares ``d`` solves the 2×2 normal equations of
    the reference's Sobel gradients, summed over channels and interior pixels (the zero border
    drops edge pixels). Each iteration translates the frames by the current shifts and removes
    the ``d`` of the result, which removes the bias of a single step (the gradients are smoothed,
    the residual is not). Computed in float32.

    Args:
        frames: (B, T, C, H, W) dates.
        reference: (B, C, H, W) reference of each sample.
        iterations: Gauss–Newton iterations.

    Returns:
        (B·T, 2) ``(dy, dx)`` shifts in pixels, in the ``translate`` convention, clamped to one
        pixel per axis (the iterations are unbounded).
    """
    b, t = frames.shape[:2]
    frames, reference = frames.float().flatten(0, 1), reference.float()
    gx = reference[..., :-2, :] + 2 * reference[..., 1:-1, :] + reference[..., 2:, :]  # smooth y
    gx = F.pad((gx[..., 2:] - gx[..., :-2]) / 8, (1, 1, 1, 1))  # differentiate along x
    gy = reference[..., :, :-2] + 2 * reference[..., :, 1:-1] + reference[..., :, 2:]  # smooth x
    gy = F.pad((gy[..., 2:, :] - gy[..., :-2, :]) / 8, (1, 1, 1, 1))  # differentiate along y
    gxx, gyy, gxy = (
        (p * q).sum(dim=(1, 2, 3)).repeat_interleave(t) for p, q in ((gx, gx), (gy, gy), (gx, gy))
    )
    determinant = gxx * gyy - gxy**2
    shifts = frames.new_zeros(b * t, 2)
    for _ in range(iterations):
        residual = translate(frames, shifts).unflatten(0, (b, t)) - reference[:, None]
        rgx, rgy = ((residual * g[:, None]).sum(dim=(2, 3, 4)).flatten() for g in (gx, gy))
        step = torch.stack([gxx * rgy - gxy * rgx, gyy * rgx - gxy * rgy], dim=1)
        shifts = shifts + step / determinant[:, None]
    return shifts.clamp(-1.0, 1.0)


class LucasKanadeAlign(nn.Module):
    """Lucas–Kanade registration: an MLP maps fixed gradient moments to each date's shift.

    For a small shift ``d``, ``frame - median ≈ -d · ∇median``. Per channel, the mean over interior
    pixels of the residual times the median's Sobel gradients (``r·gx``, ``r·gy``) and of the
    structure tensor (``gx²``, ``gy²``, ``gx·gy``) are the least-squares statistics of that shift;
    an MLP maps them to a ``tanh``-bounded (dy, dx) shift. No convolution is learned.

    Args:
        channels: Number of feature channels of the frames.
        max_shift: Bound on the predicted shift per axis, in pixels.
    """

    def __init__(self, channels: int, max_shift: float = 1.0) -> None:
        super().__init__()
        self.max_shift = max_shift
        self.fc = nn.Sequential(nn.Linear(5 * channels, 16), nn.ReLU(), nn.Linear(16, 2))

    def features(self, frames: Tensor, median: Tensor) -> Tensor:
        """Per-channel interior means of ``r·gx, r·gy, gx², gy², gx·gy``, as five (B·T, C) blocks.

        ``r`` is ``frame − median``. The median's Sobel gradients (separable, written with slices;
        the zero border drops edge pixels) and structure tensor are computed once per sample, and
        ``Σ r·g = Σ frame·g − Σ median·g`` is contracted over every date at once (in BF16
        under autocast: ``Σ median·g`` is only a border term, so the difference does not cancel).

        Args:
            frames: (B, T, C, H, W) per-date features.
            median: (B, C, H, W) temporal median of the sample's valid dates.
        """
        median = median.float()
        h, w = median.shape[-2:]
        gx = median[..., :-2, :] + 2 * median[..., 1:-1, :] + median[..., 2:, :]  # smooth along y
        gx = F.pad((gx[..., 2:] - gx[..., :-2]) / 8, (1, 1, 1, 1))  # differentiate along x
        gy = median[..., :, :-2] + 2 * median[..., :, 1:-1] + median[..., :, 2:]  # smooth along x
        gy = F.pad((gy[..., 2:, :] - gy[..., :-2, :]) / 8, (1, 1, 1, 1))  # differentiate along y
        t = frames.shape[1]
        residual = [
            torch.einsum("btchw,bchw->btc", frames, g) - (median * g).sum(dim=(-2, -1))[:, None]
            for g in (gx, gy)
        ]
        structure = [
            (a * b).sum(dim=(-2, -1))[:, None].expand(-1, t, -1)
            for a, b in ((gx, gx), (gy, gy), (gx, gy))
        ]
        return torch.cat(residual + structure, dim=2).flatten(0, 1) / ((h - 2) * (w - 2))

    def forward(self, frames: Tensor, median: Tensor) -> Tensor:
        """(B·T, 2) ``translate`` shifts of the (B, T, C, H, W) frames onto their median."""
        return torch.tanh(self.fc(self.features(frames, median))) * self.max_shift
