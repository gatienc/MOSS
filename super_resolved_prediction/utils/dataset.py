"""Base Sample TypedDict and shared utilities for all datasets."""

from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

import numpy as np
import torch
from torch import Tensor


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a dataset directory or required files are missing."""

    def __init__(self, dataset: object) -> None:
        root = getattr(dataset, "root", None)
        super().__init__(f"{type(dataset).__name__} dataset not found at {root!r}")


class BaseSample(TypedDict):
    """Base sample with Sentinel-2 imagery, acquisition dates, and temporal positions.

    Every sample contains ``s2`` (Sentinel-2) and its per-timestep acquisition dates (``date_s2``)
    or temporal encoding (``temporal_enc_s2``). Dataset-specific subclasses add their own keys
    (``target``, ``prediction``, …).
    """

    s2: Tensor
    date_s2: np.ndarray
    temporal_enc_s2: Tensor


def evenly_spaced_frame_cap(
    x: Tensor, dates: np.ndarray, max_frames: int
) -> tuple[Tensor, np.ndarray]:
    """Keep at most ``max_frames`` uniformly spaced timesteps, including both endpoints.

    Uses ``linspace(0, T - 1, max_frames).round()`` over a series' own unpadded dates.
    """
    T = x.shape[0]
    if T <= max_frames:
        return x, dates
    keep = torch.linspace(0, T - 1, max_frames, device=x.device).round().long()
    return x[keep], dates[keep.cpu().numpy()]


def random_frame_cap(x: Tensor, dates: np.ndarray, max_frames: int) -> tuple[Tensor, np.ndarray]:
    """Randomly keep at most ``max_frames`` timesteps, preserving chronological order.

    Bounds the padded batch length (and therefore VRAM, which scales with ``B x T_pad``)
    against the long tail of the sequence-length distribution. The kept frames are a uniform
    random subset, not a prefix, so the seasonal coverage of long series is preserved.

    Args:
        x: Time series tensor ``(T, C, H, W)``.
        dates: Acquisition dates ``(T,)`` ndarray.
        max_frames: Maximum number of timesteps to keep.

    Returns:
        Tuple of ``(capped_x, capped_dates)`` with ``T <= max_frames``.
    """
    T = x.shape[0]
    if T <= max_frames:
        return x, dates
    keep = torch.randperm(T, device=x.device)[:max_frames].sort().values
    return x[keep], dates[keep.cpu().numpy()]


def pad_to_max_t(tensors: list[Tensor], fill_value: float, pad_t: int | None) -> Tensor:
    """Pad dim zero of tensors to the batch maximum, or at least ``pad_t``, and stack them."""
    max_t = max(pad_t or 0, *(tensor.shape[0] for tensor in tensors))
    padded: list[Tensor] = []
    for tensor in tensors:
        if tensor.shape[0] < max_t:
            pad = torch.full(
                (max_t - tensor.shape[0], *tensor.shape[1:]),
                fill_value,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            tensor = torch.cat((tensor, pad))
        padded.append(tensor)
    return torch.stack(padded)


def pad_time_series_collate(
    batch: Sequence[Mapping[str, Any]], pad_t: int | None = None
) -> dict[str, Any]:
    """Pad S2 time series to the batch maximum (and at least ``pad_t``).

    ``s2`` is padded with ``0``; ``temporal_enc_s2`` is padded with ``-1`` (since ``0`` is a valid
    day offset on the reference date).
    """
    out: dict[str, Any] = {}
    for key in batch[0]:
        tensors = [sample[key] for sample in batch]
        if key == "s2":
            out[key] = pad_to_max_t(tensors, fill_value=0.0, pad_t=pad_t)
        elif key == "temporal_enc_s2":
            out[key] = pad_to_max_t(tensors, fill_value=-1.0, pad_t=pad_t)
        else:
            out[key] = torch.stack(tensors)
    return out
