"""Morocco tree-crown Sentinel-2 time-series segmentation dataset."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, ClassVar, NotRequired, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from torch import Tensor
from torch.utils.data import Dataset

from super_resolved_prediction.models.moss.components.grid import target_grid
from super_resolved_prediction.utils.dataset import BaseSample, DatasetNotFoundError
from super_resolved_prediction.utils.logged_viz.visualization import s2_rgb

MOROCCO_SPLITS = ("train", "val", "test")
MOROCCO_IGNORE_INDEX = -100
MOROCCO_CLASSES = ("background", "tree")
MOROCCO_3CLASS_NAMES = ("background", "outer_tree", "inner_tree")
MOROCCO_CMAP = ListedColormap(("#000000", "#ffffff"))
MOROCCO_3CLASS_CMAP = ListedColormap(("#111418", "#86efac", "#16a34a"))


class MoroccoSample(BaseSample):
    """Sentinel-2 time-series crop with a super-resolved tree-crown mask and target label DOY."""

    target: Tensor
    target_doy: Tensor
    prediction: NotRequired[Tensor]


def _parse_block_target_doy(block: dict[str, Any]) -> float:
    """Return day-of-year (1..366) of the VHR label ``acquisition_date`` (from ``manifest.json``)."""
    acq = block.get("acquisition_date")
    if isinstance(acq, str) and acq.strip():
        text = acq.strip()
        if len(text) == 8 and text.isdigit():
            d = date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        else:
            d = date.fromisoformat(text[:10])
        return float(d.timetuple().tm_yday)
    # Fallback to the middle S2 date if a synthetic block omits acquisition_date.
    dates = block.get("dates") or ()
    if dates:
        mid = str(dates[len(dates) // 2])
        d = date(int(mid[:4]), int(mid[4:6]), int(mid[6:8]))
        return float(d.timetuple().tm_yday)
    return 182.5


@dataclass(frozen=True)
class _EvalTile:
    """One deterministic evaluation window and its non-overlapping ownership box (in S2 px)."""

    block_idx: int
    win_r0: int
    win_c0: int
    own_r0: int
    own_c0: int
    own_r1: int
    own_c1: int


def _build_eval_tiles(
    block_idx: int,
    *,
    s2_height: int,
    s2_width: int,
    bound_bbox_s2: tuple[int, int, int, int],
    patch_size_s2: int,
    label_05m: np.ndarray,
    label_scale: int,
) -> list[_EvalTile]:
    """Tile ``bound_bbox_s2`` with ``patch_size_s2`` windows so every annotated pixel is owned once."""
    r0, c0, r1, c1 = bound_bbox_s2
    tiles: list[_EvalTile] = []
    for own_r0 in range(r0, r1, patch_size_s2):
        own_r1 = min(own_r0 + patch_size_s2, r1)
        # Center small ownership boxes inside the S2 context window; clamp to raster bounds.
        pad_r = (patch_size_s2 - (own_r1 - own_r0)) // 2
        win_r0 = min(max(own_r0 - pad_r, 0), s2_height - patch_size_s2)
        for own_c0 in range(c0, c1, patch_size_s2):
            own_c1 = min(own_c0 + patch_size_s2, c1)
            pad_c = (patch_size_s2 - (own_c1 - own_c0)) // 2
            win_c0 = min(max(own_c0 - pad_c, 0), s2_width - patch_size_s2)

            sub_lbl = label_05m[
                own_r0 * label_scale : own_r1 * label_scale,
                own_c0 * label_scale : own_c1 * label_scale,
            ]
            if not np.any(sub_lbl != MOROCCO_IGNORE_INDEX):
                continue
            tiles.append(
                _EvalTile(
                    block_idx=block_idx,
                    win_r0=win_r0,
                    win_c0=win_c0,
                    own_r0=own_r0,
                    own_c0=own_c0,
                    own_r1=own_r1,
                    own_c1=own_c1,
                )
            )
    return tiles


class MoroccoDataset(Dataset[MoroccoSample]):
    """Memory-mapped Morocco Sentinel-2 L2A time-series tree-crown segmentation dataset.

    Each block stores ``s2.npy`` ``(T, 10, H_s2, W_s2)`` at 10 m and ``label_05m.npy``
    ``(H_s2 * 20, W_s2 * 20)`` at 0.5 m (``-100`` outside ``bound.gpkg``, ``0`` background, ``1``
    tree crown). When ``target_gsd == 0.5``, native 0.5 m labels are returned directly; for any
    other ``target_gsd`` (e.g. ``1.5`` m), the 0.5 m label crop is resized with exact
    nearest-neighbor interpolation onto ``target_grid((patch_size_s2, patch_size_s2), input_gsd,
    target_gsd)``.

    Splits follow 5-fold stratified spatial CV over the 2017--2024 blocks; pre-2017 blocks
    (``fold == -1``) are restricted to ``train`` (controlled by ``include_pre_2017_in_train``).
    ``val`` and ``test`` evaluate the held-out ``fold`` with deterministic non-overlapping tiling.
    """

    splits: ClassVar[tuple[str, ...]] = MOROCCO_SPLITS
    classes: tuple[str, ...] = MOROCCO_CLASSES
    cmap: ListedColormap = MOROCCO_CMAP

    def __init__(
        self,
        root: Path | str = "data/Morocco-S2-TS",
        split: str = "train",
        *,
        fold: int = 0,
        num_classes: int = 2,
        include_pre_2017_in_train: bool = True,
        max_train_temporal_offset_days: int | None = None,
        patch_size_s2: int = 60,
        train_stride_s2: int = 30,
        max_train_crops_per_block: int | None = None,
        geosampling: bool = False,
        area_sampling_power: float = 0.5,
        train_samples_per_epoch: int = 512,
        input_gsd: float = 10.0,
        target_gsd: float = 1.5,
        d4_augment: bool = True,
        transforms: Callable[[MoroccoSample], MoroccoSample] | None = None,
    ) -> None:
        if split not in self.splits:
            raise ValueError(f"split must be one of {self.splits}, got {split!r}")
        if num_classes not in (2, 3):
            raise ValueError(f"num_classes must be 2 or 3, got {num_classes}")
        self.root = Path(root)
        self.split = split
        self.fold = fold
        self.num_classes = num_classes
        self.label_filename = "label_3class_05m.npy" if num_classes == 3 else "label_05m.npy"
        self.classes = MOROCCO_3CLASS_NAMES if num_classes == 3 else MOROCCO_CLASSES
        self.cmap = MOROCCO_3CLASS_CMAP if num_classes == 3 else MOROCCO_CMAP
        self.include_pre_2017_in_train = include_pre_2017_in_train
        self.max_train_temporal_offset_days = max_train_temporal_offset_days
        self.patch_size_s2 = patch_size_s2
        self.train_stride_s2 = train_stride_s2
        self.max_train_crops_per_block = max_train_crops_per_block
        self.geosampling = geosampling
        self.area_sampling_power = area_sampling_power
        self.train_samples_per_epoch = train_samples_per_epoch
        self.input_gsd = input_gsd
        self.target_gsd = target_gsd
        self.d4_augment = d4_augment and split == "train"
        self.transforms = transforms

        index_path = self.root / "dataset_index.json"
        if not index_path.exists():
            raise DatasetNotFoundError(self)
        index_data = json.loads(index_path.read_text())
        num_folds = int(index_data["num_folds"])
        if not 0 <= fold < num_folds:
            raise ValueError(f"fold must be in [0, {num_folds - 1}], got {fold}")

        self.label_gsd_m = float(index_data.get("label_gsd_m", 0.5))
        self.label_scale = round(input_gsd / self.label_gsd_m)
        self.target_size = target_grid((patch_size_s2, patch_size_s2), input_gsd, target_gsd)
        self.s2_mean: tuple[float, ...] = tuple(float(x) for x in index_data["s2_mean"])
        self.s2_std: tuple[float, ...] = tuple(float(x) for x in index_data["s2_std"])

        selected: list[dict[str, Any]] = []
        for block in index_data["blocks"]:
            bfold = int(block["fold"])
            if split == "train":
                if bfold == fold:
                    continue
                if bfold < 0 and not include_pre_2017_in_train:
                    continue
                if (
                    max_train_temporal_offset_days is not None
                    and abs(int(block.get("temporal_offset_days", 0)))
                    > max_train_temporal_offset_days
                ):
                    continue
                selected.append(block)
            elif bfold == fold:
                selected.append(block)

        if not selected:
            raise ValueError(f"No Morocco blocks matched split={split!r}, fold={fold}")

        self.blocks = selected
        self._dates: list[np.ndarray] = [
            np.asarray(
                [np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:8]}") for d in b["dates"]],
                dtype="datetime64[ns]",
            )
            for b in self.blocks
        ]
        self._target_doys: list[float] = [_parse_block_target_doy(b) for b in self.blocks]

        # Build either training crop slots / area-weighted geosampling or eval tiles.
        self._train_slots: list[int] = []
        self._block_probs: Tensor | None = None
        self._eval_tiles: list[_EvalTile] = []
        for idx, block in enumerate(self.blocks):
            s2_h, s2_w = int(block["s2_shape"][2]), int(block["s2_shape"][3])
            if s2_h < patch_size_s2 or s2_w < patch_size_s2:
                raise ValueError(
                    f"Block {block['bound_id']} S2 grid {(s2_h, s2_w)} is smaller than "
                    f"patch_size_s2={patch_size_s2}"
                )
            r0, c0, r1, c1 = (int(v) for v in block["bound_pixel_bbox_s2"])
            if split == "train":
                if not geosampling:
                    n_r = max(1, math.ceil((r1 - r0) / train_stride_s2))
                    n_c = max(1, math.ceil((c1 - c0) / train_stride_s2))
                    n_slots = n_r * n_c
                    if max_train_crops_per_block is not None:
                        n_slots = min(n_slots, max_train_crops_per_block)
                    self._train_slots.extend([idx] * n_slots)
            else:
                lbl_mmap = np.load(
                    self.root / block["bound_id"] / self.label_filename, mmap_mode="r"
                )
                self._eval_tiles.extend(
                    _build_eval_tiles(
                        idx,
                        s2_height=s2_h,
                        s2_width=s2_w,
                        bound_bbox_s2=(r0, c0, r1, c1),
                        patch_size_s2=patch_size_s2,
                        label_05m=lbl_mmap,
                        label_scale=self.label_scale,
                    )
                )

        if split == "train" and geosampling:
            weights = torch.tensor(
                [max(float(b["area_ha"]), 0.25) ** area_sampling_power for b in self.blocks],
                dtype=torch.float64,
            )
            self._block_probs = weights / weights.sum()

        self._cache_pid = -1
        self._s2_cache: dict[str, np.ndarray] = {}
        self._lbl_cache: dict[str, np.ndarray] = {}

    def _open_arrays(self, bound_id: str) -> tuple[np.ndarray, np.ndarray]:
        import os

        pid = os.getpid()
        if pid != self._cache_pid:
            self._s2_cache = {}
            self._lbl_cache = {}
            self._cache_pid = pid
        if bound_id not in self._s2_cache:
            block_dir = self.root / bound_id
            self._s2_cache[bound_id] = np.load(block_dir / "s2.npy", mmap_mode="r")
            self._lbl_cache[bound_id] = np.load(block_dir / self.label_filename, mmap_mode="r")
        return self._s2_cache[bound_id], self._lbl_cache[bound_id]

    def _sample_train_window(
        self, block: dict[str, Any], label_05m: np.ndarray
    ) -> tuple[int, int]:
        s2_h, s2_w = int(block["s2_shape"][2]), int(block["s2_shape"][3])
        r0, c0, r1, c1 = (int(v) for v in block["bound_pixel_bbox_s2"])
        p = self.patch_size_s2
        s = self.label_scale
        max_r = s2_h - p
        max_c = s2_w - p

        # Full-inclusion random shift along any axis where the annotated bound fits inside p.
        if self.geosampling:
            for _ in range(8):
                if (r1 - r0) <= p:
                    low_r = max(0, r1 - p)
                    high_r = min(max_r, r0)
                else:
                    anchor_r = int(torch.randint(r0, r1, (1,)).item())
                    low_r = max(0, anchor_r - p + 1)
                    high_r = min(max_r, anchor_r)
                if (c1 - c0) <= p:
                    low_c = max(0, c1 - p)
                    high_c = min(max_c, c0)
                else:
                    anchor_c = int(torch.randint(c0, c1, (1,)).item())
                    low_c = max(0, anchor_c - p + 1)
                    high_c = min(max_c, anchor_c)
                win_r0 = int(torch.randint(low_r, max(high_r, low_r) + 1, (1,)).item())
                win_c0 = int(torch.randint(low_c, max(high_c, low_c) + 1, (1,)).item())
                sub = label_05m[win_r0 * s : (win_r0 + p) * s, win_c0 * s : (win_c0 + p) * s]
                if np.any(sub != MOROCCO_IGNORE_INDEX):
                    return win_r0, win_c0

        for _ in range(8):
            # Pick a random pixel inside bound_pixel_bbox_s2 and place a patch covering it.
            anchor_r = int(torch.randint(r0, max(r1, r0 + 1), (1,)).item())
            anchor_c = int(torch.randint(c0, max(c1, c0 + 1), (1,)).item())
            low_r = max(0, anchor_r - p + 1)
            high_r = min(max_r, anchor_r)
            low_c = max(0, anchor_c - p + 1)
            high_c = min(max_c, anchor_c)
            win_r0 = int(torch.randint(low_r, high_r + 1, (1,)).item())
            win_c0 = int(torch.randint(low_c, high_c + 1, (1,)).item())
            sub = label_05m[win_r0 * s : (win_r0 + p) * s, win_c0 * s : (win_c0 + p) * s]
            if np.any(sub != MOROCCO_IGNORE_INDEX):
                return win_r0, win_c0

        # Deterministic fallback centered on bound_pixel_bbox_s2.
        center_r = (r0 + r1) // 2
        center_c = (c0 + c1) // 2
        return (
            min(max(center_r - p // 2, 0), max_r),
            min(max(center_c - p // 2, 0), max_c),
        )

    def _resize_target(self, target_05m: Tensor) -> Tensor:
        if tuple(target_05m.shape) == self.target_size:
            return target_05m.long()
        resized = F.interpolate(
            target_05m[None, None].float(),
            size=self.target_size,
            mode="nearest-exact",
        )
        return resized[0, 0].long()

    def __getitem__(self, index: int) -> MoroccoSample:
        p = self.patch_size_s2
        s = self.label_scale
        if self.split == "train":
            if self.geosampling and self._block_probs is not None:
                block_idx = int(torch.multinomial(self._block_probs, 1).item())
            else:
                block_idx = self._train_slots[index]
            block = self.blocks[block_idx]
            s2_arr, lbl_arr = self._open_arrays(block["bound_id"])
            win_r0, win_c0 = self._sample_train_window(block, lbl_arr)
            s2_crop = np.array(
                s2_arr[:, :, win_r0 : win_r0 + p, win_c0 : win_c0 + p],
                dtype=np.float32,
                copy=True,
            )
            lbl_crop = np.array(
                lbl_arr[win_r0 * s : (win_r0 + p) * s, win_c0 * s : (win_c0 + p) * s],
                dtype=np.int8,
                copy=True,
            )
        else:
            tile = self._eval_tiles[index]
            block_idx = tile.block_idx
            block = self.blocks[block_idx]
            s2_arr, lbl_arr = self._open_arrays(block["bound_id"])
            win_r0, win_c0 = tile.win_r0, tile.win_c0
            s2_crop = np.array(
                s2_arr[:, :, win_r0 : win_r0 + p, win_c0 : win_c0 + p],
                dtype=np.float32,
                copy=True,
            )
            # Mask pixels outside this tile's non-overlapping ownership box as ignore (-100).
            lbl_crop = np.full((p * s, p * s), MOROCCO_IGNORE_INDEX, dtype=np.int8)
            rel_r0 = (tile.own_r0 - win_r0) * s
            rel_r1 = (tile.own_r1 - win_r0) * s
            rel_c0 = (tile.own_c0 - win_c0) * s
            rel_c1 = (tile.own_c1 - win_c0) * s
            lbl_crop[rel_r0:rel_r1, rel_c0:rel_c1] = lbl_arr[
                tile.own_r0 * s : tile.own_r1 * s,
                tile.own_c0 * s : tile.own_c1 * s,
            ]

        s2_tensor = torch.from_numpy(s2_crop)
        target_tensor = self._resize_target(torch.from_numpy(lbl_crop))

        if self.d4_augment:
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                s2_tensor = torch.rot90(s2_tensor, k, dims=(-2, -1))
                target_tensor = torch.rot90(target_tensor, k, dims=(-2, -1))
            if bool(torch.randint(0, 2, (1,)).item()):
                s2_tensor = torch.flip(s2_tensor, dims=(-1,))
                target_tensor = torch.flip(target_tensor, dims=(-1,))

        sample = cast(
            MoroccoSample,
            {
                "s2": s2_tensor.contiguous(),
                "date_s2": self._dates[block_idx],
                "target": target_tensor.contiguous(),
                "target_doy": torch.tensor(self._target_doys[block_idx], dtype=torch.float32),
            },
        )
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample

    def __len__(self) -> int:
        if self.split == "train":
            return self.train_samples_per_epoch if self.geosampling else len(self._train_slots)
        return len(self._eval_tiles)

    def plot(
        self,
        sample: MoroccoSample,
        show_titles: bool = True,
        suptitle: str | None = None,
        time_index: int = 0,
    ) -> Figure:
        """Plot one Sentinel-2 frame, the target tree mask, and optional prediction."""
        has_pred = "prediction" in sample
        num_panels = 3 if has_pred else 2
        fig, axs = plt.subplots(1, num_panels, figsize=(num_panels * 4, 4))

        masked_cmap = self.cmap.with_extremes(bad="#666666")
        target_np = sample["target"].detach().cpu().numpy()
        target_masked = np.ma.masked_where(target_np == MOROCCO_IGNORE_INDEX, target_np)

        axs[0].imshow(s2_rgb(torch.nan_to_num(sample["s2"][time_index]).detach().cpu()))
        axs[1].imshow(target_masked, vmin=0, vmax=1, cmap=masked_cmap, interpolation="none")
        if has_pred:
            pred_np = sample["prediction"].detach().cpu().numpy()
            pred_masked = np.ma.masked_where(target_np == MOROCCO_IGNORE_INDEX, pred_np)
            axs[2].imshow(pred_masked, vmin=0, vmax=1, cmap=masked_cmap, interpolation="none")
        for ax in axs:
            ax.axis("off")
        if show_titles:
            axs[0].set_title("S2 RGB")
            axs[1].set_title("Morocco target")
            if has_pred:
                axs[2].set_title("Prediction")
        if suptitle is not None:
            fig.suptitle(suptitle)
        fig.tight_layout()
        return fig
