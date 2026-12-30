"""LightningDataModule for the Morocco Sentinel-2 time-series tree-crown dataset."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch
from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from super_resolved_prediction.datasets.morocco import MoroccoDataset, MoroccoSample
from super_resolved_prediction.utils.dataset import (
    evenly_spaced_frame_cap,
    pad_time_series_collate,
    random_frame_cap,
)

# Open-Canopy-TS train-split raw L2A DN statistics (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12).
# Used by default when fine-tuning from an Open-Canopy pretrained MOSS encoder so the encoder
# receives inputs on the same normalized scale it was pretrained with.
OPEN_CANOPY_S2_MEAN: tuple[float, ...] = (
    1146.7965,
    1348.4568,
    1268.2459,
    1769.8273,
    2911.6063,
    3320.5532,
    3419.2928,
    3531.4883,
    2515.6038,
    1652.9599,
)
OPEN_CANOPY_S2_STD: tuple[float, ...] = (
    1742.2555,
    1574.6083,
    1561.2342,
    1548.9231,
    1365.4801,
    1378.4456,
    1395.1160,
    1336.6786,
    1081.4155,
    1035.2343,
)

NormStatsSource = Literal["open_canopy", "morocco"]


class MoroccoTransforms:
    """Frame cap, z-score normalization, and day-of-year temporal encoding for Morocco S2."""

    def __init__(
        self,
        *,
        train: bool,
        s2_mean: tuple[float, ...],
        s2_std: tuple[float, ...],
        train_frames: int | None = 16,
        train_frame_range: tuple[int, int] | None = None,
        spectral_aug: bool = False,
        drop_cloudy_frames: bool = False,
        cloud_b02_threshold: float = 2500.0,
        target_doy_jitter_days: float = 0.0,
    ) -> None:
        self.train = train
        self.s2_mean = s2_mean
        self.s2_std = s2_std
        self.train_frames = train_frames
        self.train_frame_range = train_frame_range
        self.spectral_aug = spectral_aug and train
        self.drop_cloudy_frames = drop_cloudy_frames
        self.cloud_b02_threshold = cloud_b02_threshold
        self.target_doy_jitter_days = float(target_doy_jitter_days) if train else 0.0

    @staticmethod
    def _temporal_embedding(dates: np.ndarray) -> Tensor:
        """Encode dates as absolute day-of-year values (1--366)."""
        return torch.from_numpy(pd.DatetimeIndex(dates).day_of_year.values.astype(np.float32))

    def __call__(self, sample: MoroccoSample) -> MoroccoSample:
        result: dict[str, Any] = dict(sample)
        s2 = result["s2"]
        dates = result.pop("date_s2")

        if self.drop_cloudy_frames and s2.shape[0] > 8:
            b02_med = torch.nanmedian(s2[:, 0].flatten(1), dim=1).values
            clear_mask = b02_med <= self.cloud_b02_threshold
            if int(clear_mask.sum().item()) >= 8:
                s2 = s2[clear_mask]
                dates = dates[clear_mask.cpu().numpy()]

        if self.train and self.train_frame_range is not None:
            lo, hi = int(self.train_frame_range[0]), int(self.train_frame_range[1])
            cap = int(torch.randint(lo, max(hi, lo) + 1, (1,)).item())
            s2, dates = random_frame_cap(s2, dates, cap)
        elif self.train_frames is not None:
            frame_cap = random_frame_cap if self.train else evenly_spaced_frame_cap
            s2, dates = frame_cap(s2, dates, self.train_frames)

        placeholder = (s2 == 0).flatten(1).all(dim=1)
        if self.spectral_aug:
            # Physically plausible illumination/atmosphere gain + mild per-band reflectance jitter
            g_global = torch.empty((1, 1, 1, 1), dtype=s2.dtype).uniform_(0.90, 1.10)
            g_band = torch.empty((1, s2.shape[1], 1, 1), dtype=s2.dtype).uniform_(0.96, 1.04)
            s2 = s2 * (g_global * g_band)

        mean = s2.new_tensor(self.s2_mean).view(1, -1, 1, 1)
        std = s2.new_tensor(self.s2_std).view(1, -1, 1, 1)
        s2 = (s2 - mean) / std
        s2 = torch.nan_to_num(s2, nan=0.0)
        if self.spectral_aug:
            s2 = s2 + torch.randn_like(s2) * 0.02
        s2[placeholder] = 0.0

        result["s2"] = s2
        result["temporal_enc_s2"] = self._temporal_embedding(dates)
        if self.target_doy_jitter_days > 0.0 and "target_doy" in result:
            delta = float(
                torch.empty((), dtype=torch.float32)
                .uniform_(-self.target_doy_jitter_days, self.target_doy_jitter_days)
                .item()
            )
            doy = (float(result["target_doy"].item()) - 1.0 + delta) % 365.25 + 1.0
            result["target_doy"] = result["target_doy"].new_tensor(doy)
        return cast(MoroccoSample, result)


class MoroccoDataModule(LightningDataModule):
    """5-fold stratified spatial CV DataModule for Morocco tree-crown segmentation.

    Training runs on the four non-held-out 2017--2024 folds plus (by default) the pre-2017 blocks;
    validation and test evaluate the held-out 2017--2024 ``fold`` with deterministic tiling.
    """

    flops_frames = 16  # matches Open-Canopy's 16-frame budget

    data_train: MoroccoDataset | None
    data_val: MoroccoDataset | None
    data_test: MoroccoDataset | None
    batch_size_per_device: int
    eval_batch_size_per_device: int
    test_batch_size_per_device: int

    def __init__(
        self,
        data_dir: str = "data/Morocco-S2-TS",
        dataset_name: str = "morocco",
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
        norm_stats: NormStatsSource = "open_canopy",
        batch_size: int = 16,
        eval_batch_size: int | None = None,
        test_batch_size: int | None = None,
        num_workers: int = 8,
        pin_memory: bool = True,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        train_frames: int | None = 16,
        train_frame_range: tuple[int, int] | None = None,
        spectral_aug: bool = False,
        drop_cloudy_frames: bool = False,
        target_doy_jitter_days: float = 0.0,
        train_transforms: Callable[[MoroccoSample], MoroccoSample] | None = None,
        eval_transforms: Callable[[MoroccoSample], MoroccoSample] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        if train_frames is not None and train_frames <= 0:
            raise ValueError(f"train_frames must be positive, got {train_frames}")
        if norm_stats not in ("open_canopy", "morocco"):
            raise ValueError(f"norm_stats must be 'open_canopy' or 'morocco', got {norm_stats!r}")

        self._data_dir = data_dir
        self._fold = fold
        self._num_classes = num_classes
        self._include_pre_2017_in_train = include_pre_2017_in_train
        self._max_train_temporal_offset_days = max_train_temporal_offset_days
        self._patch_size_s2 = patch_size_s2
        self._train_stride_s2 = train_stride_s2
        self._max_train_crops_per_block = max_train_crops_per_block
        self._geosampling = geosampling
        self._area_sampling_power = area_sampling_power
        self._train_samples_per_epoch = train_samples_per_epoch
        self._input_gsd = input_gsd
        self._target_gsd = target_gsd
        self._d4_augment = d4_augment
        self._norm_stats: NormStatsSource = norm_stats
        self._batch_size = batch_size
        self._eval_batch_size = (
            eval_batch_size if eval_batch_size is not None else max(1, batch_size // 2)
        )
        self._test_batch_size = (
            test_batch_size if test_batch_size is not None else self._eval_batch_size
        )
        self._num_workers = num_workers
        self._pin_memory = pin_memory
        self._persistent_workers = persistent_workers
        self._prefetch_factor = prefetch_factor
        self._train_frames = train_frames
        self._train_frame_range = train_frame_range
        self._spectral_aug = spectral_aug
        self._drop_cloudy_frames = drop_cloudy_frames
        self._target_doy_jitter_days = target_doy_jitter_days
        self._train_transforms = train_transforms
        self._eval_transforms = eval_transforms

        self.data_train = None
        self.data_val = None
        self.data_test = None
        self.batch_size_per_device = batch_size
        self.eval_batch_size_per_device = self._eval_batch_size
        self.test_batch_size_per_device = self._test_batch_size

    @property
    def input_gsd(self) -> float:
        """Ground sampling distance of the S2 input, in metres per pixel."""
        return self._input_gsd

    def _resolve_stats(self, ds: MoroccoDataset) -> tuple[tuple[float, ...], tuple[float, ...]]:
        if self._norm_stats == "morocco":
            return ds.s2_mean, ds.s2_std
        return OPEN_CANOPY_S2_MEAN, OPEN_CANOPY_S2_STD

    def _make_dataset(self, split: str) -> MoroccoDataset:
        return MoroccoDataset(
            root=Path(self._data_dir),
            split=split,
            fold=self._fold,
            num_classes=self._num_classes,
            include_pre_2017_in_train=self._include_pre_2017_in_train,
            max_train_temporal_offset_days=self._max_train_temporal_offset_days,
            patch_size_s2=self._patch_size_s2,
            train_stride_s2=self._train_stride_s2,
            max_train_crops_per_block=self._max_train_crops_per_block,
            geosampling=self._geosampling,
            area_sampling_power=self._area_sampling_power,
            train_samples_per_epoch=self._train_samples_per_epoch,
            input_gsd=self._input_gsd,
            target_gsd=self._target_gsd,
            d4_augment=self._d4_augment if split == "train" else False,
        )

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit") and self.data_train is None:
            ds = self._make_dataset("train")
            mean, std = self._resolve_stats(ds)
            ds.transforms = self._train_transforms or MoroccoTransforms(
                train=True,
                s2_mean=mean,
                s2_std=std,
                train_frames=self._train_frames,
                train_frame_range=self._train_frame_range,
                spectral_aug=self._spectral_aug,
                drop_cloudy_frames=self._drop_cloudy_frames,
                target_doy_jitter_days=self._target_doy_jitter_days,
            )
            self.data_train = ds
        if stage in (None, "fit", "validate") and self.data_val is None:
            ds = self._make_dataset("val")
            mean, std = self._resolve_stats(ds)
            ds.transforms = self._eval_transforms or MoroccoTransforms(
                train=False,
                s2_mean=mean,
                s2_std=std,
                train_frames=self._train_frames,
                drop_cloudy_frames=self._drop_cloudy_frames,
            )
            self.data_val = ds
        if stage in (None, "test") and self.data_test is None:
            ds = self._make_dataset("test")
            mean, std = self._resolve_stats(ds)
            ds.transforms = self._eval_transforms or MoroccoTransforms(
                train=False,
                s2_mean=mean,
                s2_std=std,
                train_frames=None,
                drop_cloudy_frames=self._drop_cloudy_frames,
            )
            self.data_test = ds

    def _dataloader(
        self, dataset: Dataset[Any], batch_size: int, shuffle: bool, pad_t: int | None = None
    ) -> DataLoader[Any]:
        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers if self._num_workers > 0 else False,
            prefetch_factor=self._prefetch_factor if self._num_workers > 0 else None,
            shuffle=shuffle,
            collate_fn=partial(pad_time_series_collate, pad_t=pad_t),
        )

    def train_dataloader(self) -> DataLoader[Any]:
        assert self.data_train is not None, "setup() must be called first"
        pad_t = int(self._train_frame_range[1]) if self._train_frame_range is not None else self._train_frames
        return self._dataloader(
            self.data_train, self.batch_size_per_device, shuffle=True, pad_t=pad_t
        )

    def val_dataloader(self) -> DataLoader[Any]:
        assert self.data_val is not None, "setup() must be called first"
        return self._dataloader(
            self.data_val, self.eval_batch_size_per_device, shuffle=False, pad_t=self._train_frames
        )

    def test_dataloader(self) -> DataLoader[Any]:
        assert self.data_test is not None, "setup() must be called first"
        return self._dataloader(self.data_test, self.test_batch_size_per_device, shuffle=False)
