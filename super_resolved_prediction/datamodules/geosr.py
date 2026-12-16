"""LightningDataModule for the packed GeoSR-Bench-TS task datasets."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from super_resolved_prediction.datasets.geosr import GeoSRDataset, GeoSRSample
from super_resolved_prediction.utils.dataset import (
    evenly_spaced_frame_cap,
    pad_time_series_collate,
    random_frame_cap,
)

# Patch-balanced statistics computed on raw L2A DN values from each packed task's complete train
# split. The 10-band order is B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12.
GEOSR_S2_MEAN: dict[str, tuple[float, ...]] = {
    "chesapeake_rsc": (
        1116.2060670,
        1225.7743711,
        1171.5028301,
        1554.4417043,
        2441.7295187,
        2790.1711198,
        2915.9056925,
        2997.2251216,
        2168.6952607,
        1468.8491602,
    ),
    "road_detection": (
        1323.6657615,
        1501.1071623,
        1541.7284302,
        1911.9654727,
        2493.3466247,
        2726.5476857,
        2809.4926520,
        2917.7433264,
        2728.2988113,
        2041.8561969,
    ),
    "us_buildings": (
        1247.9205520,
        1439.0509468,
        1440.6000515,
        1825.0649058,
        2723.0951856,
        3050.8754880,
        3164.1979187,
        3213.8807760,
        2199.7661179,
        1558.7851926,
    ),
    "vermont_lc": (
        1398.4241183,
        1498.4269884,
        1377.5093933,
        1749.7564612,
        2637.6203104,
        2935.9654892,
        3060.4156494,
        3079.6099090,
        1864.8728952,
        1270.3865901,
    ),
}
GEOSR_S2_STD: dict[str, tuple[float, ...]] = {
    "chesapeake_rsc": (
        1696.8500018,
        1575.6533837,
        1556.6311588,
        1581.3202031,
        1461.9843353,
        1486.2903230,
        1490.9259000,
        1442.2487008,
        1090.5798853,
        1063.1412996,
    ),
    "road_detection": (
        1596.4946733,
        1492.4305597,
        1477.3779293,
        1508.3124539,
        1356.4128399,
        1323.5841782,
        1331.1579091,
        1286.2212976,
        1094.6779632,
        1024.7786431,
    ),
    "us_buildings": (
        1602.2743533,
        1532.3181941,
        1575.1277763,
        1499.5894471,
        1293.6079273,
        1264.3544041,
        1337.9127796,
        1213.0052225,
        874.2818463,
        820.1424652,
    ),
    "vermont_lc": (
        1988.9159864,
        1882.9986535,
        1896.1480664,
        1865.5168108,
        1688.7078571,
        1673.2003279,
        1751.3333370,
        1630.4101894,
        1173.7781733,
        1111.2290543,
    ),
}


class GeoSRTransforms:
    """Prepare GeoSR temporal S2 samples for UTAE.

    GeoSR temporal frames are Sentinel-2 L2A digital numbers. Train-split, task-specific per-band
    z-score statistics normalize them; all-zero temporal padding/placeholder frames are restored
    after normalization so UTAE's ``pad_value=0`` frame masking remains valid. The absolute day-of-
    year embedding preserves the seasonal phase across the task's geographically and temporally
    diverse source samples.
    """

    def __init__(
        self,
        train: bool,
        s2_mean: tuple[float, ...],
        s2_std: tuple[float, ...],
        train_frames: int | None = None,
    ) -> None:
        self.train = train
        # Training keeps a random, chronologically ordered subset of ``train_frames`` dates,
        # evaluation ``train_frames`` evenly spaced dates (shorter series keep every date);
        # ``None`` keeps every date.
        self.train_frames = train_frames
        self.s2_mean = s2_mean
        self.s2_std = s2_std

    @staticmethod
    def _temporal_embedding(dates: np.ndarray) -> Tensor:
        """Encode dates as absolute day-of-year values (1--366)."""
        return torch.from_numpy(pd.DatetimeIndex(dates).day_of_year.values.astype(np.float32))

    def __call__(self, sample: GeoSRSample) -> GeoSRSample:
        result: dict[str, Any] = dict(sample)
        s2 = result["s2"]
        dates = result["date_s2"]

        if self.train_frames is not None:
            frame_cap = random_frame_cap if self.train else evenly_spaced_frame_cap
            s2, dates = frame_cap(s2, dates, self.train_frames)

        placeholder = (s2 == 0).flatten(1).all(dim=1)
        s2 = torch.nan_to_num(s2)
        mean = s2.new_tensor(self.s2_mean).view(1, -1, 1, 1)
        std = s2.new_tensor(self.s2_std).view(1, -1, 1, 1)
        s2 = (s2 - mean) / std
        s2[placeholder] = 0.0

        result["s2"] = s2
        result["temporal_enc_s2"] = self._temporal_embedding(dates)
        result.pop("date_s2")
        return cast(GeoSRSample, result)


class GeoSRDataModule(LightningDataModule):
    """DataModule shared by the four packed GeoSR-Bench-TS segmentation tasks."""

    flops_frames = 40  # dates of the FLOP count, so model costs compare across runs

    data_train: GeoSRDataset | None
    data_val: GeoSRDataset | None
    data_test: GeoSRDataset | None
    batch_size_per_device: int
    eval_batch_size_per_device: int
    test_batch_size_per_device: int

    def __init__(
        self,
        data_dir: str,
        dataset_name: str,
        batch_size: int = 8,
        eval_batch_size: int | None = None,
        test_batch_size: int | None = None,
        num_workers: int = 8,
        pin_memory: bool = True,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        train_transforms: Callable[[GeoSRSample], GeoSRSample] | None = None,
        eval_transforms: Callable[[GeoSRSample], GeoSRSample] | None = None,
        train_frames: int | None = 16,
        input_gsd: float = 10.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        task_key = dataset_name.removeprefix("geosr_")
        if task_key not in GEOSR_S2_MEAN:
            raise ValueError(
                f"No built-in GeoSR normalization statistics for dataset_name={dataset_name!r}; "
                f"choose one of {[f'geosr_{key}' for key in GEOSR_S2_MEAN]}."
            )

        self._task_key = task_key
        self._data_dir = data_dir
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
        self._train_transforms = train_transforms
        self._eval_transforms = eval_transforms
        if train_frames is not None and train_frames <= 0:
            raise ValueError(f"train_frames must be positive, got {train_frames}")
        # Training keeps a random subset of ``train_frames`` dates per series and validation
        # ``train_frames`` evenly spaced dates (None: every date); test keeps every date.
        self._train_frames = train_frames
        self._s2_mean = GEOSR_S2_MEAN[task_key]
        self._s2_std = GEOSR_S2_STD[task_key]
        self._input_gsd = input_gsd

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

    def setup(self, stage: str | None = None) -> None:
        root = Path(self._data_dir)
        if stage in (None, "fit") and self.data_train is None:
            train_transforms = self._train_transforms or GeoSRTransforms(
                train=True,
                s2_mean=self._s2_mean,
                s2_std=self._s2_std,
                train_frames=self._train_frames,
            )
            self.data_train = GeoSRDataset(
                task=self._task_key, root=root, split="train", transforms=train_transforms
            )
        if stage in (None, "fit", "validate") and self.data_val is None:
            val_transforms = self._eval_transforms or GeoSRTransforms(
                train=False,
                s2_mean=self._s2_mean,
                s2_std=self._s2_std,
                train_frames=self._train_frames,
            )
            self.data_val = GeoSRDataset(
                task=self._task_key, root=root, split="val", transforms=val_transforms
            )
        if stage in (None, "test") and self.data_test is None:
            test_transforms = self._eval_transforms or GeoSRTransforms(
                train=False,
                s2_mean=self._s2_mean,
                s2_std=self._s2_std,
            )
            self.data_test = GeoSRDataset(
                task=self._task_key, root=root, split="test", transforms=test_transforms
            )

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
        return self._dataloader(
            self.data_train, self.batch_size_per_device, shuffle=True, pad_t=self._train_frames
        )

    def val_dataloader(self) -> DataLoader[Any]:
        assert self.data_val is not None, "setup() must be called first"
        return self._dataloader(
            self.data_val, self.eval_batch_size_per_device, shuffle=False, pad_t=self._train_frames
        )

    def test_dataloader(self) -> DataLoader[Any]:
        assert self.data_test is not None, "setup() must be called first"
        return self._dataloader(self.data_test, self.test_batch_size_per_device, shuffle=False)
