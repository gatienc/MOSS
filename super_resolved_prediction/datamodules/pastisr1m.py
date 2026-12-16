"""PASTIS-1m LightningDataModule."""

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

from super_resolved_prediction.datasets.pastisr1m import PASTISR1mDataset, PastisSample
from super_resolved_prediction.utils.dataset import (
    evenly_spaced_frame_cap,
    pad_time_series_collate,
    random_frame_cap,
)

# Official PASTIS patch-balanced per-channel statistics, averaged over training folds (1, 2, 3)
# from NORM_S2_patch.json. Bands: B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 (raw DN).
_PASTIS_S2_MEAN = (
    1186.7977295,
    1395.0417887,
    1446.3551839,
    1782.4999593,
    2741.7078451,
    3085.4806315,
    3229.0029297,
    3343.1284180,
    2425.9694824,
    1639.5092773,
)
_PASTIS_S2_STD = (
    1978.5172119,
    1918.4415690,
    1997.8236898,
    1904.6101888,
    1785.8568115,
    1796.9097900,
    1811.6055908,
    1793.2652588,
    1473.4158936,
    1310.1003825,
)


class PASTISR1mTransforms:
    """Transforms for PASTIS-1m Sentinel-2 samples.

    Normalizes Sentinel-2 with training-fold statistics, optionally caps the number of frames, and
    encodes acquisition dates as day deltas from a fixed ``reference_date``.
    """

    def __init__(
        self,
        train: bool = True,
        mean_s2: tuple[float, ...] | None = None,
        std_s2: tuple[float, ...] | None = None,
        train_frames: int | None = None,
        reference_date: str = "2018-09-01",
    ) -> None:
        self.train = train
        self.train_frames = train_frames
        self.reference_date = pd.Timestamp(reference_date)
        self.mean_s2 = mean_s2 if mean_s2 is not None else _PASTIS_S2_MEAN
        self.std_s2 = std_s2 if std_s2 is not None else _PASTIS_S2_STD

    def _compute_temporal_embedding(self, dates: np.ndarray) -> Tensor:
        """Compute days-since-reference from acquisition dates (fixed reference date)."""
        deltas = (pd.DatetimeIndex(dates) - self.reference_date).days.values.astype(np.float32)
        return torch.from_numpy(deltas)

    def __call__(self, sample: PastisSample) -> PastisSample:
        s2 = sample["s2"]
        dates = sample["date_s2"]
        if self.train_frames is not None:
            frame_cap = random_frame_cap if self.train else evenly_spaced_frame_cap
            s2, dates = frame_cap(s2, dates, self.train_frames)

        mean_t = s2.new_tensor(self.mean_s2).view(1, -1, 1, 1)
        std_t = s2.new_tensor(self.std_s2).view(1, -1, 1, 1)
        s2 = (s2 - mean_t) / std_t

        result: dict[str, Any] = {
            "s2": s2,
            "temporal_enc_s2": self._compute_temporal_embedding(dates),
            "target": sample["target"],
        }
        return cast(PastisSample, result)


class PASTISR1mDataModule(LightningDataModule):
    """LightningDataModule for PASTIS-1m (folds 1-3 train, 4 val, 5 test)."""

    flops_frames = 16  # dates of the FLOP count, so model costs compare across runs

    data_train: Dataset[PastisSample] | None
    data_val: Dataset[PastisSample] | None
    data_test: Dataset[PastisSample] | None
    batch_size_per_device: int
    eval_batch_size_per_device: int
    test_batch_size_per_device: int

    def __init__(
        self,
        data_dir: str = "data",
        train_folds: tuple[int, ...] = (1, 2, 3),
        val_folds: tuple[int, ...] = (4,),
        test_folds: tuple[int, ...] = (5,),
        batch_size: int = 8,
        eval_batch_size: int | None = None,
        test_batch_size: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        train_transforms: Callable[[PastisSample], PastisSample] | None = None,
        eval_transforms: Callable[[PastisSample], PastisSample] | None = None,
        train_frames: int | None = None,
        reference_date: str = "2018-09-01",
        input_gsd: float = 10.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        assert train_frames is None or train_frames > 0, (
            f"train_frames must be positive, got {train_frames}"
        )
        self._data_dir = data_dir
        self._train_folds = train_folds
        self._val_folds = val_folds
        self._test_folds = test_folds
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
        self._train_frames = train_frames
        self._reference_date = reference_date
        self._input_gsd = input_gsd

        self.data_train = None
        self.data_val = None
        self.data_test = None
        self.batch_size_per_device = batch_size
        self.eval_batch_size_per_device = self._eval_batch_size
        self.test_batch_size_per_device = self._test_batch_size

    @property
    def input_gsd(self) -> float:
        """Ground sample distance of the Sentinel-2 inputs, in meters per pixel."""
        return self._input_gsd

    def setup(self, stage: str | None = None) -> None:
        root = Path(self._data_dir)
        if stage in (None, "fit") and self.data_train is None:
            train_transforms = self._train_transforms or PASTISR1mTransforms(
                train=True,
                train_frames=self._train_frames,
                reference_date=self._reference_date,
            )
            self.data_train = PASTISR1mDataset(
                root=root, folds=list(self._train_folds), transforms=train_transforms
            )
        if stage in (None, "fit", "validate") and self.data_val is None:
            val_transforms = self._eval_transforms or PASTISR1mTransforms(
                train=False,
                train_frames=self._train_frames,
                reference_date=self._reference_date,
            )
            self.data_val = PASTISR1mDataset(
                root=root, folds=list(self._val_folds), transforms=val_transforms
            )
        if stage in (None, "test") and self.data_test is None:
            test_transforms = self._eval_transforms or PASTISR1mTransforms(
                train=False,
                reference_date=self._reference_date,
            )
            self.data_test = PASTISR1mDataset(
                root=root, folds=list(self._test_folds), transforms=test_transforms
            )

    def _dataloader(
        self,
        dataset: Dataset[PastisSample] | None,
        batch_size: int,
        shuffle: bool,
        pad_t: int | None = None,
    ) -> DataLoader[PastisSample]:
        assert dataset is not None, "setup() must be called first"
        workers = self._num_workers > 0
        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers and workers,
            prefetch_factor=self._prefetch_factor if workers else None,
            shuffle=shuffle,
            collate_fn=partial(pad_time_series_collate, pad_t=pad_t),
        )

    def train_dataloader(self) -> DataLoader[PastisSample]:
        return self._dataloader(
            self.data_train, self.batch_size_per_device, shuffle=True, pad_t=self._train_frames
        )

    def val_dataloader(self) -> DataLoader[PastisSample]:
        return self._dataloader(
            self.data_val,
            self.eval_batch_size_per_device,
            shuffle=False,
            pad_t=self._train_frames,
        )

    def test_dataloader(self) -> DataLoader[PastisSample]:
        return self._dataloader(self.data_test, self.test_batch_size_per_device, shuffle=False)
