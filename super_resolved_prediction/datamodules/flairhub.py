"""FLAIR-HUB LightningDataModule."""

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader

from super_resolved_prediction.datasets.flairhub import FLAIRHUB, FlairSample
from super_resolved_prediction.utils.dataset import (
    evenly_spaced_frame_cap,
    pad_time_series_collate,
    random_frame_cap,
)

# Sentinel-2 Level-2A reflectance is encoded as UInt16 in [0, 10000]; dividing by 10000 gives [0, 1].
_PAPER_MEAN_S2: tuple[float, ...] = (0.0,) * 10
_PAPER_STD_S2: tuple[float, ...] = (10000.0,) * 10


class FLAIRHUBTransforms:
    """Transforms for FLAIR-HUB Sentinel-2 land-cover samples.

    No spatial augmentation, matching the released FLAIR-HUB baseline (``use_augmentation:
    False``).
    """

    def __init__(
        self,
        train: bool = True,
        mean_s2: tuple[float, ...] | None = None,
        std_s2: tuple[float, ...] | None = None,
        train_frames: int | None = None,
        reference_date: str = "01-01",
    ) -> None:
        self.train = train
        self.train_frames = train_frames
        self.reference_date = reference_date
        self.mean_s2 = mean_s2 if mean_s2 is not None else _PAPER_MEAN_S2
        self.std_s2 = std_s2 if std_s2 is not None else _PAPER_STD_S2

    def _compute_temporal_embedding(self, dates: np.ndarray) -> Tensor:
        """Convert acquisition dates to per-year day offsets relative to ``reference_date``."""
        ref_month, ref_day = map(int, self.reference_date.split("-"))
        offsets = []
        for d in dates:
            if pd.isna(d):
                offsets.append(0.0)
            else:
                d_ts = pd.Timestamp(d)
                ref = pd.Timestamp(d_ts.year, ref_month, ref_day)
                offsets.append((d_ts - ref).days)
        return torch.tensor(offsets, dtype=torch.float32)

    def __call__(self, sample: FlairSample) -> FlairSample:
        target = sample["target"]
        if target.dim() == 3 and target.shape[0] == 1:
            target = target.squeeze(0)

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
            "target": target,
        }
        return cast(FlairSample, result)


class FLAIRHUBDataModule(LightningDataModule):
    """LightningDataModule for FLAIR-HUB land cover (Sentinel-2 time series)."""

    flops_frames = 32  # dates of the FLOP count, so model costs compare across runs

    data_train: FLAIRHUB | None
    data_val: FLAIRHUB | None
    data_test: FLAIRHUB | None
    batch_size_per_device: int
    eval_batch_size_per_device: int
    test_batch_size_per_device: int

    def __init__(
        self,
        data_dir: str = "data",
        split_column: str | None = "split_1",
        batch_size: int = 8,
        eval_batch_size: int | None = None,
        test_batch_size: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        download: bool = False,
        domain_years: dict[str, list[str]] | None = None,
        train_transforms: Callable[[FlairSample], FlairSample] | None = None,
        eval_transforms: Callable[[FlairSample], FlairSample] | None = None,
        train_frames: int | None = None,
        reference_date: str = "01-01",
        input_gsd: float = 10.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        assert train_frames is None or train_frames > 0, (
            f"train_frames must be positive, got {train_frames}"
        )
        self._data_dir = data_dir
        self._split_column = split_column
        self._batch_size = batch_size
        # The test keeps every date (up to 146), so eval batches default to half the train batch.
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
        self._download = download
        self._domain_years = domain_years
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

    def prepare_data(self) -> None:
        if self._download:
            FLAIRHUB(
                root=Path(self._data_dir),
                split="train",
                split_column=self._split_column,
                download=True,
                domain_years=self._domain_years,
            )

    def setup(self, stage: str | None = None) -> None:
        if self.trainer is not None:
            if stage in (None, "fit") and self._batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self._batch_size}) is not divisible by "
                    f"the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = max(1, self._batch_size // self.trainer.world_size)
            self.eval_batch_size_per_device = max(
                1, self._eval_batch_size // self.trainer.world_size
            )
            self.test_batch_size_per_device = max(
                1, self._test_batch_size // self.trainer.world_size
            )

        def make(split: str, transforms: Callable[[FlairSample], FlairSample]) -> FLAIRHUB:
            return FLAIRHUB(
                root=Path(self._data_dir),
                split=split,
                split_column=self._split_column,
                transforms=transforms,
                download=self._download,
                domain_years=self._domain_years,
            )

        if stage in (None, "fit") and self.data_train is None:
            self.data_train = make(
                "train",
                self._train_transforms
                or FLAIRHUBTransforms(
                    train=True,
                    train_frames=self._train_frames,
                    reference_date=self._reference_date,
                ),
            )
        if stage in (None, "fit", "validate") and self.data_val is None:
            self.data_val = make(
                "val",
                self._eval_transforms
                or FLAIRHUBTransforms(
                    train=False,
                    train_frames=self._train_frames,
                    reference_date=self._reference_date,
                ),
            )
        # Test keeps every frame: only validation keeps the training frame budget.
        if stage in (None, "test") and self.data_test is None:
            self.data_test = make(
                "test",
                self._eval_transforms
                or FLAIRHUBTransforms(train=False, reference_date=self._reference_date),
            )

    def _dataloader(
        self,
        dataset: FLAIRHUB | None,
        batch_size: int,
        shuffle: bool,
        collate_fn: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]],
    ) -> DataLoader[FlairSample]:
        assert dataset is not None, "setup() must be called first"
        workers = self._num_workers > 0
        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers and workers,
            prefetch_factor=self._prefetch_factor if workers else None,
            # Workers forked from a process that already holds ROCm state abort with HSA "Memory
            # critical error ... Memory in use" (a mid-epoch resume first forks the validation
            # workers after training): start them from a clean forkserver process instead.
            multiprocessing_context="forkserver" if workers else None,
            shuffle=shuffle,
            collate_fn=collate_fn,
        )

    def train_dataloader(self) -> DataLoader[FlairSample]:
        return self._dataloader(
            self.data_train,
            self.batch_size_per_device,
            True,
            partial(pad_time_series_collate, pad_t=self._train_frames),
        )

    def val_dataloader(self) -> DataLoader[FlairSample]:
        return self._dataloader(
            self.data_val,
            self.eval_batch_size_per_device,
            False,
            partial(pad_time_series_collate, pad_t=self._train_frames),
        )

    def test_dataloader(self) -> DataLoader[FlairSample]:
        return self._dataloader(
            self.data_test, self.test_batch_size_per_device, False, pad_time_series_collate
        )
