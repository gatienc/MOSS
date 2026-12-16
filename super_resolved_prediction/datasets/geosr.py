"""GeoSR-Bench-TS packed-Parquet Sentinel-2 segmentation datasets."""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NotRequired, cast

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import rasterio
import torch
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from torch import Tensor
from torch.utils.data import Dataset

from super_resolved_prediction.utils.dataset import BaseSample, DatasetNotFoundError
from super_resolved_prediction.utils.logged_viz.visualization import s2_rgb

GEOSR_SPLITS = ("train", "val", "test")
GEOSR_S2_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
BINARY_CMAP = ListedColormap(("#000000", "#ffffff"))


@dataclass(frozen=True)
class GeoSRTaskSpec:
    """Immutable geometry and label contract for one GeoSR-Bench-TS segmentation task.

    Every label and S2 grid covers the same outer footprint. Consequently, non-integral LR/HR
    operations use exact pixel-area overlap on those equal footprints.
    """

    name: str
    directory_name: str
    input_size: tuple[int, int]
    target_size: tuple[int, int]
    input_gsd: float
    target_gsd: float
    classes: tuple[str, ...]
    cmap: ListedColormap
    label_offset: int = 0

    @property
    def num_classes(self) -> int:
        return len(self.classes)


GEOSR_TASK_SPECS: dict[str, GeoSRTaskSpec] = {
    "chesapeake_rsc": GeoSRTaskSpec(
        name="ChesapeakeRSC",
        directory_name="ChesapeakeRSC",
        input_size=(51, 51),
        target_size=(512, 512),
        input_gsd=512 / 51,
        target_gsd=1.0,
        # Source labels on every split are 1-12 (class 0 background and 13 APG never occur);
        # shifting by -1 yields 12 contiguous scored classes 0-11 with no ignore index.
        classes=(
            "water",
            "emergent wetlands",
            "tree canopy",
            "scrub/shrub",
            "low vegetation",
            "barren",
            "impervious structures",
            "other impervious",
            "impervious roads",
            "tree canopy over structures",
            "tree canopy over other impervious",
            "tree canopy over impervious roads",
        ),
        cmap=ListedColormap(
            (
                "#1f78b4",
                "#33a6b8",
                "#006d2c",
                "#66a61e",
                "#b2df8a",
                "#d9b382",
                "#e31a1c",
                "#969696",
                "#4d4d4d",
                "#7b3294",
                "#c2a5cf",
                "#fb6a4a",
            )
        ),
        label_offset=-1,
    ),
    "road_detection": GeoSRTaskSpec(
        name="RoadDetection",
        directory_name="RoadDetection",
        input_size=(60, 60),
        target_size=(1000, 1000),
        input_gsd=10.0,
        target_gsd=0.6,
        classes=("background", "road"),
        cmap=BINARY_CMAP,
    ),
    "us_buildings": GeoSRTaskSpec(
        name="USBuildings",
        directory_name="USBuildings",
        input_size=(60, 60),
        target_size=(1000, 1000),
        input_gsd=10.0,
        target_gsd=0.6,
        classes=("background", "building"),
        cmap=BINARY_CMAP,
    ),
    "vermont_lc": GeoSRTaskSpec(
        name="VermontLC",
        directory_name="VermontLC",
        input_size=(60, 60),
        target_size=(1200, 1200),
        input_gsd=10.0,
        target_gsd=0.5,
        # Label 0 is the no-data background (black NAIP), 1-8 the UVM land-cover classes.
        classes=(
            "background",
            "tree canopy",
            "grass/shrub",
            "bare soil",
            "water",
            "buildings",
            "roads",
            "other paved",
            "railroads",
        ),
        cmap=ListedColormap(
            (
                "#000000",
                "#228b22",
                "#9acd32",
                "#d2b48c",
                "#1f78b4",
                "#e31a1c",
                "#6b6b6b",
                "#b15928",
                "#ff7f00",
            )
        ),
    ),
}


class GeoSRSample(BaseSample):
    """Temporal Sentinel-2 sample with a high-resolution GeoSR-Bench-TS segmentation mask."""

    target: Tensor
    prediction: NotRequired[Tensor]


class GeoSRDataset(Dataset[GeoSRSample]):
    """Packed-Parquet GeoSR-Bench-TS segmentation dataset for a given ``task``."""

    splits: ClassVar[tuple[str, ...]] = GEOSR_SPLITS
    s2_bands: ClassVar[tuple[str, ...]] = GEOSR_S2_BANDS

    def __init__(
        self,
        task: str,
        root: Path | None = None,
        split: str = "train",
        transforms: Callable[[GeoSRSample], GeoSRSample] | None = None,
    ) -> None:
        assert task in GEOSR_TASK_SPECS, (
            f"Unknown GeoSR task {task!r}; choose from {tuple(GEOSR_TASK_SPECS)}"
        )
        assert split in self.splits, f"split must be one of {self.splits}, got {split!r}"

        self.task = task
        self.task_spec = GEOSR_TASK_SPECS[task]
        self.classes = self.task_spec.classes
        self.cmap = self.task_spec.cmap
        self.root = (
            Path(root)
            if root is not None
            else Path("data/GeoSR-Bench-TS/S2") / self.task_spec.directory_name
        )
        self.split = split
        self.transforms = transforms

        split_dir = self.root / split
        parquet_files = sorted(split_dir.glob("*.parquet"))
        if not split_dir.is_dir() or not parquet_files:
            raise DatasetNotFoundError(self)
        self.index = [
            (parquet_path, row_group)
            for parquet_path in parquet_files
            for row_group in range(pq.ParquetFile(parquet_path).num_row_groups)
        ]

    def __getitem__(self, index: int) -> GeoSRSample:
        parquet_path, row_group = self.index[index]
        table = pq.ParquetFile(parquet_path).read_row_group(
            row_group, columns=["s2_timeseries", "s2_dates", "label_image"]
        )
        s2_array = np.load(
            io.BytesIO(table.column("s2_timeseries")[0].as_py()), allow_pickle=False
        ).astype(np.float32, copy=False)
        dates = np.asarray(table.column("s2_dates")[0].as_py(), dtype="datetime64[ns]")
        with rasterio.MemoryFile(table.column("label_image")[0].as_py()) as mem, mem.open() as src:
            target = src.read(1).astype("int64")
        if self.task_spec.label_offset:
            target += self.task_spec.label_offset

        sample = cast(
            GeoSRSample,
            {
                "s2": torch.from_numpy(s2_array),
                "date_s2": dates,
                "target": torch.from_numpy(target),
            },
        )
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample

    def __len__(self) -> int:
        return len(self.index)

    def plot(
        self,
        sample: GeoSRSample,
        show_titles: bool = True,
        suptitle: str | None = None,
        time_index: int = 0,
    ) -> Figure:
        """Plot one Sentinel-2 frame, the target mask, and optional prediction."""
        has_pred = "prediction" in sample
        num_panels = 3 if has_pred else 2
        fig, axs = plt.subplots(1, num_panels, figsize=(num_panels * 4, 4))

        axs[0].imshow(s2_rgb(torch.nan_to_num(sample["s2"][time_index]).detach().cpu()))
        axs[1].imshow(
            sample["target"].detach().cpu().numpy(),
            vmin=0,
            vmax=self.task_spec.num_classes - 1,
            cmap=self.cmap,
            interpolation="none",
        )
        if has_pred:
            axs[2].imshow(
                sample["prediction"].detach().cpu().numpy(),
                vmin=0,
                vmax=self.task_spec.num_classes - 1,
                cmap=self.cmap,
                interpolation="none",
            )
        for ax in axs:
            ax.axis("off")
        if show_titles:
            axs[0].set_title("S2 RGB")
            axs[1].set_title(f"{self.task_spec.name} target")
            if has_pred:
                axs[2].set_title("Prediction")
        if suptitle is not None:
            fig.suptitle(suptitle)
        fig.tight_layout()
        return fig
