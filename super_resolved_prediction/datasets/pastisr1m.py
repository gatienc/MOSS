"""PASTIS-1m Sentinel-2 dataset."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ClassVar, NotRequired, cast

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from torch import Tensor
from torch.utils.data import Dataset

from super_resolved_prediction.utils.dataset import BaseSample, DatasetNotFoundError
from super_resolved_prediction.utils.logged_viz.visualization import s2_rgb


class PastisSample(BaseSample):
    target: Tensor
    prediction: NotRequired[Tensor]


class PASTISR1mDataset(Dataset[PastisSample]):
    """PASTIS-1m dataset (Sentinel-2 time series + 1 m semantic crop labels).

    Upsamples the `PASTIS <https://github.com/VSainteuf/pastis-benchmark>`__ target resolution
    from 10 m to 1 m (1280x1280 px) using French RPG parcel geometries, paired with 10-band
    Sentinel-2 L2A time series (128x128 px). Labels cover 18 crop categories, background (0),
    and void (19).
    """

    classes: ClassVar[tuple[str, ...]] = (
        "background",  # all non-agricultural land
        "meadow",
        "soft_winter_wheat",
        "corn",
        "winter_barley",
        "winter_rapeseed",
        "spring_barley",
        "sunflower",
        "grapevine",
        "beet",
        "winter_triticale",
        "winter_durum_wheat",
        "fruits_vegetables_flowers",
        "potatoes",
        "leguminous_fodder",
        "soybeans",
        "orchard",
        "mixed_cereal",
        "sorghum",
        "void_label",  # for parcels mostly outside their patch
    )
    cmap: ClassVar[ListedColormap] = ListedColormap(
        [
            "#000000",  # background
            "#aec7e8",  # meadow
            "#ff7f0e",  # soft_winter_wheat
            "#ffbb78",  # corn
            "#2ca02c",  # winter_barley
            "#98df8a",  # winter_rapeseed
            "#d62728",  # spring_barley
            "#ff9896",  # sunflower
            "#9467bd",  # grapevine
            "#c5b0d5",  # beet
            "#8c564b",  # winter_triticale
            "#c49c94",  # winter_durum_wheat
            "#e377c2",  # fruits_vegetables_flowers
            "#f7b6d2",  # potatoes
            "#7f7f7f",  # leguminous_fodder
            "#c7c7c7",  # soybeans
            "#bcbd22",  # orchard
            "#dbdb8d",  # mixed_cereal
            "#17becf",  # sorghum
            "#ffffff",  # void_label
        ]
    )
    s2_bands: ClassVar[tuple[str, ...]] = (
        "B02",
        "B03",
        "B04",
        "B05",
        "B06",
        "B07",
        "B08",
        "B8A",
        "B11",
        "B12",
    )

    def __init__(
        self,
        root: Path = Path("data"),
        folds: Sequence[int] = (1, 2, 3, 4, 5),
        transforms: Callable[[PastisSample], PastisSample] | None = None,
    ) -> None:
        for fold in folds:
            assert 1 <= fold <= 5

        self.root = Path(root)
        self.folds = folds
        self.transforms = transforms
        if not self.root.exists():
            raise DatasetNotFoundError(self)
        self.files, self.dates = self._load_files()

    def _load_files(self) -> tuple[list[dict[str, Path]], list[list[str]]]:
        """Index S2 and 1 m target paths and parse ``dates-S2`` from ``metadata.geojson``."""
        metadata_fn = self.root / "metadata.geojson"
        gdf = gpd.read_file(metadata_fn)
        gdf["Fold"] = gdf["Fold"].astype(int)
        gdf = gdf[gdf["Fold"].isin(self.folds)]

        if "dates-S2" not in gdf.columns:
            raise FileNotFoundError(f"Metadata {metadata_fn} missing required 'dates-S2' column")

        files: list[dict[str, Path]] = []
        dates: list[list[str]] = []
        idxs: list[int] = []
        for i in gdf["ID_PATCH"].tolist():
            file_dict = {
                "target": self.root / "TARGET_1M" / f"HRMASK_{i}.npy",
                "s2": self.root / "DATA_S2" / f"S2_{i}.npy",
            }
            if file_dict["target"].exists() and file_dict["s2"].exists():
                files.append(file_dict)
                raw = gdf.loc[gdf["ID_PATCH"] == i, "dates-S2"].iloc[0]
                dates.append([str(raw[k]) for k in sorted(raw.keys(), key=int)])
                idxs.append(i)
        self.idxs = idxs
        return files, dates

    def __len__(self) -> int:
        return len(self.idxs)

    def __getitem__(self, index: int) -> PastisSample:
        s2 = torch.from_numpy(np.load(self.files[index]["s2"])).float()
        target = torch.from_numpy(np.load(self.files[index]["target"]).astype(np.uint8)).long()
        date_s2 = pd.to_datetime(self.dates[index]).values
        assert len(date_s2) == s2.shape[0], (
            f"Patch {self.idxs[index]}: {len(date_s2)} dates for {s2.shape[0]} S2 frames"
        )
        sample = cast(PastisSample, {"s2": s2, "date_s2": date_s2, "target": target})
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample

    def plot(
        self,
        sample: PastisSample,
        show_titles: bool = True,
        suptitle: str | None = None,
        time_index: int = 0,
    ) -> Figure:
        """Plot one Sentinel-2 frame, the 1 m target, and optional prediction."""
        has_pred = "prediction" in sample
        num_panels = 3 if has_pred else 2
        fig, axs = plt.subplots(1, num_panels, figsize=(num_panels * 4, 4))

        axs[0].imshow(s2_rgb(sample["s2"][time_index]))
        axs[1].imshow(
            sample["target"].detach().cpu().numpy(),
            vmin=0,
            vmax=len(self.classes) - 1,
            cmap=self.cmap,
            interpolation="none",
        )
        if has_pred:
            axs[2].imshow(
                sample["prediction"].detach().cpu().numpy(),
                vmin=0,
                vmax=len(self.classes) - 1,
                cmap=self.cmap,
                interpolation="none",
            )
        for ax in axs:
            ax.axis("off")
        if show_titles:
            axs[0].set_title("S2 RGB")
            axs[1].set_title("Target")
            if has_pred:
                axs[2].set_title("Prediction")
        if suptitle is not None:
            fig.suptitle(suptitle)
        fig.tight_layout()
        return fig
