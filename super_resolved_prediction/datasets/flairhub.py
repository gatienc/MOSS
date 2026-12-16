# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""FLAIR-HUB Sentinel-2 land-cover dataset."""

import json
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, NotRequired, cast

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from torch import Tensor
from torch.utils.data import Dataset

from super_resolved_prediction.utils.dataset import BaseSample, DatasetNotFoundError
from super_resolved_prediction.utils.logged_viz.visualization import s2_rgb


def _download_file(url: str, dest: Path) -> None:
    """Download ``url`` atomically to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(f"{dest.suffix}.part")
    urllib.request.urlretrieve(url, part)
    part.replace(dest)


def _extract_zip(zip_path: Path, root: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(root)


class FlairSample(BaseSample):
    """FLAIR-HUB Sentinel-2 land-cover sample."""

    target: Tensor
    prediction: NotRequired[Tensor]


class FLAIRHUB(Dataset[FlairSample]):
    """FLAIR-HUB dataset (Sentinel-2 time series + 15-class COSIA land-cover labels).

    `FLAIR-HUB <https://github.com/IGNF/FLAIR-HUB>`__ provides 512x512 px (0.2 m) land-cover
    annotations paired with 10-band Sentinel-2 L2A time series across 66 French domains.
    The ambiguous raw COSIA classes 15-18 have zero weight in the official protocol and load as
    ``-100`` (ignored).
    """

    sentinel2_ts_bands: ClassVar[tuple[str, ...]] = (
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

    download_link = "https://hf.co/datasets/IGNF/FLAIR-HUB/resolve/e8ed7981d488508aa70bb05c37cf6585432b7d5f/data"

    splits: ClassVar[tuple[str, ...]] = ("train", "val", "test")
    valid_split_columns: ClassVar[tuple[str, ...]] = (
        "split_1",
        "split_2",
        "split_3",
        "split_4",
        "split_5",
        "split_flairchallenge",
    )

    _LABEL_MODALITY: ClassVar[str] = "AERIAL_LABEL-COSIA"
    _S2_MODALITY: ClassVar[str] = "SENTINEL2_TS"

    # The raw COSIA labels hold 19 classes; the official protocol drops the ambiguous 15-18.
    classes: ClassVar[tuple[str, ...]] = (
        "building",
        "greenhouse",
        "swimming_pool",
        "impervious surface",
        "pervious surface",
        "bare soil",
        "water",
        "snow",
        "herbaceous vegetation",
        "agricultural land",
        "plowed land",
        "vineyard",
        "deciduous",
        "coniferous",
        "brushwood",
    )
    cmap: ClassVar[ListedColormap] = ListedColormap(
        [
            "#db0e9a",  # building
            "#9999ff",  # greenhouse
            "#3de6eb",  # swimming_pool
            "#f80c00",  # impervious surface
            "#938e7b",  # pervious surface
            "#a97101",  # bare soil
            "#1553ae",  # water
            "#ffffff",  # snow
            "#55ff00",  # herbaceous vegetation
            "#fff30d",  # agricultural land
            "#e4df7c",  # plowed land
            "#660082",  # vineyard
            "#46e483",  # deciduous
            "#194a26",  # coniferous
            "#f3a60d",  # brushwood
        ]
    )

    _default_domain_years: ClassVar[dict[str, list[str]]] = {
        "D004": ["2021"],
        "D005": ["2018"],
        "D006": ["2020"],
        "D007": ["2020"],
        "D008": ["2019"],
        "D009": ["2019"],
        "D010": ["2019"],
        "D011": ["2021"],
        "D012": ["2019"],
        "D013": ["2020"],
        "D014": ["2020"],
        "D015": ["2020"],
        "D016": ["2020"],
        "D017": ["2018", "2021"],
        "D018": ["2020"],
        "D020": ["2019"],
        "D021": ["2020"],
        "D022": ["2021"],
        "D023": ["2020"],
        "D024047": ["2021"],
        "D025039": ["2020"],
        "D026": ["2020"],
        "D029": ["2021"],
        "D030": ["2021"],
        "D031": ["2019"],
        "D032": ["2019"],
        "D033": ["2018", "2021"],
        "D034": ["2021"],
        "D035": ["2020"],
        "D036": ["2020"],
        "D037": ["2021"],
        "D038": ["2021"],
        "D040": ["2021"],
        "D041": ["2021"],
        "D044": ["2020", "2022"],
        "D045": ["2020"],
        "D046": ["2019"],
        "D049": ["2020"],
        "D051": ["2019"],
        "D052": ["2019"],
        "D054057": ["2018"],
        "D055": ["2018"],
        "D056": ["2019"],
        "D058": ["2020"],
        "D059062": ["2021"],
        "D060": ["2021"],
        "D061": ["2020"],
        "D063": ["2019"],
        "D064": ["2021"],
        "D065": ["2019"],
        "D066": ["2021"],
        "D067": ["2021"],
        "D068": ["2021"],
        "D069": ["2020"],
        "D070": ["2020"],
        "D071": ["2020"],
        "D072": ["2019"],
        "D073": ["2022"],
        "D074": ["2020"],
        "D075": ["2021"],
        "D076": ["2019"],
        "D077": ["2021"],
        "D078": ["2021"],
        "D080": ["2017", "2021"],
        "D081": ["2020"],
        "D083": ["2020"],
        "D084": ["2021"],
        "D085": ["2019"],
        "D086": ["2020"],
        "D091": ["2021"],
    }

    def __init__(
        self,
        root: Path = Path("data"),
        split: str = "train",
        split_column: str | None = None,
        transforms: Callable[[FlairSample], FlairSample] | None = None,
        download: bool = False,
        domain_years: dict[str, list[str]] | None = None,
    ) -> None:
        assert split in self.splits, f"split must be one of {self.splits}"
        if split_column is not None:
            assert split_column in self.valid_split_columns, (
                f"split_column must be one of {self.valid_split_columns}"
            )

        self.root = Path(root)
        self.split = split
        self.split_column = split_column
        self.transforms = transforms
        self.download = download
        self.domain_years = domain_years if domain_years else self._default_domain_years

        patch_ids = self._split_patch_ids()
        self._verify(patch_ids)
        self.files = self._load_files(patch_ids)
        self._dates = self._load_date_metadata({f["patch_id"] for f in self.files})

    def _ensure_metadata_file(self, filename: str) -> Path:
        """Return path to a GeoPackage inside ``GLOBAL_ALL_MTD``, downloading if needed."""
        gpkg_path = self.root / "GLOBAL_ALL_MTD" / filename
        if gpkg_path.exists():
            return gpkg_path

        zip_path = self.root / "GLOBAL_ALL_MTD.zip"
        if not zip_path.exists():
            if not self.download:
                raise DatasetNotFoundError(self)
            _download_file(f"{self.download_link}/GLOBAL_ALL_MTD.zip", zip_path)
        _extract_zip(zip_path, self.root)
        return gpkg_path

    def _split_patch_ids(self) -> set[str] | None:
        """Patch IDs of the split in ``split_column``, or None when it is not set."""
        if self.split_column is None:
            return None
        gdf = gpd.read_file(
            self._ensure_metadata_file("GLOBAL_ALL_MTD_SPLIT.gpkg"),
            columns=["patch_id", self.split_column],
            ignore_geometry=True,
        )
        # Dataset uses 'valid', API uses 'val'
        gpkg_split = "valid" if self.split == "val" else self.split
        return set(gdf.loc[gdf[self.split_column] == gpkg_split, "patch_id"].astype(str))

    def _verify(self, patch_ids: set[str] | None) -> None:
        """Verify dataset integrity and download missing archives when ``download=True``."""
        split_domain_years = None if patch_ids is None else {p.split("_")[0] for p in patch_ids}
        to_download: list[tuple[str, str, str]] = []
        to_extract: list[tuple[str, str, str]] = []

        for domain, years in self.domain_years.items():
            for year in years:
                if split_domain_years is not None and f"{domain}-{year}" not in split_domain_years:
                    continue
                for modality in (self._LABEL_MODALITY, self._S2_MODALITY):
                    modality_dir = f"{domain}-{year}_{modality}"
                    modality_path = self.root / modality_dir
                    if modality_path.is_dir() and any(modality_path.rglob("*.tif")):
                        continue
                    if (self.root / f"{modality_dir}.zip").is_file():
                        to_extract.append((domain, year, modality))
                    else:
                        to_download.append((domain, year, modality))

        for domain, year, modality in to_extract:
            self._extract(domain, year, modality)

        if to_download:
            if not self.download:
                raise DatasetNotFoundError(self)
            for domain, year, modality in to_download:
                filename = f"{domain}-{year}_{modality}.zip"
                _download_file(f"{self.download_link}/{filename}", self.root / filename)
                self._extract(domain, year, modality)

    def _extract(self, domain: str, year: str, modality: str) -> None:
        zipfile_path = self.root / f"{domain}-{year}_{modality}.zip"
        _extract_zip(zipfile_path, self.root)
        zipfile_path.unlink()

    def _load_files(self, patch_ids: set[str] | None) -> list[dict[str, Any]]:
        """Index label and Sentinel-2 file paths for this split in sorted order."""
        allowed_domain_years = {
            f"{domain}-{year}" for domain, years in self.domain_years.items() for year in years
        }
        files_list: list[dict[str, Any]] = []
        for label_path in sorted(self.root.glob(f"D*_{self._LABEL_MODALITY}/*/*.tif")):
            patch_id = label_path.stem.replace(f"{self._LABEL_MODALITY}_", "")
            if patch_ids is not None and patch_id not in patch_ids:
                continue
            if patch_id.split("_")[0] not in allowed_domain_years:
                continue
            s2_path = Path(str(label_path).replace(self._LABEL_MODALITY, self._S2_MODALITY))
            files_list.append({"target": label_path, "s2": s2_path, "patch_id": patch_id})
        return files_list

    def _load_date_metadata(self, patch_ids: set[str]) -> dict[str, np.ndarray]:
        """Load Sentinel-2 acquisition dates for ``patch_ids``."""
        gpkg_path = self._ensure_metadata_file("GLOBAL_SENTINEL2_MTD_DATES.gpkg")
        gdf = gpd.read_file(
            gpkg_path, columns=["patch_id", "acquisition_dates"], ignore_geometry=True
        )
        gdf = gdf[gdf["patch_id"].isin(patch_ids)]

        # Sort each patch's dates by position index ("1", "2", ...), then parse in one call.
        dates = [
            [d for _, d in sorted(json.loads(row).items(), key=lambda x: int(x[0]))]
            for row in gdf["acquisition_dates"]
        ]
        parsed = pd.to_datetime([d for patch_dates in dates for d in patch_dates]).values
        ends = np.cumsum([len(patch_dates) for patch_dates in dates])
        return {
            patch_id: parsed[end - len(patch_dates) : end]
            for patch_id, patch_dates, end in zip(gdf["patch_id"], dates, ends, strict=True)
        }

    def _load_mask(self, path: Path) -> Tensor:
        with rasterio.open(str(path)) as f:
            tensor = torch.from_numpy(f.read(1)).long()
        tensor[tensor >= len(self.classes)] = -100
        return tensor

    def _load_time_series(self, path: Path) -> Tensor:
        with rasterio.open(str(path)) as f:
            tensor = torch.from_numpy(f.read().astype(np.float32))
        c = len(self.sentinel2_ts_bands)
        tc, h, w = tensor.shape
        assert tc % c == 0, f"Expected bands divisible by {c}, got {tc} in {path}"
        return tensor.view(tc // c, c, h, w)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> FlairSample:
        file_dict = self.files[index]
        s2 = self._load_time_series(file_dict["s2"])
        dates = self._dates[file_dict["patch_id"]]
        assert len(dates) == s2.shape[0], (
            f"Patch {file_dict['patch_id']}: {len(dates)} dates for {s2.shape[0]} S2 frames"
        )
        sample: dict[str, Any] = {
            "target": self._load_mask(file_dict["target"]),
            "s2": s2,
            "date_s2": dates,
        }
        if self.transforms is not None:
            return self.transforms(cast(FlairSample, sample))
        return cast(FlairSample, sample)

    def plot(
        self,
        sample: FlairSample,
        show_titles: bool = True,
        suptitle: str | None = None,
        time_index: int = 0,
    ) -> Figure:
        """Plot one Sentinel-2 frame, its COSIA land-cover mask, and optional prediction."""
        has_pred = "prediction" in sample
        num_panels = 3 if has_pred else 2
        fig, axs = plt.subplots(1, num_panels, figsize=(num_panels * 4, 4))
        axs[0].imshow(s2_rgb(sample["s2"][time_index]))

        mask_np = sample["target"].detach().cpu().numpy()
        n_classes = len(self.classes)
        masked = np.ma.masked_where((mask_np < 0) | (mask_np >= n_classes), mask_np)
        norm = BoundaryNorm(np.arange(n_classes + 1) - 0.5, n_classes)
        axs[1].imshow(masked, cmap=self.cmap, norm=norm, interpolation="none")

        if has_pred:
            pred_np = sample["prediction"].detach().cpu().numpy()
            masked_pred = np.ma.masked_where((pred_np < 0) | (pred_np >= n_classes), pred_np)
            axs[2].imshow(masked_pred, cmap=self.cmap, norm=norm, interpolation="none")
            present_classes = np.union1d(mask_np, pred_np)
        else:
            present_classes = np.unique(mask_np)

        for ax in axs:
            ax.axis("off")
        if show_titles:
            axs[0].set_title("Sentinel-2 RGB")
            axs[1].set_title("Label Mask")
            if has_pred:
                axs[2].set_title("Prediction")

        legend_elements = [
            Patch(facecolor=self.cmap(int(i)), edgecolor="k", label=self.classes[int(i)])
            for i in present_classes
            if 0 <= i < n_classes
        ]
        if legend_elements:
            axs[-1].legend(
                handles=legend_elements,
                bbox_to_anchor=(1.05, 1),
                loc="upper left",
                borderaxespad=0.0,
                fontsize="small",
            )
        if suptitle is not None:
            fig.suptitle(suptitle)
        fig.tight_layout()
        return fig
