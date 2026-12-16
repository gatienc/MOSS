"""Synthetic GeoTIFF + GeoPackage helpers shared by FLAIR-HUB tests."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely.geometry
from rasterio.transform import from_bounds


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    *,
    crs: str = "EPSG:2154",
    res: float = 0.2,
) -> None:
    """Write a minimal GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count, height, width = data.shape
    left, bottom = 600000.0, 6800000.0
    right = left + width * res
    top = bottom + height * res
    transform = from_bounds(left, bottom, right, top, width, height)
    dtype_map = {
        np.dtype("uint8"): rasterio.uint8,
        np.dtype("uint16"): rasterio.uint16,
    }
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=dtype_map[data.dtype],
        crs=crs,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(data)


def _write_date_gpkg(root: Path, patch_ids: list[str]) -> None:
    """Write minimal ``GLOBAL_ALL_MTD/GLOBAL_SENTINEL2_MTD_DATES.gpkg``."""
    mtd_dir = root / "GLOBAL_ALL_MTD"
    mtd_dir.mkdir(parents=True, exist_ok=True)

    geom = shapely.geometry.Point(600100.0, 6800100.0)
    acquisition_dates = json.dumps({"1": "20210601", "2": "20210615", "3": "20210701"})

    # GeoPandas accepts this mixed geometry/data mapping at runtime, but its
    # stubs do not model the constructor overload used by the test fixture.
    gdf = gpd.GeoDataFrame(  # ty: ignore[no-matching-overload]
        {
            "patch_id": patch_ids,
            "acquisition_dates": [acquisition_dates] * len(patch_ids),
            "geometry": [geom] * len(patch_ids),
        },
        crs="EPSG:2154",
    )
    gdf.to_file(mtd_dir / "GLOBAL_SENTINEL2_MTD_DATES.gpkg", layer="s2", driver="GPKG")


def write_flairhub_fixture(root: Path) -> Path:
    """Generate a minimal FLAIR-HUB directory (D004-2021, S2 + COSIA + dates) under ``root``."""
    rng = np.random.default_rng(42)
    domain_year = "D004-2021"
    footprint = 51.2  # half a FLAIR-HUB tile: 5 S2 pixels, 256 label pixels
    t_steps = 3
    tiles_and_patches = [
        ("TILE001", "001"),
        ("TILE001", "002"),
        ("TILE001", "003"),
        ("TILE002", "001"),
        ("TILE002", "002"),
    ]

    def _size(res: float) -> tuple[int, int]:
        side = round(footprint / res)
        assert abs(side * res - footprint) < 1e-6, (footprint, res)
        return side, side

    all_patch_ids: list[str] = []
    for tile, patch_id in tiles_and_patches:
        all_patch_ids.append(f"{domain_year}_{tile}_{patch_id}")
        _write_geotiff(
            root
            / f"{domain_year}_AERIAL_LABEL-COSIA"
            / tile
            / f"{domain_year}_AERIAL_LABEL-COSIA_{tile}_{patch_id}.tif",
            rng.integers(0, 19, size=(1, *_size(0.2)), dtype=np.uint8),
        )
        _write_geotiff(
            root
            / f"{domain_year}_SENTINEL2_TS"
            / tile
            / f"{domain_year}_SENTINEL2_TS_{tile}_{patch_id}.tif",
            rng.integers(0, 10000, size=(t_steps * 10, *_size(10.24)), dtype=np.uint16),
            res=10.24,
        )

    _write_date_gpkg(root, all_patch_ids)
    return root
