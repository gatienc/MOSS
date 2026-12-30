"""Shared Microsoft Planetary Computer Sentinel-2 L2A time-series download helpers.

Adapted from ``super-resolved-prediction/scripts/{_geosr_common,build_geosr_bench}.py`` for
arbitrary metric CRSs (such as Africa Albers Equal Area Conic, ``ESRI:102022``).
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

MPC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
S2_ASSETS: tuple[str, ...] = (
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
S2_MIN_VALID_RAW_DN = 2.0

SAME_DATE_STRATEGY = "single_lowest_cloud_complete_scene"
PROCESSING_BASELINE_STRATEGY = "highest_per_timestamp_mgrs_tile"
GRID_STRATEGY = "direct_source_to_exact_sample_grid"

GDAL_ENV: dict[str, str] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "CPL_VSIL_CURL_CACHE_SIZE": str(2**29),
}

_MPC_SIGN_LOCK = Lock()
_mpc_rate_limit_lock = threading.Lock()
_mpc_rate_limit_until = 0.0
_MPC_RATE_LIMIT_BACKOFF_START = 60.0
_MPC_RATE_LIMIT_BACKOFF_MAX = 900.0
_MPC_SAS_MIN_TTL_SECONDS = 20 * 60


def is_mpc_rate_limit(exc: BaseException | None) -> bool:
    """Whether an exception or chained cause represents an MPC HTTP 429 response."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if (
            getattr(current, "status_code", None) == 429
            or "rate limit" in message
            or "too many requests" in message
            or "response code: 429" in message
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def with_mpc_rate_limit_retry[T](op: Any, what: str) -> T:
    """Run an MPC operation, indefinitely sharing exponential 429 backoff across workers."""
    global _mpc_rate_limit_until
    delay = _MPC_RATE_LIMIT_BACKOFF_START
    while True:
        wait = _mpc_rate_limit_until - time.monotonic()
        if wait > 0:
            time.sleep(wait + random.uniform(0.0, 5.0))
        try:
            return op()
        except Exception as exc:
            if not is_mpc_rate_limit(exc):
                raise
            with _mpc_rate_limit_lock:
                _mpc_rate_limit_until = max(_mpc_rate_limit_until, time.monotonic() + delay)
            print(f"  .. MPC rate limited during {what}; backing off {delay:.0f}s", flush=True)
            delay = min(delay * 2.0, _MPC_RATE_LIMIT_BACKOFF_MAX)


def sign_mpc_items(items: list[Any], assets: tuple[str, ...] = S2_ASSETS) -> None:
    """Sign requested MPC assets, reusing SAS tokens with enough life for one read."""
    try:
        import planetary_computer
        from planetary_computer.sas import TOKEN_CACHE
    except ImportError as exc:
        raise ImportError(
            "planetary-computer is required to download Sentinel-2 data; "
            "run with `uv run --group download ...`"
        ) from exc

    with _MPC_SIGN_LOCK:
        for cache_key, token in list(TOKEN_CACHE.items()):
            if token.ttl() < _MPC_SAS_MIN_TTL_SECONDS:
                del TOKEN_CACHE[cache_key]
        for item in items:
            for asset_key in assets:
                asset = item.assets[asset_key]
                parsed = urlsplit(asset.href)
                asset.href = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
                planetary_computer.sign_inplace(asset)


def processing_baseline(item: Any) -> tuple[int, ...]:
    """Parse an MPC Sentinel-2 processing baseline string into a sortable tuple."""
    return tuple(int(part) for part in str(item.properties["s2:processing_baseline"]).split("."))


def newest_processing_baseline_items(items: list[Any]) -> list[Any]:
    """Keep the latest reprocessing for each sensing timestamp and MGRS tile."""
    newest: dict[tuple[object, str], Any] = {}
    for item in items:
        acquisition = (item.datetime, item.properties["s2:mgrs_tile"])
        previous = newest.get(acquisition)
        if previous is None or (processing_baseline(item), item.id) > (
            processing_baseline(previous),
            previous.id,
        ):
            newest[acquisition] = item
    return sorted(newest.values(), key=lambda item: (item.datetime, item.id))


def harmonize_s2_baseline(data: np.ndarray, baseline: tuple[int, ...]) -> np.ndarray:
    """Apply the baseline-04.00 BOA offset (-1000, clamp >= 0) to post-2022 scenes, NaN-safe."""
    if baseline >= (4, 0):
        return np.clip(data - 1000.0, 0.0, None)
    return data


def mask_raw_fill_values(data: np.ndarray) -> None:
    """Replace raw Sentinel-2 fill/defective DNs (< 2) and infinities with NaN in place."""
    data[(data < S2_MIN_VALID_RAW_DN) | np.isinf(data)] = np.nan


@dataclass(frozen=True)
class FrameQuality:
    """Quality summary used when validating downloaded or staged Sentinel-2 frames."""

    finite_count: int
    nan_count: int
    has_infinite: bool
    empty_bands: tuple[int, ...]
    zero_bands: tuple[int, ...]
    all_zero: bool
    nodata_fraction: float
    invalid_pixel_fraction: float
    excessive_nodata: bool

    @property
    def invalid(self) -> bool:
        """Whether the frame violates the configured quality policy."""
        return (
            self.finite_count == 0
            or self.has_infinite
            or bool(self.empty_bands)
            or bool(self.zero_bands)
            or self.all_zero
            or self.excessive_nodata
        )


def assess_frame(data: np.ndarray, max_nodata_fraction: float) -> FrameQuality:
    """Measure frame quality, requiring every band to be finite at every retained pixel."""
    finite = np.isfinite(data)
    flat_data = data.reshape(data.shape[0], -1)
    flat_finite = finite.reshape(data.shape[0], -1)
    finite_count = int(finite.sum())
    nan_count = int(np.isnan(data).sum())
    empty_bands = tuple(int(i) for i in np.flatnonzero(~flat_finite.any(axis=1)))
    all_zero = finite_count > 0 and bool(np.all(data[finite] == 0))
    zero_bands = (
        ()
        if all_zero
        else tuple(
            int(i)
            for i in np.flatnonzero(
                flat_finite.any(axis=1) & np.all(~flat_finite | (flat_data == 0), axis=1)
            )
        )
    )
    nodata_fraction = nan_count / data.size
    invalid_pixel_fraction = 1.0 - float(np.all(finite, axis=0).mean())
    return FrameQuality(
        finite_count=finite_count,
        nan_count=nan_count,
        has_infinite=bool(np.isinf(data).any()),
        empty_bands=empty_bands,
        zero_bands=zero_bands,
        all_zero=all_zero,
        nodata_fraction=nodata_fraction,
        invalid_pixel_fraction=invalid_pixel_fraction,
        excessive_nodata=invalid_pixel_fraction > max_nodata_fraction,
    )


@dataclass(frozen=True)
class S2Sample:
    """One spatially referenced Sentinel-2 download target with its temporal window."""

    id: str
    bounds: tuple[float, float, float, float]
    crs_wkt: str
    resolution: float
    window_start: date
    window_end: date
    anchor: date
    out_dir: Path
    tmp_dir: Path
    source_meta: tuple[tuple[str, Any], ...] = field(default=(), hash=False, compare=False)


def parse_day(value: str) -> date:
    """Parse an ISO date/timestamp or compact ``YYYYMMDD`` string as a calendar day."""
    text = value.strip()
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text[:10])


def to_lonlat(bounds: tuple[float, float, float, float], crs_wkt: str) -> list[float]:
    """Reproject a metric bounding box to EPSG:4326, sampling corners and edge midpoints."""
    transform = Transformer.from_crs(CRS.from_wkt(crs_wkt), CRS.from_epsg(4326), always_xy=True)
    x0, y0, x1, y1 = bounds
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    xs, ys = transform.transform(
        [x0, xm, x1, x0, x1, x0, xm, x1],
        [y0, y0, y0, ym, ym, y1, y1, y1],
    )
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically write one JSON record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, default=str, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sample_grid(sample: S2Sample) -> tuple[Affine, int, int]:
    """Return ``(transform, width, height)`` for one sample's exact output grid."""
    width = round((sample.bounds[2] - sample.bounds[0]) / sample.resolution)
    height = round((sample.bounds[3] - sample.bounds[1]) / sample.resolution)
    transform = Affine(
        sample.resolution,
        0.0,
        sample.bounds[0],
        0.0,
        -sample.resolution,
        sample.bounds[3],
    )
    return transform, width, height


def frame_provenance_path(frame_path: Path) -> Path:
    """Return the temporary provenance sidecar path for one staged frame."""
    return frame_path.with_suffix(".provenance.json")


def frame_pair_exists(frame_path: Path) -> bool:
    """Whether both a frame GeoTIFF and its provenance sidecar exist."""
    return frame_path.exists() and frame_provenance_path(frame_path).exists()


def selected_item_provenance(item: Any) -> dict[str, Any]:
    """Record the exact MPC product selected for one retained calendar date."""
    return {
        "item_id": item.id,
        "sensing_datetime": item.datetime.isoformat(),
        "mgrs_tile": item.properties["s2:mgrs_tile"],
        "processing_baseline": item.properties["s2:processing_baseline"],
        "scene_cloud_cover": item.properties["eo:cloud_cover"],
    }


def frame_file_is_valid(path: Path, max_nodata_fraction: float) -> bool:
    """Check a staged or previously written frame before promoting it."""
    try:
        with rasterio.open(path) as src:
            data = src.read()
    except Exception:
        return False
    return not assess_frame(data, max_nodata_fraction).invalid


def write_frame(path: Path, data: np.ndarray, sample: S2Sample) -> None:
    """Atomically write one 10-band float32 Sentinel-2 GeoTIFF frame."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tif.tmp")
    transform, width, height = sample_grid(sample)
    assert data.shape == (len(S2_ASSETS), height, width), (data.shape, height, width)
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=len(S2_ASSETS),
        dtype="float32",
        crs=rasterio.CRS.from_wkt(sample.crs_wkt),
        transform=transform,
        nodata=float("nan"),
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(data)
        for index, description in enumerate(S2_ASSETS, 1):
            dst.set_band_description(index, description)
    tmp.replace(path)


def select_closest_dates(frame_names: list[str], anchor: date, max_frames: int) -> list[str]:
    """Return at most ``max_frames`` frame filenames closest to ``anchor``, chronologically."""
    if not max_frames or len(frame_names) <= max_frames:
        return sorted(frame_names)
    return sorted(
        sorted(
            sorted(frame_names),
            key=lambda name: abs((parse_day(Path(name).stem) - anchor).days),
        )[:max_frames]
    )


def select_evenly_spaced_dates(frame_names: list[str], max_frames: int) -> list[str]:
    """Return at most ``max_frames`` chronologically evenly spaced frame filenames."""
    ordered = sorted(frame_names)
    if not max_frames or len(ordered) <= max_frames:
        return ordered
    indices = np.linspace(0, len(ordered) - 1, max_frames).round().astype(int)
    return [ordered[int(i)] for i in indices]


def read_item_on_sample_grids(item: Any, samples: list[S2Sample]) -> dict[S2Sample, np.ndarray]:
    """Read one STAC scene directly onto every sample's exact destination grid."""
    grids = {sample: sample_grid(sample) for sample in samples}
    crops = {
        sample: np.full((len(S2_ASSETS), height, width), np.nan, dtype=np.float32)
        for sample, (_, width, height) in grids.items()
    }
    baseline = processing_baseline(item)
    with rasterio.Env(**GDAL_ENV):
        for band_index, asset_key in enumerate(S2_ASSETS):
            asset = item.assets[asset_key]
            source_transform = Affine(*asset.extra_fields["proj:transform"][:6])
            source_crs = item.properties["proj:code"]
            with rasterio.open(asset.href) as source:
                for sample in samples:
                    transform, width, height = grids[sample]
                    with WarpedVRT(
                        source,
                        src_crs=source_crs,
                        src_transform=source_transform,
                        src_nodata=source.nodata,
                        crs=rasterio.CRS.from_wkt(sample.crs_wkt),
                        transform=transform,
                        width=width,
                        height=height,
                        nodata=np.nan,
                        resampling=Resampling.bilinear,
                        dtype="float32",
                    ) as warped:
                        crops[sample][band_index] = warped.read(1)
    out: dict[S2Sample, np.ndarray] = {}
    for sample, crop in crops.items():
        mask_raw_fill_values(crop)
        out[sample] = harmonize_s2_baseline(crop, baseline)
    return out


def download_item_on_sample_grids(
    item: Any, samples: list[S2Sample]
) -> dict[S2Sample, np.ndarray]:
    """Sign and read one MPC STAC item onto ``samples``, retrying on HTTP 429."""

    def read() -> dict[S2Sample, np.ndarray]:
        sign_mpc_items([item], S2_ASSETS)
        return read_item_on_sample_grids(item, samples)

    return with_mpc_rate_limit_retry(read, f"exact-grid raster read {item.id}")
