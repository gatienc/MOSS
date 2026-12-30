"""Download 1-year Sentinel-2 L2A time series for the Morocco tree-crown blocks.

Reads the vector block boundaries (``bound.gpkg``) and crown counts (``crowns.gpkg``) directly
from ``morocco_train_20261112_split.zip`` (or an extracted directory), excludes exact duplicate
empty bounds (e.g. ``b0098``, ``b0102``), pads each block by ``--context-m`` (default 320 m) on a
10 m-snapped grid in the dataset's native metric CRS (``ESRI:102022``), and downloads 10-band
Sentinel-2 L2A GeoTIFF frames (``B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12``) from
Microsoft Planetary Computer.

Temporal window modes (use one once label imagery acquisition dates are known):

1. Fixed calendar year for all blocks::

       uv run --group download python -m scripts.download_morocco_s2 --year 2025 --dry-run
       uv run --group download python -m scripts.download_morocco_s2 --year 2025

2. Explicit global date range::

       uv run --group download python -m scripts.download_morocco_s2 \\
           --start-date 2024-06-01 --end-date 2025-05-31

3. Per-block / per-``tile_2km`` / per-``origin`` CSV of acquisition dates (export a template
   first, fill in ``acquisition_date`` or ``year``, then download)::

       uv run --group download python -m scripts.download_morocco_s2 \\
           --export-dates-template data/morocco_dates_template.csv
       uv run --group download python -m scripts.download_morocco_s2 \\
           --dates-csv data/morocco_dates.csv --window-mode centered --duration-days 182

Resumable: frames are staged under ``<out-dir>/.incomplete/<bound_id>/`` and promoted to
``<out-dir>/<bound_id>/`` with an atomic ``manifest.json`` written last as completeness marker.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import pandas as pd
from shapely import normalize, wkb
from shapely.geometry import box, shape
from tqdm import tqdm

from scripts._mpc_s2 import (
    GRID_STRATEGY,
    MPC_STAC_URL,
    PROCESSING_BASELINE_STRATEGY,
    S2_ASSETS,
    S2_COLLECTION,
    SAME_DATE_STRATEGY,
    S2Sample,
    assess_frame,
    atomic_write_json,
    download_item_on_sample_grids,
    frame_file_is_valid,
    frame_pair_exists,
    frame_provenance_path,
    newest_processing_baseline_items,
    parse_day,
    sample_grid,
    select_closest_dates,
    select_evenly_spaced_dates,
    selected_item_provenance,
    to_lonlat,
    with_mpc_rate_limit_retry,
    write_frame,
)

DEFAULT_SOURCE_PATH = Path("/home/gatienc/morroco_trees/morocco_train_20261112_split.zip")
DEFAULT_CUTLINES_GPKG = Path(
    "/home/gatienc/morroco_trees/Morocco_102022_GE01-QB02-WV02-WV03_merged_cutlines.gpkg"
)
DEFAULT_OUT_DIR = Path("data/Morocco-S2-TS")
DEFAULT_RESOLUTION_M = 10.0
DEFAULT_CONTEXT_M = 320.0
DEFAULT_DURATION_DAYS = 182
DEFAULT_TRAILING_DAYS = 365
DEFAULT_MIN_S2_START = date(2015, 7, 1)
DEFAULT_MAX_FRAMES = 40
DEFAULT_MAX_CLOUD_COVER = 40.0

WindowMode = Literal["centered", "trailing", "calendar_year"]
FrameSelection = Literal["evenly_spaced", "closest"]

_TILE_2KM_RE = re.compile(r"(?:^|[^0-9])(\d{2,3}_\d{3})_2km_(-?\d+)_(-?\d+)")
_KNOWN_TILE_TYPOS = {
    "86_083_2km_-1558_1923": "486_083_2km_-1558_1923",
}


@dataclass(frozen=True)
class MoroccoBlock:
    """Metadata and geometry bounds of one Morocco annotation block."""

    bound_id: str
    origin: str
    source_file: str
    tile_2km: str
    added_on: str
    bounds: tuple[float, float, float, float]
    crs_wkt: str
    area_ha: float
    num_crowns: int
    geom_wkb: bytes


def extract_tile_2km(origin: str, source_file: str) -> str:
    """Extract normalized 2 km tile identifier from ``origin`` or ``source_file``."""
    for text in (source_file, origin):
        if not text:
            continue
        match = _TILE_2KM_RE.search(text)
        if match:
            raw = f"{match.group(1)}_2km_{match.group(2)}_{match.group(3)}"
            return _KNOWN_TILE_TYPOS.get(raw, raw)
    return ""


def snap_bounds_to_grid(
    bounds: tuple[float, float, float, float],
    *,
    context_m: float = DEFAULT_CONTEXT_M,
    resolution: float = DEFAULT_RESOLUTION_M,
) -> tuple[float, float, float, float]:
    """Expand ``bounds`` outward by ``context_m`` and snap to integer ``resolution`` multiples."""
    if context_m < 0:
        raise ValueError(f"context_m must be non-negative, got {context_m}")
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    minx, miny, maxx, maxy = bounds
    return (
        math.floor((minx - context_m) / resolution) * resolution,
        math.floor((miny - context_m) / resolution) * resolution,
        math.ceil((maxx + context_m) / resolution) * resolution,
        math.ceil((maxy + context_m) / resolution) * resolution,
    )


def _clean_str(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "<na>"} else text


def load_morocco_blocks(
    source_path: Path, *, include_duplicates: bool = False
) -> tuple[list[MoroccoBlock], list[str]]:
    """Load Morocco blocks from a split ZIP archive or extracted directory.

    Returns ``(kept_blocks, skipped_duplicate_ids)``. Exact duplicate empty bounds (zero crowns
    with an identical boundary geometry to a non-empty block, such as ``b0098`` and ``b0102``)
    are excluded unless ``include_duplicates`` is true.
    """
    if not source_path.exists():
        raise FileNotFoundError(f"Morocco dataset not found: {source_path}")

    blocks: list[MoroccoBlock] = []
    if source_path.is_file() and source_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(source_path) as archive:
            bound_entries = sorted(
                name for name in archive.namelist() if name.endswith("/bound.gpkg")
            )
            crown_entries = {
                name.rsplit("/", 1)[0]: name
                for name in archive.namelist()
                if name.endswith("/crowns.gpkg")
            }
        zip_resolved = source_path.resolve()
        for entry in bound_entries:
            folder = entry.rsplit("/", 1)[0]
            bound_gdf = gpd.read_file(f"/vsizip/{zip_resolved}/{entry}")
            crown_entry = crown_entries.get(folder)
            num_crowns = (
                len(gpd.read_file(f"/vsizip/{zip_resolved}/{crown_entry}", ignore_geometry=True))
                if crown_entry
                else 0
            )
            blocks.append(_block_from_gdf(bound_gdf, folder.rsplit("/", 1)[-1], num_crowns))
    elif source_path.is_dir():
        for bound_path in sorted(source_path.rglob("bound.gpkg")):
            bound_gdf = gpd.read_file(bound_path)
            crowns_path = bound_path.parent / "crowns.gpkg"
            num_crowns = (
                len(gpd.read_file(crowns_path, ignore_geometry=True))
                if crowns_path.exists()
                else 0
            )
            blocks.append(_block_from_gdf(bound_gdf, bound_path.parent.name, num_crowns))
    else:
        raise ValueError(f"Expected a .zip file or directory, got: {source_path}")

    if not blocks:
        raise ValueError(f"No bound.gpkg files found in {source_path}")

    if include_duplicates:
        return blocks, []

    non_empty_geoms = {block.geom_wkb for block in blocks if block.num_crowns > 0}
    kept: list[MoroccoBlock] = []
    skipped: list[str] = []
    for block in blocks:
        if block.num_crowns == 0 and block.geom_wkb in non_empty_geoms:
            skipped.append(block.bound_id)
        else:
            kept.append(block)
    return kept, skipped


def _block_from_gdf(
    bound_gdf: gpd.GeoDataFrame, fallback_id: str, num_crowns: int
) -> MoroccoBlock:
    if bound_gdf.empty:
        raise ValueError(f"Empty bound.gpkg for {fallback_id}")
    if bound_gdf.crs is None:
        raise ValueError(f"Missing CRS in bound.gpkg for {fallback_id}")
    row = bound_gdf.iloc[0]
    geom = bound_gdf.geometry.union_all()
    bound_id = _clean_str(row.get("bound_id")) or fallback_id
    origin = _clean_str(row.get("origin"))
    source_file = _clean_str(row.get("source_file"))
    added_on = _clean_str(row.get("added_on"))
    minx, miny, maxx, maxy = geom.bounds
    return MoroccoBlock(
        bound_id=bound_id,
        origin=origin,
        source_file=source_file,
        tile_2km=extract_tile_2km(origin, source_file),
        added_on=added_on,
        bounds=(float(minx), float(miny), float(maxx), float(maxy)),
        crs_wkt=bound_gdf.crs.to_wkt(),
        area_ha=float(geom.area / 1e4),
        num_crowns=int(num_crowns),
        geom_wkb=normalize(geom).wkb,
    )


@dataclass(frozen=True)
class CutlineMatch:
    """Cutline acquisition metadata matched spatially to one Morocco block."""

    acquisition_date: date
    sensor: str
    resolution_m: float
    dominant_frac: float
    num_cutlines: int
    date_span_days: int
    cutlines: tuple[dict[str, Any], ...]


def match_blocks_to_cutlines(
    blocks: list[MoroccoBlock], cutlines_path: Path
) -> dict[str, CutlineMatch]:
    """Intersect Morocco blocks with a VHR cutlines GPKG and return per-block date metadata."""
    if not cutlines_path.exists():
        raise FileNotFoundError(f"Cutlines file not found: {cutlines_path}")
    if not blocks:
        return {}

    blocks_gdf = gpd.GeoDataFrame(
        {
            "bound_id": [b.bound_id for b in blocks],
            "block_area_m2": [b.area_ha * 1e4 for b in blocks],
            "geometry": [wkb.loads(b.geom_wkb) for b in blocks],
        }
    )
    blocks_gdf.set_crs(blocks[0].crs_wkt, inplace=True)
    cutlines = gpd.read_file(
        cutlines_path, columns=["IMAGENAME", "SENSOR", "ACQDATE", "RESOLUTION", "geometry"]
    )
    if cutlines.crs != blocks_gdf.crs:
        cutlines = cutlines.to_crs(blocks_gdf.crs)

    overlay = gpd.overlay(blocks_gdf, cutlines, how="intersection")
    if overlay.empty:
        raise ValueError(f"No blocks intersected cutlines in {cutlines_path}")

    overlay["inter_area"] = overlay.geometry.area
    overlay["coverage_frac"] = overlay["inter_area"] / overlay["block_area_m2"]
    overlay["acq_day"] = pd.to_datetime(overlay["ACQDATE"]).dt.date

    matches: dict[str, CutlineMatch] = {}
    for bound_id, group in overlay.groupby("bound_id"):
        ordered = group.sort_values("inter_area", ascending=False)
        dom = ordered.iloc[0]
        acq_days = [d for d in ordered["acq_day"].tolist() if pd.notna(d)]
        span_days = (max(acq_days) - min(acq_days)).days if acq_days else 0
        entries = tuple(
            {
                "acq_date": row["acq_day"].isoformat(),
                "sensor": _clean_str(row["SENSOR"]),
                "resolution_m": float(row["RESOLUTION"]),
                "coverage_frac": round(float(row["coverage_frac"]), 4),
                "image_name": _clean_str(row["IMAGENAME"]),
            }
            for _, row in ordered.iterrows()
        )
        matches[str(bound_id)] = CutlineMatch(
            acquisition_date=dom["acq_day"],
            sensor=_clean_str(dom["SENSOR"]),
            resolution_m=float(dom["RESOLUTION"]),
            dominant_frac=float(dom["coverage_frac"]),
            num_cutlines=len(entries),
            date_span_days=span_days,
            cutlines=entries,
        )

    missing = [b.bound_id for b in blocks if b.bound_id not in matches]
    if missing:
        raise ValueError(
            f"{len(missing)} block(s) had no intersection with {cutlines_path}: {missing[:10]}"
        )
    return matches


@dataclass(frozen=True)
class TemporalWindow:
    """Resolved Sentinel-2 search window and anchor date for one block."""

    start: date
    end: date
    anchor: date
    protocol: str
    acquisition_date: date | None = None
    temporal_offset_days: int = 0
    clamped: bool = False


def _calendar_year_window(year: int) -> TemporalWindow:
    return TemporalWindow(
        start=date(year, 1, 1),
        end=date(year, 12, 31),
        anchor=date(year, 7, 2),
        protocol="fixed_calendar_year",
    )


def clamp_temporal_window(window: TemporalWindow, *, min_s2_start: date | None) -> TemporalWindow:
    """Shift a pre-Sentinel-2 window forward to ``min_s2_start``, tagging offset days."""
    acq = window.acquisition_date or window.anchor
    start, end = window.start, window.end
    clamped = False
    if min_s2_start is not None and start < min_s2_start:
        span_days = (end - start).days
        start = min_s2_start
        end = min_s2_start + timedelta(days=span_days)
        clamped = True

    if acq < start:
        offset_days = (start - acq).days
    elif acq > end:
        offset_days = (end - acq).days
    else:
        offset_days = 0

    return TemporalWindow(
        start=start,
        end=end,
        anchor=window.anchor if not clamped else start + (end - start) // 2,
        protocol=f"{window.protocol}_clamped" if clamped else window.protocol,
        acquisition_date=window.acquisition_date,
        temporal_offset_days=offset_days,
        clamped=clamped,
    )


def _anchor_window(
    anchor: date,
    *,
    window_mode: WindowMode,
    duration_days: int,
    trailing_days: int = DEFAULT_TRAILING_DAYS,
    min_s2_start: date | None = None,
) -> TemporalWindow:
    if window_mode == "calendar_year":
        base = TemporalWindow(
            start=date(anchor.year, 1, 1),
            end=date(anchor.year, 12, 31),
            anchor=anchor,
            protocol="acquisition_calendar_year",
            acquisition_date=anchor,
        )
    elif window_mode == "trailing":
        base = TemporalWindow(
            start=anchor - timedelta(days=trailing_days),
            end=anchor,
            anchor=anchor,
            protocol=f"trailing_{trailing_days}d",
            acquisition_date=anchor,
        )
    else:
        base = TemporalWindow(
            start=anchor - timedelta(days=duration_days),
            end=anchor + timedelta(days=duration_days),
            anchor=anchor,
            protocol=f"centered_pm_{duration_days}d",
            acquisition_date=anchor,
        )
    return clamp_temporal_window(base, min_s2_start=min_s2_start)


def export_dates_template(
    blocks: list[MoroccoBlock],
    path: Path,
    *,
    cutline_matches: dict[str, CutlineMatch] | None = None,
    window_mode: WindowMode = "trailing",
    duration_days: int = DEFAULT_DURATION_DAYS,
    trailing_days: int = DEFAULT_TRAILING_DAYS,
    min_s2_start: date | None = DEFAULT_MIN_S2_START,
) -> None:
    """Write a CSV of all unique blocks (blank template, or prefilled from cutlines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "bound_id",
        "tile_2km",
        "origin",
        "source_file",
        "area_ha",
        "num_crowns",
        "sensor",
        "vhr_resolution_m",
        "dominant_cutline_frac",
        "num_cutlines",
        "cutline_date_span_days",
        "acquisition_date",
        "year",
        "start_date",
        "end_date",
        "temporal_offset_days",
        "window_clamped",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for block in blocks:
            match = cutline_matches.get(block.bound_id) if cutline_matches else None
            win = (
                _anchor_window(
                    match.acquisition_date,
                    window_mode=window_mode,
                    duration_days=duration_days,
                    trailing_days=trailing_days,
                    min_s2_start=min_s2_start,
                )
                if match
                else None
            )
            writer.writerow(
                {
                    "bound_id": block.bound_id,
                    "tile_2km": block.tile_2km,
                    "origin": block.origin,
                    "source_file": block.source_file,
                    "area_ha": f"{block.area_ha:.4f}",
                    "num_crowns": block.num_crowns,
                    "sensor": match.sensor if match else "",
                    "vhr_resolution_m": f"{match.resolution_m:g}" if match else "",
                    "dominant_cutline_frac": f"{match.dominant_frac:.4f}" if match else "",
                    "num_cutlines": match.num_cutlines if match else "",
                    "cutline_date_span_days": match.date_span_days if match else "",
                    "acquisition_date": match.acquisition_date.isoformat() if match else "",
                    "year": match.acquisition_date.year if match else "",
                    "start_date": win.start.isoformat() if win else "",
                    "end_date": win.end.isoformat() if win else "",
                    "temporal_offset_days": win.temporal_offset_days if win else "",
                    "window_clamped": win.clamped if win else "",
                }
            )


def _parse_csv_row_window(
    row: Mapping[Any, Any],
    *,
    window_mode: WindowMode,
    duration_days: int,
    trailing_days: int = DEFAULT_TRAILING_DAYS,
    min_s2_start: date | None = None,
) -> TemporalWindow | None:
    start_str = _clean_str(row.get("start_date"))
    end_str = _clean_str(row.get("end_date"))
    if start_str or end_str:
        if not (start_str and end_str):
            raise ValueError(
                f"Both start_date and end_date are required when either is set: {row}"
            )
        start = parse_day(start_str)
        end = parse_day(end_str)
        if end < start:
            raise ValueError(f"end_date ({end}) precedes start_date ({start}): {row}")
        acq_str = _clean_str(row.get("acquisition_date") or row.get("date"))
        acq = parse_day(acq_str) if acq_str else None
        anchor = acq if acq is not None else start + (end - start) // 2
        return clamp_temporal_window(
            TemporalWindow(
                start=start,
                end=end,
                anchor=anchor,
                protocol="explicit_csv_window",
                acquisition_date=acq,
            ),
            min_s2_start=min_s2_start,
        )

    acq_str = _clean_str(row.get("acquisition_date") or row.get("date"))
    if acq_str:
        return _anchor_window(
            parse_day(acq_str),
            window_mode=window_mode,
            duration_days=duration_days,
            trailing_days=trailing_days,
            min_s2_start=min_s2_start,
        )

    year_str = _clean_str(row.get("year"))
    if year_str:
        return clamp_temporal_window(
            _calendar_year_window(int(float(year_str))), min_s2_start=min_s2_start
        )

    return None


def load_dates_csv(
    csv_path: Path,
    *,
    window_mode: WindowMode,
    duration_days: int,
    trailing_days: int = DEFAULT_TRAILING_DAYS,
    min_s2_start: date | None = None,
) -> dict[str, dict[str, TemporalWindow]]:
    """Index per-``bound_id``, per-``tile_2km``, and per-``origin`` windows from a CSV file."""
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    key_cols = [col for col in ("bound_id", "tile_2km", "origin") if col in df.columns]
    if not key_cols:
        raise ValueError(
            f"Dates CSV {csv_path} must include at least one key column: bound_id, tile_2km, origin"
        )
    indexed: dict[str, dict[str, TemporalWindow]] = {"bound_id": {}, "tile_2km": {}, "origin": {}}
    for row in df.to_dict(orient="records"):
        window = _parse_csv_row_window(
            row,
            window_mode=window_mode,
            duration_days=duration_days,
            trailing_days=trailing_days,
            min_s2_start=min_s2_start,
        )
        if window is None:
            continue
        # Bind each row to its most specific populated key (bound_id > tile_2km > origin)
        # so per-block rows in an exported template never collide on shared origin/tile values.
        bound_key = next(
            ((key, _clean_str(row.get(key))) for key in key_cols if _clean_str(row.get(key))),
            None,
        )
        if bound_key is None:
            continue
        key, value = bound_key
        existing = indexed[key].get(value)
        if existing is not None and existing != window:
            raise ValueError(
                f"Conflicting windows for {key}={value!r} in {csv_path}: {existing} vs {window}"
            )
        indexed[key][value] = window
    return indexed


def resolve_block_window(
    block: MoroccoBlock,
    *,
    year: int | None,
    start_date: date | None,
    end_date: date | None,
    dates_index: dict[str, dict[str, TemporalWindow]] | None,
    default_year: int | None,
    cutline_matches: dict[str, CutlineMatch] | None = None,
    window_mode: WindowMode = "trailing",
    duration_days: int = DEFAULT_DURATION_DAYS,
    trailing_days: int = DEFAULT_TRAILING_DAYS,
    min_s2_start: date | None = None,
) -> TemporalWindow:
    """Resolve the 1-year Sentinel-2 search window for one Morocco block."""
    if cutline_matches is not None and block.bound_id in cutline_matches:
        return _anchor_window(
            cutline_matches[block.bound_id].acquisition_date,
            window_mode=window_mode,
            duration_days=duration_days,
            trailing_days=trailing_days,
            min_s2_start=min_s2_start,
        )

    if dates_index is not None:
        for key, value in (
            ("bound_id", block.bound_id),
            ("tile_2km", block.tile_2km),
            ("origin", block.origin),
        ):
            if value and value in dates_index[key]:
                return dates_index[key][value]
        if default_year is not None:
            return clamp_temporal_window(
                _calendar_year_window(default_year), min_s2_start=min_s2_start
            )
        raise ValueError(
            f"No date entry matched block {block.bound_id} "
            f"(tile_2km={block.tile_2km!r}, origin={block.origin!r}); "
            "add it to --dates-csv or pass --default-year"
        )

    if start_date is not None and end_date is not None:
        return clamp_temporal_window(
            TemporalWindow(
                start=start_date,
                end=end_date,
                anchor=start_date + (end_date - start_date) // 2,
                protocol="explicit_global_window",
            ),
            min_s2_start=min_s2_start,
        )
    if year is not None:
        return clamp_temporal_window(_calendar_year_window(year), min_s2_start=min_s2_start)
    raise ValueError("Provide --cutlines-gpkg, --dates-csv, --year, or --start-date/--end-date")


def build_samples(
    blocks: list[MoroccoBlock],
    *,
    out_dir: Path,
    context_m: float,
    resolution: float,
    year: int | None,
    start_date: date | None,
    end_date: date | None,
    dates_index: dict[str, dict[str, TemporalWindow]] | None,
    default_year: int | None,
    limit: int,
    overwrite: bool,
    cutline_matches: dict[str, CutlineMatch] | None = None,
    window_mode: WindowMode = "trailing",
    duration_days: int = DEFAULT_DURATION_DAYS,
    trailing_days: int = DEFAULT_TRAILING_DAYS,
    min_s2_start: date | None = None,
) -> tuple[list[S2Sample], int]:
    """Convert Morocco blocks into download-ready ``S2Sample`` targets, skipping complete ones."""
    samples: list[S2Sample] = []
    skipped_complete = 0
    for block in blocks:
        block_out = out_dir / block.bound_id
        if not overwrite and (block_out / "manifest.json").exists():
            skipped_complete += 1
            continue
        window = resolve_block_window(
            block,
            year=year,
            start_date=start_date,
            end_date=end_date,
            dates_index=dates_index,
            default_year=default_year,
            cutline_matches=cutline_matches,
            window_mode=window_mode,
            duration_days=duration_days,
            trailing_days=trailing_days,
            min_s2_start=min_s2_start,
        )
        snapped_bounds = snap_bounds_to_grid(
            block.bounds, context_m=context_m, resolution=resolution
        )
        match = cutline_matches.get(block.bound_id) if cutline_matches else None
        meta_items: list[tuple[str, Any]] = [
            ("bound_bounds", block.bounds),
            ("context_m", context_m),
            ("origin", block.origin),
            ("tile_2km", block.tile_2km),
            ("source_file", block.source_file),
            ("area_ha", round(block.area_ha, 4)),
            ("num_crowns", block.num_crowns),
            ("temporal_protocol", window.protocol),
            (
                "acquisition_date",
                window.acquisition_date.isoformat() if window.acquisition_date else None,
            ),
            ("temporal_offset_days", window.temporal_offset_days),
            ("window_clamped", window.clamped),
        ]
        if match is not None:
            meta_items.extend(
                [
                    ("sensor", match.sensor),
                    ("vhr_resolution_m", match.resolution_m),
                    ("dominant_cutline_frac", round(match.dominant_frac, 4)),
                    ("num_cutlines", match.num_cutlines),
                    ("cutline_date_span_days", match.date_span_days),
                    ("cutlines", list(match.cutlines)),
                ]
            )
        samples.append(
            S2Sample(
                id=block.bound_id,
                bounds=snapped_bounds,
                crs_wkt=block.crs_wkt,
                resolution=resolution,
                window_start=window.start,
                window_end=window.end,
                anchor=window.anchor,
                out_dir=block_out,
                tmp_dir=out_dir / ".incomplete" / block.bound_id,
                source_meta=tuple(meta_items),
            )
        )
        if limit and len(samples) == limit:
            break
    return samples, skipped_complete


def _select_frames(
    frame_names: list[str],
    *,
    anchor: date,
    max_frames: int,
    frame_selection: FrameSelection,
) -> list[str]:
    if frame_selection == "closest":
        return select_closest_dates(frame_names, anchor, max_frames)
    return select_evenly_spaced_dates(frame_names, max_frames)


def _run_settings(sample: S2Sample, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "grid_strategy": GRID_STRATEGY,
        "same_date_strategy": SAME_DATE_STRATEGY,
        "processing_baseline_strategy": PROCESSING_BASELINE_STRATEGY,
        "resolution_m": sample.resolution,
        "bounds": list(sample.bounds),
        "window_start": sample.window_start.isoformat(),
        "window_end": sample.window_end.isoformat(),
        "anchor": sample.anchor.isoformat(),
        "max_frames": args.max_frames,
        "frame_selection": args.frame_selection,
        "max_cloud_cover": args.max_cloud_cover,
        "max_nodata_fraction": args.max_nodata_fraction,
    }


def _prepare_sample_staging(sample: S2Sample, args: argparse.Namespace) -> None:
    """Resume matching run settings or require ``--overwrite`` to rebuild existing output."""
    expected = _run_settings(sample, args)
    state_path = sample.tmp_dir / "state.json"
    if not args.overwrite and state_path.exists():
        if json.loads(state_path.read_text()) != expected:
            raise ValueError(
                f"Staging settings differ for {sample.tmp_dir}; delete it or pass --overwrite"
            )
        return

    has_existing = any(
        directory.exists()
        and (
            any(directory.glob("*.tif"))
            or any(directory.glob("*.provenance.json"))
            or (directory / "manifest.json").exists()
        )
        for directory in (sample.tmp_dir, sample.out_dir)
    )
    if has_existing and not args.overwrite:
        raise ValueError(
            f"Existing untracked output for {sample.id}; delete {sample.tmp_dir} and "
            f"{sample.out_dir} or pass --overwrite"
        )
    if args.overwrite:
        for directory in (sample.tmp_dir, sample.out_dir):
            if directory.exists():
                for frame in directory.glob("*.tif"):
                    frame.unlink()
                for provenance in directory.glob("*.provenance.json"):
                    provenance.unlink()
        (sample.out_dir / "manifest.json").unlink(missing_ok=True)
        shutil.rmtree(sample.tmp_dir, ignore_errors=True)
    atomic_write_json(state_path, expected)


def download_block(
    catalog: Any, group: list[S2Sample], args: argparse.Namespace
) -> tuple[int, int, int]:
    """Download and promote all Sentinel-2 frames for one spatial cell of Morocco blocks."""
    first = group[0]
    for sample in group:
        _prepare_sample_staging(sample, args)

    cell_bounds = (
        min(s.bounds[0] for s in group),
        min(s.bounds[1] for s in group),
        max(s.bounds[2] for s in group),
        max(s.bounds[3] for s in group),
    )
    min_start = min(s.window_start for s in group)
    max_end = max(s.window_end for s in group)
    query = {"eo:cloud_cover": {"lte": args.max_cloud_cover}}

    discovery: list[Any] = with_mpc_rate_limit_retry(
        lambda: list(
            catalog.search(
                collections=[S2_COLLECTION],
                bbox=to_lonlat(cell_bounds, first.crs_wkt),
                datetime=f"{min_start.isoformat()}/{max_end.isoformat()}",
                query=query,
            ).items()
        ),
        f"STAC search {min_start}/{max_end}",
    )
    if not discovery:
        return 0, 0, 0
    discovery = newest_processing_baseline_items(discovery)

    items_by_date: dict[str, list[Any]] = {}
    for item in discovery:
        date_str = item.datetime.date().strftime("%Y%m%d")
        items_by_date.setdefault(date_str, []).append(item)
    dates = sorted(items_by_date)

    written = 0
    rejected = 0
    for sample in group:
        for directory in (sample.tmp_dir, sample.out_dir):
            if directory.exists():
                for frame in directory.glob("*.tif"):
                    if not frame_pair_exists(frame) or not frame_file_is_valid(
                        frame, args.max_nodata_fraction
                    ):
                        frame.unlink()
                        frame_provenance_path(frame).unlink(missing_ok=True)
                        rejected += 1
                frame_names = {frame.stem for frame in directory.glob("*.tif")}
                for provenance in directory.glob("*.provenance.json"):
                    if provenance.name.removesuffix(".provenance.json") not in frame_names:
                        provenance.unlink()

    sample_footprints = {
        sample: box(*to_lonlat(sample.bounds, sample.crs_wkt)) for sample in group
    }
    for date_str in dates:
        current = parse_day(date_str)
        unresolved = [
            sample
            for sample in group
            if sample.window_start <= current <= sample.window_end
            and not (
                frame_pair_exists(sample.tmp_dir / f"{date_str}.tif")
                or frame_pair_exists(sample.out_dir / f"{date_str}.tif")
            )
        ]
        if not unresolved:
            continue
        candidates = sorted(
            items_by_date[date_str],
            key=lambda item: (item.properties["eo:cloud_cover"], item.id),
        )
        for item in candidates:
            item_footprint = shape(item.geometry)
            covered = [
                sample
                for sample in unresolved
                if item_footprint.intersects(sample_footprints[sample])
            ]
            if not covered:
                continue
            crops = download_item_on_sample_grids(item, covered)
            accepted: set[S2Sample] = set()
            for sample, crop in crops.items():
                quality = assess_frame(crop, args.max_nodata_fraction)
                if quality.invalid:
                    rejected += 1
                    continue
                frame_path = sample.tmp_dir / f"{date_str}.tif"
                write_frame(frame_path, crop, sample)
                atomic_write_json(
                    frame_provenance_path(frame_path), selected_item_provenance(item)
                )
                written += 1
                accepted.add(sample)
            unresolved = [sample for sample in unresolved if sample not in accepted]
            if not unresolved:
                break

    for sample in group:
        sample.out_dir.mkdir(parents=True, exist_ok=True)
        allowed_names = {
            f"{d}.tif" for d in dates if sample.window_start <= parse_day(d) <= sample.window_end
        }
        for directory in (sample.tmp_dir, sample.out_dir):
            if directory.exists():
                for frame in directory.glob("*.tif"):
                    if frame.name not in allowed_names:
                        frame.unlink()
                        frame_provenance_path(frame).unlink(missing_ok=True)
        candidate_names = [
            name
            for name in allowed_names
            if frame_pair_exists(sample.tmp_dir / name) or frame_pair_exists(sample.out_dir / name)
        ]
        frames = _select_frames(
            candidate_names,
            anchor=sample.anchor,
            max_frames=args.max_frames,
            frame_selection=args.frame_selection,
        )
        selected_names = set(frames)
        for directory in (sample.tmp_dir, sample.out_dir):
            if directory.exists():
                for frame in directory.glob("*.tif"):
                    if frame.name not in selected_names:
                        frame.unlink()
                        frame_provenance_path(frame).unlink(missing_ok=True)
        if sample.tmp_dir.exists():
            for frame in sample.tmp_dir.glob("*.tif"):
                frame.replace(sample.out_dir / frame.name)
                frame_provenance_path(frame).replace(
                    frame_provenance_path(sample.out_dir / frame.name)
                )
            shutil.rmtree(sample.tmp_dir)

        frames = [name for name in frames if frame_pair_exists(sample.out_dir / name)]
        frame_provenance = {
            name: json.loads(frame_provenance_path(sample.out_dir / name).read_text())
            for name in frames
        }
        manifest_path = sample.out_dir / "manifest.json"
        if frames:
            record = asdict(sample)
            record.pop("tmp_dir")
            record.pop("source_meta")
            _, width, height = sample_grid(sample)
            atomic_write_json(
                manifest_path,
                {
                    **record,
                    **dict(sample.source_meta),
                    "out_dir": str(sample.out_dir),
                    "width": width,
                    "height": height,
                    "assets": list(S2_ASSETS),
                    **_run_settings(sample, args),
                    "frames": frames,
                    "frame_provenance": frame_provenance,
                },
            )
            for name in frames:
                frame_provenance_path(sample.out_dir / name).unlink()
        else:
            manifest_path.unlink(missing_ok=True)
    return len(discovery), written, rejected


def trim_existing_series(
    out_dir: Path, max_frames: int, frame_selection: FrameSelection
) -> tuple[int, int]:
    """Cap existing manifest-bearing series locally without STAC access."""
    trimmed_samples = 0
    removed_frames = 0
    for manifest_path in sorted(out_dir.rglob("manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        frame_names = sorted(manifest["frames"])
        if len(frame_names) <= max_frames:
            continue
        selected = _select_frames(
            frame_names,
            anchor=parse_day(manifest["anchor"]),
            max_frames=max_frames,
            frame_selection=frame_selection,
        )
        for name in set(frame_names) - set(selected):
            (manifest_path.parent / name).unlink(missing_ok=True)
            removed_frames += 1
        manifest["frames"] = selected
        if "frame_provenance" in manifest:
            manifest["frame_provenance"] = {
                name: manifest["frame_provenance"][name] for name in selected
            }
        manifest["max_frames"] = max_frames
        manifest["frame_selection"] = frame_selection
        atomic_write_json(manifest_path, manifest)
        trimmed_samples += 1
    return trimmed_samples, removed_frames


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the Morocco yearly S2-TS downloader."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
        help="Path to morocco_train_20261112_split.zip or an extracted split directory.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--cutlines-gpkg",
        type=Path,
        default=None,
        help=(
            "VHR cutlines GPKG with ACQDATE/SENSOR/RESOLUTION columns (e.g. "
            f"{DEFAULT_CUTLINES_GPKG}) to resolve per-block acquisition dates spatially."
        ),
    )
    parser.add_argument(
        "--min-s2-start",
        type=str,
        default=DEFAULT_MIN_S2_START.isoformat(),
        help=(
            "Earliest Sentinel-2 search start date (YYYY-MM-DD; 'none' disables clamping). "
            "Windows starting earlier are shifted forward to start here, keeping the same "
            "length and recording temporal_offset_days in manifest.json."
        ),
    )
    parser.add_argument(
        "--export-dates-template",
        type=Path,
        default=None,
        help=(
            "Write a CSV of all unique Morocco blocks (prefilled when --cutlines-gpkg is set), "
            "then exit."
        ),
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Download one fixed calendar year (YYYY-01-01 to YYYY-12-31) for all blocks.",
    )
    parser.add_argument(
        "--start-date", type=str, default=None, help="Global start date YYYY-MM-DD."
    )
    parser.add_argument("--end-date", type=str, default=None, help="Global end date YYYY-MM-DD.")
    parser.add_argument(
        "--dates-csv",
        type=Path,
        default=None,
        help="CSV with per-block/tile_2km/origin acquisition_date, year, or start_date/end_date.",
    )
    parser.add_argument(
        "--default-year",
        type=int,
        default=None,
        help="Optional fallback calendar year for blocks omitted from --dates-csv.",
    )
    parser.add_argument(
        "--window-mode",
        choices=("centered", "trailing", "calendar_year"),
        default="trailing",
        help=(
            "How to convert acquisition_date into a 1-year window: "
            "trailing ([date-trailing_days, date], default), "
            "centered ([date-duration_days, date+duration_days]), "
            "or calendar_year (Jan 1 - Dec 31 of acquisition year)."
        ),
    )
    parser.add_argument(
        "--duration-days",
        type=int,
        default=DEFAULT_DURATION_DAYS,
        help="Half-window in days for centered mode (182 -> 365-day window).",
    )
    parser.add_argument(
        "--trailing-days",
        type=int,
        default=DEFAULT_TRAILING_DAYS,
        help="Window length in days for trailing mode (default: 365).",
    )
    parser.add_argument(
        "--context-m",
        type=float,
        default=DEFAULT_CONTEXT_M,
        help="Minimum Sentinel-2 context padding around each block's bound.gpkg (metres).",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=DEFAULT_RESOLUTION_M,
        help="Sentinel-2 output grid resolution in metres (default: 10.0).",
    )
    parser.add_argument("--max-cloud-cover", type=float, default=DEFAULT_MAX_CLOUD_COVER)
    parser.add_argument(
        "--max-nodata-fraction",
        type=float,
        default=0.0,
        help="Reject frames above this fraction of spatial pixels with invalid bands (default 0.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help="Maximum valid temporal frames kept per block (0 = keep all valid frames).",
    )
    parser.add_argument(
        "--frame-selection",
        choices=("evenly_spaced", "closest"),
        default="evenly_spaced",
        help=(
            "How to cap valid frames when more than --max-frames exist: evenly_spaced preserves "
            "all seasons across the year (recommended for dry climates); closest keeps dates "
            "nearest the anchor."
        ),
    )
    parser.add_argument("--block-km", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-duplicates", action="store_true")
    parser.add_argument(
        "--trim-existing",
        action="store_true",
        help="Cap existing manifest-bearing series locally without STAC access.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _group_samples(samples: list[S2Sample], block_km: int) -> list[list[S2Sample]]:
    """Group samples by spatial cell and start year so mixed-year blocks keep tight STAC queries."""
    block_m = block_km * 1000
    groups: dict[tuple[str, int, int, int, int], list[S2Sample]] = defaultdict(list)
    for sample in samples:
        groups[
            (
                sample.crs_wkt,
                round(sample.resolution * 1000),
                int(sample.bounds[0] // block_m),
                int(sample.bounds[1] // block_m),
                sample.window_start.year,
            )
        ].append(sample)
    return list(groups.values())


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.max_nodata_fraction <= 1.0:
        parser.error("--max-nodata-fraction must be between 0 and 1")
    if args.max_frames < 0:
        parser.error("--max-frames must be >= 0 (0 = unlimited)")
    if args.duration_days < 1 or args.trailing_days < 1:
        parser.error("--duration-days and --trailing-days must be positive")
    if (args.start_date is None) != (args.end_date is None):
        parser.error("--start-date and --end-date must be passed together")

    min_s2_start = (
        None
        if args.min_s2_start is None or args.min_s2_start.lower() in {"", "none"}
        else parse_day(args.min_s2_start)
    )

    if args.trim_existing:
        if args.max_frames < 1:
            parser.error("--trim-existing requires --max-frames >= 1")
        trimmed, removed = trim_existing_series(
            args.out_dir, args.max_frames, args.frame_selection
        )
        print(f"Trimmed {removed} frames across {trimmed} Morocco blocks.")
        return

    blocks, skipped_duplicates = load_morocco_blocks(
        args.source, include_duplicates=args.include_duplicates
    )
    if skipped_duplicates:
        print(f"Excluded {len(skipped_duplicates)} duplicate empty block(s): {skipped_duplicates}")

    cutline_matches = (
        match_blocks_to_cutlines(blocks, args.cutlines_gpkg) if args.cutlines_gpkg else None
    )

    if args.export_dates_template is not None:
        export_dates_template(
            blocks,
            args.export_dates_template,
            cutline_matches=cutline_matches,
            window_mode=args.window_mode,
            duration_days=args.duration_days,
            trailing_days=args.trailing_days,
            min_s2_start=min_s2_start,
        )
        print(f"Wrote dates CSV for {len(blocks)} blocks -> {args.export_dates_template}")
        return

    start_date = parse_day(args.start_date) if args.start_date else None
    end_date = parse_day(args.end_date) if args.end_date else None
    if start_date and end_date and end_date < start_date:
        parser.error(f"--end-date ({end_date}) precedes --start-date ({start_date})")

    dates_index = (
        load_dates_csv(
            args.dates_csv,
            window_mode=args.window_mode,
            duration_days=args.duration_days,
            trailing_days=args.trailing_days,
            min_s2_start=min_s2_start,
        )
        if args.dates_csv
        else None
    )
    if (
        cutline_matches is None
        and dates_index is None
        and args.year is None
        and start_date is None
    ):
        parser.error(
            "Specify --cutlines-gpkg PATH, --dates-csv PATH, --year YYYY, "
            "--start-date/--end-date, or --export-dates-template PATH"
        )

    samples, skipped_complete = build_samples(
        blocks,
        out_dir=args.out_dir,
        context_m=args.context_m,
        resolution=args.resolution,
        year=args.year,
        start_date=start_date,
        end_date=end_date,
        dates_index=dates_index,
        default_year=args.default_year,
        limit=args.limit,
        overwrite=args.overwrite,
        cutline_matches=cutline_matches,
        window_mode=args.window_mode,
        duration_days=args.duration_days,
        trailing_days=args.trailing_days,
        min_s2_start=min_s2_start,
    )
    groups = _group_samples(samples, args.block_km)
    total_px = sum(sample_grid(s)[1] * sample_grid(s)[2] for s in samples)
    est_frames = args.max_frames or 40
    est_gb = total_px * len(S2_ASSETS) * est_frames * 4 / (1024**3)
    clamped_count = sum(1 for s in samples if dict(s.source_meta).get("window_clamped"))
    window_summary = (
        f"{min(s.window_start for s in samples)}..{max(s.window_end for s in samples)}"
        if samples
        else "n/a"
    )
    print(
        f"Morocco S2-TS: {len(samples)} blocks to download ({skipped_complete} already complete, "
        f"{clamped_count} clamped to >={min_s2_start}) in {len(groups)} {args.block_km}km/yr "
        f"STAC cells | windows {window_summary} | context={args.context_m:.0f}m | "
        f"{total_px:,} S2 px (~{est_gb:.2f} GB raw f32 @ {est_frames} frames)"
    )
    if args.dry_run or not samples:
        return

    try:
        import pystac_client
    except ImportError as exc:
        raise ImportError(
            "pystac-client is required to download Sentinel-2 data; "
            "run with `uv run --group download ...`"
        ) from exc

    catalog = pystac_client.Client.open(MPC_STAC_URL)
    found = written = rejected = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download_block, catalog, group, args) for group in groups]
        for future in tqdm(as_completed(futures), total=len(futures), desc="cells"):
            items, frames, invalid = future.result()
            found += items
            written += frames
            rejected += invalid
    print(
        f"done. {found} S2 granules found; wrote {written} temporal frames; "
        f"rejected {rejected} invalid frames."
    )


if __name__ == "__main__":
    main()
