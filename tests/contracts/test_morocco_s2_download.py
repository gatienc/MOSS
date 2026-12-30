"""Contract tests for the Morocco yearly Sentinel-2 L2A time-series downloader."""

from __future__ import annotations

import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
from pyproj import CRS
from shapely.geometry import box
from shapely.geometry.polygon import orient

from scripts._mpc_s2 import (
    S2_ASSETS,
    assess_frame,
    harmonize_s2_baseline,
    mask_raw_fill_values,
    newest_processing_baseline_items,
    select_closest_dates,
    select_evenly_spaced_dates,
)
from scripts.download_morocco_s2 import (
    DEFAULT_MIN_S2_START,
    build_samples,
    export_dates_template,
    extract_tile_2km,
    load_dates_csv,
    load_morocco_blocks,
    main,
    match_blocks_to_cutlines,
    resolve_block_window,
    snap_bounds_to_grid,
)

AFRICA_ALBERS = CRS.from_proj4(
    "+proj=aea +lat_0=0 +lon_0=25 +lat_1=20 +lat_2=-23 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)


def _make_synthetic_morocco_zip(tmp_path: Path) -> Path:
    root = tmp_path / "morocco_split"
    blocks_spec = [
        ("b0000", "orig", "", box(-1600000, 1800000, -1599900, 1800100), 3),
        (
            "b0001",
            "486_083_2km_-1558_1923",
            "/lustre/.../86_083_2km_-1558_1923_pansharp_bounds_1.gpkg",
            box(-1558000, 1923000, -1557700, 1923200),
            5,
        ),
        # Exact duplicate empty bound of b0000 with opposite ring orientation (mirrors b0098/b0102)
        ("b0098", "orig", "", orient(box(-1600000, 1800000, -1599900, 1800100), sign=-1.0), 0),
    ]
    for bound_id, origin, source_file, geom, n_crowns in blocks_spec:
        block_dir = root / bound_id
        block_dir.mkdir(parents=True)
        bound_gdf = gpd.GeoDataFrame(
            {
                "bound_id": [bound_id],
                "origin": [origin],
                "source_file": [source_file],
                "added_on": ["2026-11-12"],
                "geometry": [geom],
            }
        )
        bound_gdf.set_crs(AFRICA_ALBERS, inplace=True)
        bound_gdf.to_file(block_dir / "bound.gpkg", driver="GPKG")
        cx, cy = geom.centroid.x, geom.centroid.y
        crowns = [box(cx + i * 5, cy, cx + i * 5 + 3, cy + 3) for i in range(n_crowns)]
        crowns_gdf = gpd.GeoDataFrame(
            {"source_file": [source_file] * n_crowns, "geometry": crowns}
        )
        crowns_gdf.set_crs(AFRICA_ALBERS, inplace=True)
        crowns_gdf.to_file(block_dir / "crowns.gpkg", driver="GPKG")

    zip_path = tmp_path / "morocco_synthetic.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for file_path in sorted(root.rglob("*")):
            if file_path.is_file():
                archive.write(file_path, file_path.relative_to(tmp_path))
    return zip_path


def test_snap_bounds_to_grid_applies_context_and_10m_alignment() -> None:
    snapped = snap_bounds_to_grid((-1558003.2, 1923001.7, -1557968.9, 1923024.1), context_m=320.0)
    assert snapped == (-1558330.0, 1922680.0, -1557640.0, 1923350.0)
    assert (snapped[2] - snapped[0]) % 10.0 == 0.0
    assert (snapped[3] - snapped[1]) % 10.0 == 0.0


def test_extract_tile_2km_fixes_known_typo() -> None:
    assert (
        extract_tile_2km("", "/lustre/.../86_083_2km_-1558_1923_bounds_1.gpkg")
        == "486_083_2km_-1558_1923"
    )
    assert extract_tile_2km("orig", "") == ""


def test_load_morocco_blocks_excludes_duplicate_empty_bounds(tmp_path: Path) -> None:
    zip_path = _make_synthetic_morocco_zip(tmp_path)
    blocks, skipped = load_morocco_blocks(zip_path)
    assert [b.bound_id for b in blocks] == ["b0000", "b0001"]
    assert skipped == ["b0098"]
    assert blocks[1].tile_2km == "486_083_2km_-1558_1923"

    all_blocks, skipped_none = load_morocco_blocks(zip_path, include_duplicates=True)
    assert len(all_blocks) == 3
    assert skipped_none == []


def test_dates_template_and_csv_resolution_modes(tmp_path: Path) -> None:
    zip_path = _make_synthetic_morocco_zip(tmp_path)
    blocks, _ = load_morocco_blocks(zip_path)

    template = tmp_path / "dates.csv"
    export_dates_template(blocks, template)
    lines = template.read_text().splitlines()
    assert len(lines) == 3  # header + 2 unique blocks

    # Fill per-block dates (centered acquisition_date for b0000, calendar year for b0001)
    csv_path = tmp_path / "filled.csv"
    csv_path.write_text(
        "bound_id,tile_2km,origin,acquisition_date,year,start_date,end_date\n"
        "b0000,,orig,2024-06-15,,,\n"
        ",486_083_2km_-1558_1923,, ,2023,,\n"
    )
    idx_centered = load_dates_csv(csv_path, window_mode="centered", duration_days=182)
    w0 = resolve_block_window(
        blocks[0],
        year=None,
        start_date=None,
        end_date=None,
        dates_index=idx_centered,
        default_year=None,
    )
    w1 = resolve_block_window(
        blocks[1],
        year=None,
        start_date=None,
        end_date=None,
        dates_index=idx_centered,
        default_year=None,
    )
    assert (w0.start, w0.end, w0.anchor) == (
        date(2023, 12, 16),
        date(2024, 12, 14),
        date(2024, 6, 15),
    )
    assert (w1.start, w1.end, w1.anchor) == (
        date(2023, 1, 1),
        date(2023, 12, 31),
        date(2023, 7, 2),
    )

    idx_trailing = load_dates_csv(csv_path, window_mode="trailing", duration_days=182)
    w0_trail = resolve_block_window(
        blocks[0],
        year=None,
        start_date=None,
        end_date=None,
        dates_index=idx_trailing,
        default_year=None,
    )
    assert (w0_trail.start, w0_trail.end) == (date(2023, 6, 16), date(2024, 6, 15))


def test_cutlines_matching_and_pre_s2_clamping(tmp_path: Path) -> None:
    zip_path = _make_synthetic_morocco_zip(tmp_path)
    blocks, _ = load_morocco_blocks(zip_path)

    cut_path = tmp_path / "cutlines.gpkg"
    cut_gdf = gpd.GeoDataFrame(
        {
            "IMAGENAME": ["img_2015.tif", "img_2019_dom.tif", "img_2017_minor.tif"],
            "SENSOR": ["WV02", "WV03", "GE01"],
            "ACQDATE": [
                "2015-05-06T11:00:00Z",
                "2019-10-01T11:00:00Z",
                "2017-07-02T11:00:00Z",
            ],
            "RESOLUTION": [0.5, 0.5, 0.5],
            "geometry": [
                box(-1600500, 1799500, -1599500, 1800500),  # covers b0000 completely
                box(-1558000, 1923000, -1557760, 1923200),  # 80% of b0001
                box(-1557760, 1923000, -1557700, 1923200),  # 20% of b0001
            ],
        }
    )
    cut_gdf.set_crs(AFRICA_ALBERS, inplace=True)
    cut_gdf.to_file(cut_path, driver="GPKG")

    matches = match_blocks_to_cutlines(blocks, cut_path)
    assert matches["b0000"].acquisition_date == date(2015, 5, 6)
    assert matches["b0000"].num_cutlines == 1
    assert matches["b0001"].acquisition_date == date(2019, 10, 1)
    assert matches["b0001"].num_cutlines == 2
    assert matches["b0001"].dominant_frac == pytest.approx(0.8)

    samples, _ = build_samples(
        blocks,
        out_dir=tmp_path / "out",
        context_m=320.0,
        resolution=10.0,
        year=None,
        start_date=None,
        end_date=None,
        dates_index=None,
        default_year=None,
        limit=0,
        overwrite=False,
        cutline_matches=matches,
        window_mode="trailing",
        trailing_days=365,
        min_s2_start=DEFAULT_MIN_S2_START,
    )
    meta0 = dict(samples[0].source_meta)
    meta1 = dict(samples[1].source_meta)
    # b0000 (2015-05-06) clamped to 2015-07-01..2016-06-30 with +56d offset
    assert (samples[0].window_start, samples[0].window_end) == (
        date(2015, 7, 1),
        date(2016, 6, 30),
    )
    assert meta0["window_clamped"] is True
    assert meta0["temporal_offset_days"] == 56
    # b0001 (2019-10-01) exact trailing year 2018-10-01..2019-10-01, zero offset
    assert (samples[1].window_start, samples[1].window_end) == (
        date(2018, 10, 1),
        date(2019, 10, 1),
    )
    assert meta1["window_clamped"] is False
    assert meta1["temporal_offset_days"] == 0
    assert meta1["num_cutlines"] == 2


def test_per_block_rows_with_shared_origin_do_not_conflict(tmp_path: Path) -> None:
    csv_path = tmp_path / "shared_origin.csv"
    csv_path.write_text("bound_id,origin,year\nb0000,orig,2023\nb0001,orig,2025\n")
    idx = load_dates_csv(csv_path, window_mode="centered", duration_days=182)
    assert idx["bound_id"]["b0000"].start == date(2023, 1, 1)
    assert idx["bound_id"]["b0001"].start == date(2025, 1, 1)
    assert idx["origin"] == {}


def test_s2_harmonization_quality_and_frame_selection() -> None:
    raw = np.full((len(S2_ASSETS), 4, 4), 1500.0, dtype=np.float32)
    raw[0, 0, 0] = 0.0  # raw nodata
    mask_raw_fill_values(raw)
    assert np.isnan(raw[0, 0, 0])
    harmonized = harmonize_s2_baseline(raw, (4, 0))
    assert np.isnan(harmonized[0, 0, 0])
    assert harmonized[1, 0, 0] == pytest.approx(500.0)
    assert assess_frame(harmonized, max_nodata_fraction=0.0).invalid
    assert not assess_frame(harmonized, max_nodata_fraction=0.1).invalid

    # Dark baseline-04.00 shadow pixels (raw DN=1000 -> harmonized 0.0) stay valid
    dark = np.full((len(S2_ASSETS), 4, 4), 1000.0, dtype=np.float32)
    dark[:, 0, 0] = 1200.0
    mask_raw_fill_values(dark)
    dark_h = harmonize_s2_baseline(dark, (4, 0))
    assert not assess_frame(dark_h, max_nodata_fraction=0.0).invalid

    dates = [f"2025{m:02d}15.tif" for m in range(1, 13)]
    assert select_evenly_spaced_dates(dates, 4) == [
        "20250115.tif",
        "20250515.tif",
        "20250815.tif",
        "20251215.tif",
    ]
    assert select_closest_dates(dates, date(2025, 7, 2), 4) == [
        "20250515.tif",
        "20250615.tif",
        "20250715.tif",
        "20250815.tif",
    ]


def test_newest_processing_baseline_deduplicates_reprocessings() -> None:
    dt = datetime(2025, 5, 1, 11, 0, tzinfo=UTC)
    old = SimpleNamespace(
        id="S2A_old",
        datetime=dt,
        properties={"s2:mgrs_tile": "29RMP", "s2:processing_baseline": "04.00"},
    )
    new = SimpleNamespace(
        id="S2A_new",
        datetime=dt,
        properties={"s2:mgrs_tile": "29RMP", "s2:processing_baseline": "05.11"},
    )
    assert [i.id for i in newest_processing_baseline_items([old, new])] == ["S2A_new"]


def test_cli_dry_run_and_build_samples(tmp_path: Path) -> None:
    zip_path = _make_synthetic_morocco_zip(tmp_path)
    out_dir = tmp_path / "out"
    blocks, _ = load_morocco_blocks(zip_path)
    samples, skipped = build_samples(
        blocks,
        out_dir=out_dir,
        context_m=320.0,
        resolution=10.0,
        year=2025,
        start_date=None,
        end_date=None,
        dates_index=None,
        default_year=None,
        limit=0,
        overwrite=False,
    )
    assert len(samples) == 2
    assert skipped == 0
    # CLI dry-run exits cleanly without touching STAC
    main(["--source", str(zip_path), "--out-dir", str(out_dir), "--year", "2025", "--dry-run"])
