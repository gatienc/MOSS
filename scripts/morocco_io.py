"""Utilities for loading, auditing, and rasterizing the Morocco tree crown dataset."""

from __future__ import annotations

import io
import math
import re
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely.geometry import box

DEFAULT_ZIP_PATH = Path("/home/gatienc/morroco_trees/morocco_train_20261112_split.zip")
DEFAULT_COUNTRIES_PATH = Path(__file__).resolve().parents[1] / "data/countries.geo.json"


def _read_gpkg_bytes(data: bytes) -> gpd.GeoDataFrame:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non conformant file extension.*")
        return gpd.read_file(io.BytesIO(data))


def _resolve_root_prefix(zf: zipfile.ZipFile) -> str:
    for name in zf.namelist():
        if name.endswith("bounds_index.csv") and not name.startswith("__MACOSX"):
            return name.removesuffix("bounds_index.csv")
    raise FileNotFoundError("bounds_index.csv not found inside archive.")


_TILE_2KM_RE = re.compile(r"(\d{2,3}_\d{3}_2km_-?\d+_-?\d+)")
_DATE_RE = re.compile(r"(202\d)(\d{2})(\d{2})")


def _as_str(value: object) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def parse_provenance(
    origin: object,
    source_file: object,
    crown_source_file: object,
    added_on: object,
) -> dict[str, object]:
    """Extract structured provenance fields from raw `origin` and `source_file` strings."""
    orig = _as_str(origin)
    bsf = _as_str(source_file)
    csf = _as_str(crown_source_file)
    add = _as_str(added_on)
    combined = " ".join(s for s in (orig, bsf, csf) if s)

    tile_2km: str | None = None
    match_tile = _TILE_2KM_RE.search(combined)
    if match_tile:
        raw_tile = match_tile.group(1)
        # Fix known typo `86_083_2km_-1558_1923` -> `486_083_2km_-1558_1923`.
        if raw_tile == "86_083_2km_-1558_1923":
            raw_tile = "486_083_2km_-1558_1923"
        tile_2km = raw_tile

    batch_date: str | None = None
    if add:
        batch_date = add
    else:
        match_date = _DATE_RE.search(combined)
        if match_date:
            batch_date = f"{match_date.group(1)}-{match_date.group(2)}-{match_date.group(3)}"

    lower = combined.lower()
    return {
        "tile_2km": tile_2km,
        "batch_date": batch_date,
        "is_pansharp": "pansharp" in lower,
        "is_clipped": "clipped" in csf.lower(),
        "is_fixed": "fixed" in lower,
        "is_model_assisted": "seg_morocco" in lower,
    }


def classify_origin(origin: object, source_file: object) -> str:
    """Group noisy `origin` / `source_file` metadata into clean batch labels."""
    sf = _as_str(source_file)
    orig = _as_str(origin)
    if "more_labels_20261112" in sf:
        return "more_labels_20261112"
    if "newer_20261106" in sf:
        return "newer_20261106"
    if "newer_20261028" in sf:
        return "newer_20261028"
    if orig == "orig":
        return "orig"
    if orig == "v2_new":
        return "v2_new"
    if "pansharp" in orig:
        return "pansharp_tile"
    if "seg_morocco" in orig:
        return "model_seg_tile"
    return "unspecified"


def _part_count(geom) -> int:
    return len(geom.geoms) if hasattr(geom, "geoms") else 1


def _vertex_count(geom) -> int:
    if hasattr(geom, "geoms"):
        return sum(len(p.exterior.coords) for p in geom.geoms)
    return len(geom.exterior.coords)


@lru_cache(maxsize=4)
def list_bound_ids(zip_path: str) -> tuple[str, ...]:
    """Return sorted block IDs from `bounds_index.csv`."""
    with zipfile.ZipFile(zip_path) as zf:
        prefix = _resolve_root_prefix(zf)
        idx = pd.read_csv(io.BytesIO(zf.read(f"{prefix}bounds_index.csv")))
    return tuple(idx["bound_id"].astype(str).tolist())


@lru_cache(maxsize=128)
def load_block(zip_path: str, bound_id: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load `(bound_gdf, crowns_gdf)` in native Albers Equal Area meters."""
    with zipfile.ZipFile(zip_path) as zf:
        prefix = _resolve_root_prefix(zf)
        bound_gdf = _read_gpkg_bytes(zf.read(f"{prefix}{bound_id}/bound.gpkg"))
        crowns_gdf = _read_gpkg_bytes(zf.read(f"{prefix}{bound_id}/crowns.gpkg"))
    return bound_gdf, crowns_gdf


@lru_cache(maxsize=2)
def load_dataset_tables(
    zip_path: str,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Scan all blocks and return `(blocks_gdf, crowns_metrics_df)`."""
    bound_ids = list_bound_ids(zip_path)
    block_rows: list[dict] = []
    block_geoms = []
    crown_frames: list[pd.DataFrame] = []
    native_crs = None

    with zipfile.ZipFile(zip_path) as zf:
        prefix = _resolve_root_prefix(zf)
        for bid in bound_ids:
            bgdf = _read_gpkg_bytes(zf.read(f"{prefix}{bid}/bound.gpkg"))
            cgdf = _read_gpkg_bytes(zf.read(f"{prefix}{bid}/crowns.gpkg"))
            if native_crs is None:
                native_crs = bgdf.crs

            b_geom = bgdf.geometry.iloc[0]
            block_geoms.append(b_geom)
            minx, miny, maxx, maxy = b_geom.bounds
            width_m = float(maxx - minx)
            height_m = float(maxy - miny)
            b_area_m2 = float(b_geom.area)
            b_area_ha = b_area_m2 / 1e4

            origin = bgdf["origin"].iloc[0] if "origin" in bgdf else None
            source_file = bgdf["source_file"].iloc[0] if "source_file" in bgdf else None
            added_on = bgdf["added_on"].iloc[0] if "added_on" in bgdf else None
            crown_srcs = (
                sorted(set(str(x) for x in cgdf["source_file"].dropna().unique()))
                if "source_file" in cgdf
                else []
            )
            crown_source_file = "; ".join(crown_srcs) if crown_srcs else None
            origin_group = classify_origin(origin, source_file)
            prov = parse_provenance(origin, source_file, crown_source_file, added_on)

            n_crowns = len(cgdf)
            if n_crowns > 0:
                areas = cgdf.geometry.area.to_numpy(dtype=np.float64)
                perims = cgdf.geometry.length.to_numpy(dtype=np.float64)
                equiv_diam = 2.0 * np.sqrt(np.maximum(areas, 0.0) / math.pi)
                circularity = np.where(
                    perims > 0, np.clip(4.0 * math.pi * areas / (perims**2), 0.0, 1.0), 0.0
                )
                is_grid05 = np.abs(areas * 4.0 - np.round(areas * 4.0)) < 1e-3
                n_parts = np.fromiter(
                    (_part_count(g) for g in cgdf.geometry), dtype=np.int32, count=n_crowns
                )
                n_verts = np.fromiter(
                    (_vertex_count(g) for g in cgdf.geometry), dtype=np.int32, count=n_crowns
                )

                crown_area_m2 = float(areas.sum())
                c_minx, c_miny, c_maxx, c_maxy = cgdf.total_bounds
                protrudes = bool(
                    c_minx < minx - 1.0
                    or c_miny < miny - 1.0
                    or c_maxx > maxx + 1.0
                    or c_maxy > maxy + 1.0
                )
                frac_grid05 = float(is_grid05.mean())
                med_area = float(np.median(areas))
                p95_area = float(np.percentile(areas, 95))
                max_area = float(areas.max())
                med_diam = float(np.median(equiv_diam))
                n_sub_spot = int((areas < 2.25).sum())
                n_clump_500 = int((areas > 500.0).sum())

                crown_frames.append(
                    pd.DataFrame(
                        {
                            "bound_id": bid,
                            "origin_group": origin_group,
                            "area_m2": areas.astype(np.float32),
                            "equiv_diam_m": equiv_diam.astype(np.float32),
                            "circularity": circularity.astype(np.float32),
                            "is_grid05": is_grid05,
                            "n_parts": n_parts,
                            "n_verts": n_verts,
                        }
                    )
                )
            else:
                crown_area_m2 = 0.0
                protrudes = False
                frac_grid05 = float("nan")
                med_area = float("nan")
                p95_area = float("nan")
                max_area = float("nan")
                med_diam = float("nan")
                n_sub_spot = 0
                n_clump_500 = 0

            block_rows.append(
                {
                    "bound_id": bid,
                    "origin_group": origin_group,
                    "origin": None if pd.isna(origin) else str(origin),
                    "source_file": None if pd.isna(source_file) else str(source_file),
                    "crown_source_file": crown_source_file,
                    "added_on": None if pd.isna(added_on) else str(added_on),
                    "tile_2km": prov["tile_2km"],
                    "batch_date": prov["batch_date"],
                    "is_pansharp": bool(prov["is_pansharp"]),
                    "is_clipped": bool(prov["is_clipped"]),
                    "is_fixed": bool(prov["is_fixed"]),
                    "is_model_assisted": bool(prov["is_model_assisted"]),
                    "n_crowns": n_crowns,
                    "width_m": width_m,
                    "height_m": height_m,
                    "bound_area_ha": b_area_ha,
                    "crown_area_m2": crown_area_m2,
                    "canopy_cover": crown_area_m2 / b_area_m2 if b_area_m2 > 0 else 0.0,
                    "crowns_per_ha": n_crowns / b_area_ha if b_area_ha > 0 else 0.0,
                    "median_crown_area_m2": med_area,
                    "p95_crown_area_m2": p95_area,
                    "max_crown_area_m2": max_area,
                    "median_equiv_diam_m": med_diam,
                    "frac_grid05": frac_grid05,
                    "n_sub_spot": n_sub_spot,
                    "n_clump_500": n_clump_500,
                    "protrudes_bound": protrudes,
                }
            )
    blocks_gdf = gpd.GeoDataFrame(block_rows)
    blocks_gdf.set_geometry(block_geoms, inplace=True, crs=native_crs)
    centroids_wgs = blocks_gdf.geometry.centroid.to_crs("EPSG:4326")
    blocks_gdf["lon"] = centroids_wgs.x.to_numpy(dtype=np.float64)
    blocks_gdf["lat"] = centroids_wgs.y.to_numpy(dtype=np.float64)

    # Detect exact or near-exact spatially overlapping duplicate blocks.
    dup_of: list[str | None] = [None] * len(blocks_gdf)
    sjoined = gpd.sjoin(
        blocks_gdf[["bound_id", "n_crowns", "geometry"]],
        blocks_gdf[["bound_id", "n_crowns", "geometry"]],
        predicate="intersects",
    )
    id_to_idx = {bid: i for i, bid in enumerate(blocks_gdf["bound_id"])}
    for row in sjoined.itertuples():
        b_left, b_right = row.bound_id_left, row.bound_id_right
        if b_left >= b_right:
            continue
        i_l, i_r = id_to_idx[b_left], id_to_idx[b_right]
        g_l, g_r = blocks_gdf.geometry.iloc[i_l], blocks_gdf.geometry.iloc[i_r]
        inter = g_l.intersection(g_r).area
        if inter / max(min(g_l.area, g_r.area), 1e-6) > 0.9:
            # Flag the block with fewer crowns (or higher id on tie) as duplicate.
            if blocks_gdf["n_crowns"].iloc[i_l] >= blocks_gdf["n_crowns"].iloc[i_r]:
                dup_of[i_r] = b_left
            else:
                dup_of[i_l] = b_right
    blocks_gdf["duplicate_of"] = dup_of

    # Count how many blocks share the same parent 2 km tile (spatial-split leakage check).
    tile_counts = blocks_gdf["tile_2km"].value_counts(dropna=True).to_dict()
    blocks_gdf["tile_2km_block_count"] = (
        blocks_gdf["tile_2km"].map(tile_counts).fillna(0).astype(int)
    )

    crowns_df = (
        pd.concat(crown_frames, ignore_index=True)
        if crown_frames
        else pd.DataFrame(
            columns=[
                "bound_id",
                "origin_group",
                "area_m2",
                "equiv_diam_m",
                "circularity",
                "is_grid05",
                "n_parts",
                "n_verts",
            ]
        )
    )
    return blocks_gdf, crowns_df


def count_within_block_overlaps(crowns_gdf: gpd.GeoDataFrame) -> int:
    """Count pairs of overlapping crown polygons inside a single block."""
    if len(crowns_gdf) < 2:
        return 0
    indexed = crowns_gdf[["geometry"]].reset_index(drop=True)
    sj = gpd.sjoin(indexed, indexed, predicate="overlaps")
    return int((sj.index < sj["index_right"]).sum())


def _iter_polygons(geom):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for sub in geom.geoms:
            yield from _iter_polygons(sub)


def _to_px(coords, minx: float, maxy: float, scale: float) -> list[tuple[float, float]]:
    return [((x - minx) * scale, (maxy - y) * scale) for x, y in coords]


def rasterize_crowns_window(
    crowns_gdf: gpd.GeoDataFrame,
    window_bounds: tuple[float, float, float, float],
    resolution_m: float,
    mode: Literal["binary", "3class", "fractional", "instance"] = "binary",
    supersample: int = 4,
) -> np.ndarray:
    """Rasterize crowns inside `window_bounds=(minx, miny, maxx, maxy)` at `resolution_m`.

    Modes:
      - `binary`: uint8 `{0: bg, 1: tree}`
      - `3class`: uint8 `{0: bg, 1: interior, 2: boundary}` (each crown outline burned on top)
      - `fractional`: float32 canopy cover fraction in `[0, 1]` via `supersample`x supersampling
      - `instance`: int32 crown instance id (`0` = background, `1..N` = crown index)
    """
    minx, miny, maxx, maxy = window_bounds
    width = max(1, int(round((maxx - minx) / resolution_m)))
    height = max(1, int(round((maxy - miny) / resolution_m)))

    clip_box = box(minx, miny, maxx, maxy)
    if len(crowns_gdf) > 0:
        cand_idx = list(crowns_gdf.sindex.intersection(window_bounds))
        sub = crowns_gdf.iloc[cand_idx]
        sub = sub[sub.geometry.intersects(clip_box)]
    else:
        sub = crowns_gdf

    if mode == "fractional":
        ss = max(1, int(supersample))
        img = Image.new("L", (width * ss, height * ss), 0)
        draw = ImageDraw.Draw(img)
        scale = ss / resolution_m
        for geom in sub.geometry:
            for poly in _iter_polygons(geom):
                ext = _to_px(poly.exterior.coords, minx, maxy, scale)
                if len(ext) >= 3:
                    draw.polygon(ext, fill=1)
                for hole in poly.interiors:
                    hpts = _to_px(hole.coords, minx, maxy, scale)
                    if len(hpts) >= 3:
                        draw.polygon(hpts, fill=0)
        arr = np.asarray(img, dtype=np.float32)
        return arr.reshape(height, ss, width, ss).mean(axis=(1, 3))

    scale = 1.0 / resolution_m
    if mode == "instance":
        img = Image.new("I", (width, height), 0)
        draw = ImageDraw.Draw(img)
        for cid, geom in enumerate(sub.geometry, start=1):
            for poly in _iter_polygons(geom):
                ext = _to_px(poly.exterior.coords, minx, maxy, scale)
                if len(ext) >= 3:
                    draw.polygon(ext, fill=cid)
                for hole in poly.interiors:
                    hpts = _to_px(hole.coords, minx, maxy, scale)
                    if len(hpts) >= 3:
                        draw.polygon(hpts, fill=0)
        return np.asarray(img, dtype=np.int32)

    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    for geom in sub.geometry:
        for poly in _iter_polygons(geom):
            ext = _to_px(poly.exterior.coords, minx, maxy, scale)
            if len(ext) >= 3:
                if mode == "3class":
                    draw.polygon(ext, fill=1, outline=2)
                else:
                    draw.polygon(ext, fill=1)
            for hole in poly.interiors:
                hpts = _to_px(hole.coords, minx, maxy, scale)
                if len(hpts) >= 3:
                    draw.polygon(hpts, fill=0, outline=2 if mode == "3class" else None)
    return np.asarray(img, dtype=np.uint8)


def build_leaflet_map_html(
    bounds_geojson: str,
    crowns_geojson: str | None = None,
    crop_geojson: str | None = None,
    height_px: int = 500,
    center: tuple[float, float] = (31.8, -6.5),
    zoom: int = 6,
    fit_bounds: bool = True,
) -> str:
    """Return an `<iframe>` HTML snippet running Leaflet + Esri World Imagery tiles."""
    import html as _html

    crowns_js = crowns_geojson if crowns_geojson is not None else "null"
    crop_js = crop_geojson if crop_geojson is not None else "null"
    fit_flag = "true" if fit_bounds else "false"

    inner_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #1a1f24; }}
  .leaflet-popup-content {{ font-family: system-ui, sans-serif; font-size: 12px; line-height: 1.45; }}
</style>
</head>
<body>
<div id="map"></div>
<script>
const map = L.map('map', {{ preferCanvas: true }}).setView([{center[0]:.5f}, {center[1]:.5f}], {zoom});
const esriSat = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ attribution: 'Tiles &copy; Esri', maxZoom: 19 }}
).addTo(map);
const osm = L.tileLayer(
  'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{ attribution: '&copy; OpenStreetMap', maxZoom: 19 }}
);
const layers = {{}};

const boundsData = {bounds_geojson};
const boundsLayer = L.geoJSON(boundsData, {{
  pointToLayer: (f, latlng) => L.circleMarker(latlng, {{
    radius: 6,
    color: '#111827',
    weight: 1.0,
    fillColor: f.properties && f.properties._color ? f.properties._color : '#ff9800',
    fillOpacity: 0.9
  }}),
  style: f => ({{
    color: f.properties && f.properties._color ? f.properties._color : '#ff9800',
    weight: 2.2,
    fillOpacity: f.properties && f.properties._fill_opacity !== undefined ? f.properties._fill_opacity : 0.18
  }}),
  onEachFeature: (f, layer) => {{
    if (f.properties && f.properties._popup) layer.bindPopup(f.properties._popup);
  }}
}}).addTo(map);
layers['Bounds'] = boundsLayer;

const crownsData = {crowns_js};
if (crownsData) {{
  const crownsLayer = L.geoJSON(crownsData, {{
    style: f => ({{
      color: '#10b981',
      weight: 1.1,
      fillColor: '#34d399',
      fillOpacity: 0.38
    }}),
    onEachFeature: (f, layer) => {{
      if (f.properties && f.properties._popup) layer.bindPopup(f.properties._popup);
    }}
  }}).addTo(map);
  layers['Tree Crowns'] = crownsLayer;
}}

const cropData = {crop_js};
if (cropData) {{
  const cropLayer = L.geoJSON(cropData, {{
    style: {{ color: '#ef4444', weight: 2.5, dashArray: '6,4', fillOpacity: 0.0 }}
  }}).addTo(map);
  layers['Active Crop Window'] = cropLayer;
}}

L.control.layers({{ 'Esri Satellite': esriSat, 'OpenStreetMap': osm }}, layers, {{ collapsed: false }}).addTo(map);
if ({fit_flag} && boundsLayer.getBounds().isValid()) {{
  map.fitBounds(boundsLayer.getBounds().pad(0.08));
}}
</script>
</body>
</html>"""

    escaped = _html.escape(inner_html, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%; height:{height_px}px; border:1px solid #d1d5db; border-radius:8px;" '
        f'loading="lazy"></iframe>'
    )
