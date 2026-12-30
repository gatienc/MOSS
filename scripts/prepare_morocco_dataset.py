"""Prepare memory-mapped Sentinel-2 cubes, 0.5 m labels, and 5-fold spatial splits for Morocco.

For each downloaded block under ``data/Morocco-S2-TS/<bound_id>/`` this script writes:

- ``s2.npy``: ``(T, 10, H_s2, W_s2)`` ``float32`` Sentinel-2 L2A time series (harmonized DN).
- ``label_05m.npy``: ``(H_s2 * 20, W_s2 * 20)`` ``int8`` native 0.5 m label grid aligned to the
  exact S2 outer bounds: ``-100`` outside ``bound.gpkg``, ``0`` background inside ``bound.gpkg``,
  ``1`` tree crown (``crowns.gpkg`` clipped strictly to ``bound.gpkg``).
- ``data/Morocco-S2-TS/dataset_index.json``: block metadata, S2 pixel bounding boxes of
  ``bound.gpkg``, 5-fold stratified spatial CV assignments on the 2017--2024 blocks (with
  pre-2017 blocks assigned ``fold = -1`` for train-only use), and per-band S2 statistics.

Usage::

    uv run python -m scripts.prepare_morocco_dataset
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize
from scipy.cluster.hierarchy import fcluster, linkage
from shapely.geometry.base import BaseGeometry

from scripts._mpc_s2 import S2_ASSETS, atomic_write_json
from scripts.download_morocco_s2 import DEFAULT_OUT_DIR, DEFAULT_SOURCE_PATH

LABEL_GSD_M = 0.5
INNER_MARGIN_M = 1.0
IGNORE_INDEX = -100
DEFAULT_NUM_FOLDS = 5
DEFAULT_CLUSTER_KM = 15.0


def assign_spatial_folds(
    records: list[dict[str, Any]],
    *,
    num_folds: int = DEFAULT_NUM_FOLDS,
    cluster_km: float = DEFAULT_CLUSTER_KM,
) -> dict[str, tuple[int, int]]:
    """Assign ``(cluster_id, fold)`` per block.

    Blocks with ``temporal_offset_days > 0`` (acquired before the Sentinel-2 L2A era) get
    ``fold = -1`` (always train-only). The remaining 2017--2024 blocks are clustered with
    single-linkage clustering at ``cluster_km`` (preventing spatial or shared-tile leakage) and
    greedily balanced across ``num_folds`` by annotated area and crown count.
    """
    coords = np.asarray([[r["centroid_x"], r["centroid_y"]] for r in records], dtype=np.float64)
    if len(records) == 1:
        cluster_ids = np.array([1], dtype=int)
    else:
        cluster_ids = fcluster(
            linkage(coords, method="single"),
            t=cluster_km * 1000.0,
            criterion="distance",
        )

    id_to_cluster = {
        rec["bound_id"]: int(cid) for rec, cid in zip(records, cluster_ids, strict=True)
    }

    # Aggregate 2017-2024 blocks by spatial cluster; pre-2017 blocks are train-only (fold=-1).
    cluster_stats: dict[int, list[float]] = {}
    for rec in records:
        if rec["temporal_offset_days"] > 0:
            continue
        cid = id_to_cluster[rec["bound_id"]]
        if cid not in cluster_stats:
            cluster_stats[cid] = [0.0, 0.0, 0.0]
        cluster_stats[cid][0] += float(rec["area_ha"])
        cluster_stats[cid][1] += float(rec["num_crowns"])
        cluster_stats[cid][2] += 1.0

    # Greedy bin-packing: largest area/crown clusters first -> evenly distributed across folds.
    sorted_clusters = sorted(
        cluster_stats.items(),
        key=lambda item: (item[1][0], item[1][1], item[0]),
        reverse=True,
    )
    fold_area = [0.0] * num_folds
    fold_crowns = [0.0] * num_folds
    fold_blocks = [0] * num_folds
    cluster_to_fold: dict[int, int] = {}
    for cid, (area_ha, crowns, n_blocks) in sorted_clusters:
        target_fold = min(
            range(num_folds),
            key=lambda f: (fold_area[f], fold_crowns[f], fold_blocks[f], f),
        )
        cluster_to_fold[cid] = target_fold
        fold_area[target_fold] += area_ha
        fold_crowns[target_fold] += crowns
        fold_blocks[target_fold] += int(n_blocks)

    result: dict[str, tuple[int, int]] = {}
    for rec in records:
        bid = rec["bound_id"]
        cid = id_to_cluster[bid]
        fold = -1 if rec["temporal_offset_days"] > 0 else cluster_to_fold[cid]
        result[bid] = (cid, fold)
    return result


def _load_block_geometries(
    source_path: Path,
) -> dict[str, tuple[BaseGeometry, list[BaseGeometry]]]:
    """Load ``(bound_geom, clipped_crown_geoms)`` for every block in ``source_path``."""
    geoms: dict[str, tuple[BaseGeometry, list[BaseGeometry]]] = {}
    if source_path.is_file() and source_path.suffix.lower() == ".zip":
        zip_resolved = source_path.resolve()
        with zipfile.ZipFile(source_path) as archive:
            bound_entries = sorted(
                name for name in archive.namelist() if name.endswith("/bound.gpkg")
            )
            crown_entries = {
                name.rsplit("/", 1)[0]: name
                for name in archive.namelist()
                if name.endswith("/crowns.gpkg")
            }
        for entry in bound_entries:
            folder = entry.rsplit("/", 1)[0]
            bound_gdf = gpd.read_file(f"/vsizip/{zip_resolved}/{entry}")
            bid = str(bound_gdf.iloc[0].get("bound_id") or folder.rsplit("/", 1)[-1]).strip()
            bound_geom = bound_gdf.geometry.union_all()
            crown_entry = crown_entries.get(folder)
            crowns: list[BaseGeometry] = []
            if crown_entry:
                crowns_gdf = gpd.read_file(f"/vsizip/{zip_resolved}/{crown_entry}")
                if not crowns_gdf.empty:
                    clipped = crowns_gdf.geometry.intersection(bound_geom)
                    crowns = [g for g in clipped if g is not None and not g.is_empty]
            geoms[bid] = (bound_geom, crowns)
    elif source_path.is_dir():
        for bound_path in sorted(source_path.rglob("bound.gpkg")):
            bound_gdf = gpd.read_file(bound_path)
            bid = str(bound_gdf.iloc[0].get("bound_id") or bound_path.parent.name).strip()
            bound_geom = bound_gdf.geometry.union_all()
            crowns_path = bound_path.parent / "crowns.gpkg"
            crowns = []
            if crowns_path.exists():
                crowns_gdf = gpd.read_file(crowns_path)
                if not crowns_gdf.empty:
                    clipped = crowns_gdf.geometry.intersection(bound_geom)
                    crowns = [g for g in clipped if g is not None and not g.is_empty]
            geoms[bid] = (bound_geom, crowns)
    else:
        raise ValueError(f"Expected a .zip archive or directory, got {source_path}")
    return geoms


def rasterize_block_05m(
    bound_geom: BaseGeometry,
    crowns: list[BaseGeometry],
    *,
    s2_bounds: tuple[float, float, float, float],
    s2_width: int,
    s2_height: int,
    s2_resolution: float = 10.0,
) -> np.ndarray:
    """Rasterize ``bound_geom`` and clipped ``crowns`` onto the exact 0.5 m grid of ``s2_bounds``."""
    scale = round(s2_resolution / LABEL_GSD_M)
    assert math.isclose(scale * LABEL_GSD_M, s2_resolution), (s2_resolution, LABEL_GSD_M)
    width_05 = s2_width * scale
    height_05 = s2_height * scale
    transform_05 = Affine(LABEL_GSD_M, 0.0, s2_bounds[0], 0.0, -LABEL_GSD_M, s2_bounds[3])

    label = np.full((height_05, width_05), IGNORE_INDEX, dtype=np.int8)
    inside = rasterize(
        [(bound_geom, 1)],
        out_shape=(height_05, width_05),
        transform=transform_05,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    label[inside == 1] = 0
    if crowns:
        tree = rasterize(
            [(g, 1) for g in crowns],
            out_shape=(height_05, width_05),
            transform=transform_05,
            fill=0,
            dtype="uint8",
            all_touched=False,
        )
        label[(inside == 1) & (tree == 1)] = 1
    return label


def rasterize_block_3class_05m(
    bound_geom: BaseGeometry,
    crowns: list[BaseGeometry],
    *,
    s2_bounds: tuple[float, float, float, float],
    s2_width: int,
    s2_height: int,
    s2_resolution: float = 10.0,
    inner_margin_m: float = INNER_MARGIN_M,
) -> np.ndarray:
    """Rasterize 3-class labels (``-100`` void, ``0`` bg, ``1`` outer tree, ``2`` inner tree).

    Each individual crown polygon is eroded inward by ``inner_margin_m`` (default ``1.0 m``) so
    touching crowns remain separated by a ``2.0 m`` outer ring even after nearest-exact downsampling
    to ``1.5 m`` GSD, while preserving the exact binary tree union ``(label > 0)``.
    """
    scale = round(s2_resolution / LABEL_GSD_M)
    assert math.isclose(scale * LABEL_GSD_M, s2_resolution), (s2_resolution, LABEL_GSD_M)
    width_05 = s2_width * scale
    height_05 = s2_height * scale
    transform_05 = Affine(LABEL_GSD_M, 0.0, s2_bounds[0], 0.0, -LABEL_GSD_M, s2_bounds[3])

    label = np.full((height_05, width_05), IGNORE_INDEX, dtype=np.int8)
    inside = rasterize(
        [(bound_geom, 1)],
        out_shape=(height_05, width_05),
        transform=transform_05,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    label[inside == 1] = 0
    if crowns:
        tree = rasterize(
            [(g, 1) for g in crowns],
            out_shape=(height_05, width_05),
            transform=transform_05,
            fill=0,
            dtype="uint8",
            all_touched=False,
        )
        label[(inside == 1) & (tree == 1)] = 1
        inners = [g.buffer(-inner_margin_m) for g in crowns]
        inners = [g for g in inners if g is not None and not g.is_empty]
        if inners:
            core = rasterize(
                [(g, 1) for g in inners],
                out_shape=(height_05, width_05),
                transform=transform_05,
                fill=0,
                dtype="uint8",
                all_touched=False,
            )
            label[(inside == 1) & (tree == 1) & (core == 1)] = 2
    return label


def bound_pixel_bbox_s2(
    bound_bounds: tuple[float, float, float, float],
    s2_bounds: tuple[float, float, float, float],
    s2_width: int,
    s2_height: int,
    s2_resolution: float = 10.0,
) -> tuple[int, int, int, int]:
    """Return ``(row0, col0, row1, col1)`` of ``bound.gpkg`` inside the S2 grid."""
    x0, _, _, y1 = s2_bounds
    bx0, by0, bx1, by1 = bound_bounds
    col0 = max(0, math.floor((bx0 - x0) / s2_resolution))
    col1 = min(s2_width, math.ceil((bx1 - x0) / s2_resolution))
    row0 = max(0, math.floor((y1 - by1) / s2_resolution))
    row1 = min(s2_height, math.ceil((y1 - by0) / s2_resolution))
    return row0, col0, row1, col1


def _stack_s2_frames(block_dir: Path, frame_names: list[str]) -> np.ndarray:
    frames = []
    for name in frame_names:
        with rasterio.open(block_dir / name) as src:
            frames.append(src.read().astype(np.float32, copy=False))
    return np.stack(frames, axis=0)


def prepare_dataset(
    *,
    source_path: Path = DEFAULT_SOURCE_PATH,
    data_dir: Path = DEFAULT_OUT_DIR,
    num_folds: int = DEFAULT_NUM_FOLDS,
    cluster_km: float = DEFAULT_CLUSTER_KM,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build ``s2.npy``, ``label_05m.npy``, and ``dataset_index.json`` for every downloaded block."""
    manifests = sorted(data_dir.glob("*/manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No block manifest.json files found under {data_dir}")

    geoms = _load_block_geometries(source_path)
    records: list[dict[str, Any]] = []
    band_sum = np.zeros(len(S2_ASSETS), dtype=np.float64)
    band_sq = np.zeros(len(S2_ASSETS), dtype=np.float64)
    total_s2_px = 0

    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        bid = str(manifest["id"])
        block_dir = manifest_path.parent
        if bid not in geoms:
            raise KeyError(f"Block {bid!r} present in {data_dir} but missing from {source_path}")
        bound_geom, crowns = geoms[bid]

        s2_path = block_dir / "s2.npy"
        if overwrite or not s2_path.exists():
            s2 = _stack_s2_frames(block_dir, manifest["frames"])
            tmp_s2 = block_dir / "s2.tmp.npy"
            np.save(tmp_s2, s2)
            tmp_s2.replace(s2_path)
        else:
            s2 = np.load(s2_path, mmap_mode="r")

        b_vals = manifest["bounds"]
        s2_bounds: tuple[float, float, float, float] = (
            float(b_vals[0]),
            float(b_vals[1]),
            float(b_vals[2]),
            float(b_vals[3]),
        )
        s2_res = float(manifest["resolution"])
        s2_h, s2_w = int(s2.shape[2]), int(s2.shape[3])

        label_path = block_dir / "label_05m.npy"
        if overwrite or not label_path.exists():
            label_05m = rasterize_block_05m(
                bound_geom,
                crowns,
                s2_bounds=s2_bounds,
                s2_width=s2_w,
                s2_height=s2_h,
                s2_resolution=s2_res,
            )
            tmp_lbl = block_dir / "label_05m.tmp.npy"
            np.save(tmp_lbl, label_05m)
            tmp_lbl.replace(label_path)
        else:
            label_05m = np.load(label_path, mmap_mode="r")

        label_3c_path = block_dir / "label_3class_05m.npy"
        if overwrite or not label_3c_path.exists():
            label_3c = rasterize_block_3class_05m(
                bound_geom,
                crowns,
                s2_bounds=s2_bounds,
                s2_width=s2_w,
                s2_height=s2_h,
                s2_resolution=s2_res,
            )
            tmp_3c = block_dir / "label_3class_05m.tmp.npy"
            np.save(tmp_3c, label_3c)
            tmp_3c.replace(label_3c_path)

        # Accumulate band stats over finite pixels.
        s2_arr = np.asarray(s2, dtype=np.float64)
        flat = np.moveaxis(s2_arr, 1, 0).reshape(len(S2_ASSETS), -1)
        finite = np.all(np.isfinite(flat), axis=0)
        valid_flat = flat[:, finite]
        band_sum += valid_flat.sum(axis=1)
        band_sq += (valid_flat**2).sum(axis=1)
        total_s2_px += int(valid_flat.shape[1])

        valid_px = int((label_05m != IGNORE_INDEX).sum())
        tree_px = int((label_05m == 1).sum())
        dates = [Path(fn).stem for fn in manifest["frames"]]
        bb_vals = manifest["bound_bounds"]
        bound_bounds: tuple[float, float, float, float] = (
            float(bb_vals[0]),
            float(bb_vals[1]),
            float(bb_vals[2]),
            float(bb_vals[3]),
        )
        r0, c0, r1, c1 = bound_pixel_bbox_s2(bound_bounds, s2_bounds, s2_w, s2_h, s2_res)
        centroid = bound_geom.centroid
        records.append(
            {
                "bound_id": bid,
                "tile_2km": manifest.get("tile_2km", ""),
                "origin": manifest.get("origin", ""),
                "s2_shape": [int(x) for x in s2.shape],
                "label_05m_shape": [int(x) for x in label_05m.shape],
                "s2_resolution_m": s2_res,
                "label_gsd_m": LABEL_GSD_M,
                "s2_bounds": list(s2_bounds),
                "bound_pixel_bbox_s2": [r0, c0, r1, c1],
                "dates": dates,
                "area_ha": float(manifest["area_ha"]),
                "num_crowns": int(manifest["num_crowns"]),
                "valid_pixels_05m": valid_px,
                "tree_pixels_05m": tree_px,
                "canopy_cover": round(tree_px / max(valid_px, 1), 6),
                "acquisition_date": manifest.get("acquisition_date"),
                "temporal_offset_days": int(manifest.get("temporal_offset_days", 0)),
                "window_clamped": bool(manifest.get("window_clamped", False)),
                "sensor": manifest.get("sensor", ""),
                "num_cutlines": int(manifest.get("num_cutlines", 1)),
                "centroid_x": float(centroid.x),
                "centroid_y": float(centroid.y),
            }
        )

    assignments = assign_spatial_folds(records, num_folds=num_folds, cluster_km=cluster_km)
    for rec in records:
        cid, fold = assignments[rec["bound_id"]]
        rec["cluster_id"] = cid
        rec["fold"] = fold

    mean = (band_sum / max(total_s2_px, 1)).tolist()
    std = np.sqrt(np.maximum(band_sq / max(total_s2_px, 1) - np.square(mean), 1e-6)).tolist()

    index = {
        "num_blocks": len(records),
        "num_folds": num_folds,
        "cluster_km": cluster_km,
        "label_gsd_m": LABEL_GSD_M,
        "ignore_index": IGNORE_INDEX,
        "assets": list(S2_ASSETS),
        "s2_mean": [round(v, 4) for v in mean],
        "s2_std": [round(v, 4) for v in std],
        "blocks": records,
    }
    atomic_write_json(data_dir / "dataset_index.json", index)
    return index


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-folds", type=int, default=DEFAULT_NUM_FOLDS)
    parser.add_argument("--cluster-km", type=float, default=DEFAULT_CLUSTER_KM)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    index = prepare_dataset(
        source_path=args.source,
        data_dir=args.data_dir,
        num_folds=args.num_folds,
        cluster_km=args.cluster_km,
        overwrite=args.overwrite,
    )
    print(f"Prepared {index['num_blocks']} blocks -> {args.data_dir / 'dataset_index.json'}")
    print("Morocco S2 mean:", index["s2_mean"])
    print("Morocco S2 std: ", index["s2_std"])
    print("\n5-fold stratified spatial CV summary (pre-2017 blocks have fold=-1, train-only):")
    for fold in (*range(index["num_folds"]), -1):
        sub = [b for b in index["blocks"] if b["fold"] == fold]
        area = sum(b["area_ha"] for b in sub)
        crowns = sum(b["num_crowns"] for b in sub)
        valid = sum(b["valid_pixels_05m"] for b in sub)
        trees = sum(b["tree_pixels_05m"] for b in sub)
        clusters = len({b["cluster_id"] for b in sub})
        label = f"fold {fold}" if fold >= 0 else "train-only (<2017)"
        print(
            f"  {label:18s}: {len(sub):3d} blocks ({clusters:2d} clusters) | "
            f"{area:6.1f} ha | {crowns:6,d} crowns | canopy {100.0 * trees / max(valid, 1):5.2f}%"
        )


if __name__ == "__main__":
    main()
