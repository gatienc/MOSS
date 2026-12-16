"""Synthetic numpy + GeoJSON helpers shared by PASTIS-1m tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def write_pastis_fixture(root: Path) -> Path:
    """Generate a minimal PASTIS-1m directory (10 patches, 2 per fold) under ``root``."""
    rng = np.random.default_rng(42)
    for sub in ("DATA_S2", "TARGET_1M"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    dates_template = {"1": "20210101", "2": "20210601", "3": "20211201"}
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [pid * 1000.0, 0.0]},
                "properties": {
                    "ID_PATCH": pid,
                    "Fold": fold,
                    "dates-S2": dates_template,
                },
            }
            for pid, fold in zip(
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                strict=True,
            )
        ],
        "crs": {
            "type": "name",
            "properties": {"name": "urn:ogc:def:crs:EPSG::2154"},
        },
    }
    (root / "metadata.geojson").write_text(json.dumps(geojson))

    height, width = 16, 16
    for pid in range(1, 11):
        np.save(
            root / "DATA_S2" / f"S2_{pid}.npy",
            rng.normal(size=(3, 10, height, width)).astype(np.float32),
        )
        np.save(
            root / "TARGET_1M" / f"HRMASK_{pid}.npy",
            rng.integers(0, 20, size=(10 * height, 10 * width), dtype=np.uint8),
        )
    return root
