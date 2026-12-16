"""Synthetic packed-Parquet helpers shared by GeoSR dataset tests."""

import io
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from rasterio.transform import from_origin

GeoSRSyntheticSample = tuple[np.ndarray, Sequence[date], np.ndarray]


def _npy_payload(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def _geotiff_payload(
    array: np.ndarray,
    crs: str,
    nodata: int | float | None,
) -> bytes:
    height, width = array.shape[-2:]
    count = array.shape[0] if array.ndim == 3 else 1
    with rasterio.MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=width,
            height=height,
            count=count,
            dtype=array.dtype,
            nodata=nodata,
            crs=crs,
            transform=from_origin(0, height, 1, 1),
        ) as dst:
            if array.ndim == 3:
                dst.write(array)
            else:
                dst.write(array, 1)
        return memory.read()


def write_packed_geosr_fixture(
    root: Path,
    filename: str,
    samples: Sequence[GeoSRSyntheticSample],
    *,
    crs: str,
    nodata: int | float | None = None,
) -> None:
    """Write one Parquet shard with one synthetic GeoSR sample per row group."""
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    schema = pa.schema(
        [
            pa.field("s2_timeseries", pa.binary()),
            pa.field("s2_dates", pa.list_(pa.date32())),
            pa.field("label_image", pa.binary()),
        ]
    )
    with pq.ParquetWriter(split_dir / filename, schema) as writer:
        for s2, dates, target in samples:
            table = pa.Table.from_arrays(
                [
                    pa.array([_npy_payload(s2)], type=pa.binary()),
                    pa.array([dates], type=pa.list_(pa.date32())),
                    pa.array([_geotiff_payload(target, crs, nodata)], type=pa.binary()),
                ],
                schema=schema,
            )
            writer.write_table(table, row_group_size=1)
