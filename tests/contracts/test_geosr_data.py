"""GeoSR collation contracts."""

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from super_resolved_prediction.datamodules.geosr import GeoSRTransforms
from super_resolved_prediction.datasets.geosr import GEOSR_TASK_SPECS, GeoSRDataset, GeoSRSample
from super_resolved_prediction.utils.dataset import pad_time_series_collate
from tests.helpers.geosr import write_packed_geosr_fixture


def _sample(frames: int) -> dict[str, torch.Tensor]:
    return {
        "s2": torch.rand(frames, 10, 4, 4) + 1.0,
        "temporal_enc_s2": torch.arange(frames, dtype=torch.float32),
        "target": torch.zeros(8, 8, dtype=torch.long),
    }


@pytest.mark.parametrize(("pad_t", "expected_t"), [(None, 5), (6, 6), (4, 5)])
def test_collate_pads_to_the_fixed_length_or_the_longer_batch(
    pad_t: int | None, expected_t: int
) -> None:
    """A fixed ``pad_t`` gives one batch shape; a longer series still keeps every frame."""
    samples: list[Mapping[str, Any]] = [_sample(3), _sample(5)]

    batch = pad_time_series_collate(samples, pad_t=pad_t)

    assert batch["s2"].shape == (2, expected_t, 10, 4, 4)
    assert batch["temporal_enc_s2"].shape == (2, expected_t)
    for index, sample in enumerate(samples):
        frames = sample["s2"].shape[0]
        torch.testing.assert_close(batch["s2"][index, :frames], sample["s2"])
        assert batch["s2"][index, frames:].eq(0).all()
        assert batch["temporal_enc_s2"][index, frames:].eq(-1).all()
    assert batch["target"].shape == (2, 8, 8)


def _raw_sample(frames: int) -> GeoSRSample:
    """Frame ``t`` holds the value ``t + 1`` and falls on day-of-year ``t + 1``."""
    s2 = (
        torch.arange(1, frames + 1, dtype=torch.float32)
        .view(frames, 1, 1, 1)
        .expand(frames, 10, 4, 4)
    )
    dates = np.datetime64("2021-01-01") + np.arange(frames).astype("timedelta64[D]")
    return cast(
        GeoSRSample,
        {"s2": s2.clone(), "date_s2": dates, "target": torch.zeros(8, 8, dtype=torch.long)},
    )


def test_train_frames_keep_a_random_subset_in_training_and_evenly_spaced_dates_in_val() -> None:
    """Training keeps ``train_frames`` random dated frames in order, validation ``train_frames``
    evenly spaced ones, and the uncapped test transform every frame."""
    stats = ((0.0,) * 10, (1.0,) * 10)
    train = GeoSRTransforms(train=True, s2_mean=stats[0], s2_std=stats[1], train_frames=16)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        sample = train(_raw_sample(40))

    days = sample["temporal_enc_s2"]
    assert sample["s2"].shape[0] == days.shape[0] == 16
    assert torch.equal(days, days.sort().values)
    # Each kept frame still pairs with its own date (frame value == day-of-year).
    torch.testing.assert_close(sample["s2"][:, 0, 0, 0], days)

    assert train(_raw_sample(10))["s2"].shape[0] == 10
    val = GeoSRTransforms(train=False, s2_mean=stats[0], s2_std=stats[1], train_frames=16)
    sample = val(_raw_sample(40))
    # round(linspace(0, 39, 16)) + 1: day-of-year of each kept frame.
    expected = [1, 4, 6, 9, 11, 14, 17, 19, 22, 24, 27, 30, 32, 35, 37, 40]
    assert sample["temporal_enc_s2"].tolist() == expected
    torch.testing.assert_close(sample["s2"][:, 0, 0, 0], sample["temporal_enc_s2"])
    assert val(_raw_sample(10))["s2"].shape[0] == 10
    test = GeoSRTransforms(train=False, s2_mean=stats[0], s2_std=stats[1])
    assert test(_raw_sample(40))["s2"].shape[0] == 40


@pytest.mark.parametrize("task", tuple(GEOSR_TASK_SPECS))
def test_geosr_dataset_loads_labels_cmap_and_plot(task: str, tmp_path: Path) -> None:
    """GeoSRDataset decodes Parquet samples, shifts Chesapeake labels to 0-11, and plots."""
    spec = GEOSR_TASK_SPECS[task]
    raw_target = (
        np.array([[1, 2], [2, 1]], dtype=np.uint8)
        if task == "chesapeake_rsc"
        else np.array([[0, 1], [1, 0]], dtype=np.uint8)
    )
    s2 = np.full((2, 10, 4, 4), 1_000.0, dtype=np.float32)
    write_packed_geosr_fixture(
        tmp_path,
        "sample.parquet",
        [(s2, [date(2020, 1, 1), date(2020, 2, 1)], raw_target)],
        crs="EPSG:4326",
    )
    dataset = GeoSRDataset(task=task, root=tmp_path, split="train")
    assert dataset.cmap.N == spec.num_classes
    sample = dataset[0]
    expected = torch.from_numpy(raw_target.astype("int64")) + spec.label_offset
    assert torch.equal(sample["target"], expected)
    plt.close(dataset.plot(sample))
