"""Scientific contracts for PASTIS temporal transforms and collation."""

from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from super_resolved_prediction.datamodules.pastisr1m import PASTISR1mTransforms
from super_resolved_prediction.datasets.pastisr1m import PASTISR1mDataset, PastisSample
from super_resolved_prediction.utils.dataset import pad_time_series_collate
from tests.helpers.pastis import write_pastis_fixture


def _patterned_sample(frames: int) -> PastisSample:
    """Build one small S2 sample with identifiable spatial/temporal values."""
    spatial = torch.arange(10 * 4 * 4, dtype=torch.float32).reshape(1, 10, 4, 4)
    s2 = spatial + 12.0 + torch.arange(frames).view(frames, 1, 1, 1) * 1000.0
    return cast(
        PastisSample,
        {
            "s2": s2,
            "date_s2": np.array(
                [np.datetime64("2020-01-01") + np.timedelta64(31 * i, "D") for i in range(frames)]
            ),
            "target": torch.arange(40 * 40).reshape(40, 40),
        },
    )


def test_pastis_transform_normalizes_and_encodes_dates() -> None:
    """S2 is z-scored per band and dates become day deltas from ``reference_date``."""
    transform = PASTISR1mTransforms(
        train=False,
        mean_s2=(10.0,) * 10,
        std_s2=(2.0,) * 10,
        reference_date="2020-01-01",
    )

    sample = transform(_patterned_sample(3))

    assert sample["s2"].shape == (3, 10, 4, 4)
    assert sample["target"].shape == (40, 40)
    s2_raw = _patterned_sample(3)["s2"]
    torch.testing.assert_close(sample["s2"], (s2_raw - 10.0) / 2.0)
    torch.testing.assert_close(sample["temporal_enc_s2"], torch.tensor([0.0, 31.0, 62.0]))
    assert "date_s2" not in sample


def test_pastis_collate_pads_frames_and_embeddings_with_distinct_sentinels() -> None:
    """A shorter sequence gets zero image frames and ``-1`` temporal embeddings."""
    transform = PASTISR1mTransforms(
        train=False,
        mean_s2=(10.0,) * 10,
        std_s2=(2.0,) * 10,
        reference_date="2020-01-01",
    )
    first = transform(_patterned_sample(3))
    second = transform(_patterned_sample(1))
    batch = pad_time_series_collate([first, second])

    assert batch["s2"].shape == (2, 3, 10, 4, 4)
    assert batch["temporal_enc_s2"].shape == (2, 3)
    s2_raw = _patterned_sample(3)["s2"]
    torch.testing.assert_close(batch["s2"][0], (s2_raw - 10.0) / 2.0)
    torch.testing.assert_close(batch["s2"][1, 0], (s2_raw[0] - 10.0) / 2.0)
    assert torch.count_nonzero(batch["s2"][1, 1:]) == 0
    torch.testing.assert_close(
        batch["temporal_enc_s2"], torch.tensor([[0.0, 31.0, 62.0], [0.0, -1.0, -1.0]])
    )

    # Training pads every batch to ``train_frames`` (``pad_t``), even when all series are shorter.
    padded = pad_time_series_collate([first, second], pad_t=5)
    assert padded["s2"].shape == (2, 5, 10, 4, 4)
    assert padded["temporal_enc_s2"][:, 3:].eq(-1).all()
    assert torch.count_nonzero(padded["s2"][:, 3:]) == 0


@pytest.mark.parametrize("train_frames", [1, 2])
def test_pastis_train_frames_keep_frame_and_date_pairs_aligned(train_frames: int) -> None:
    """The training subset removes the same frames from imagery and temporal encoding."""
    transform = PASTISR1mTransforms(
        train=True,
        train_frames=train_frames,
        mean_s2=(10.0,) * 10,
        std_s2=(2.0,) * 10,
        reference_date="2020-01-01",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        sample = transform(_patterned_sample(3))

    assert sample["s2"].shape[0] == train_frames
    encodings = sample["temporal_enc_s2"]
    assert torch.equal(encodings, encodings.sort().values)
    dates_to_frame = {0.0: 0, 31.0: 1, 62.0: 2}
    for frame, date_offset in zip(sample["s2"], encodings, strict=True):
        source_frame = dates_to_frame[float(date_offset)]
        expected_top_left = (12.0 + source_frame * 1000.0 + 1 + 4 - 10.0) / 2.0
        torch.testing.assert_close(frame[0, 1, 1], torch.tensor(expected_top_left))


def test_pastis_train_frames_keep_short_series() -> None:
    """Series no longer than ``train_frames`` keep every frame in training and validation."""
    for train in (True, False):
        transform = PASTISR1mTransforms(
            train=train,
            train_frames=5,
            mean_s2=(10.0,) * 10,
            std_s2=(2.0,) * 10,
            reference_date="2020-01-01",
        )
        sample = transform(_patterned_sample(3))
        assert sample["s2"].shape[0] == 3


def test_pastis_val_keeps_evenly_spaced_dated_frames() -> None:
    """Validation keeps ``train_frames`` evenly spaced frames, both endpoints, with their dates."""
    transform = PASTISR1mTransforms(
        train=False,
        train_frames=2,
        mean_s2=(10.0,) * 10,
        std_s2=(2.0,) * 10,
        reference_date="2020-01-01",
    )
    sample = transform(_patterned_sample(3))

    assert sample["temporal_enc_s2"].tolist() == [0.0, 62.0]
    for frame, source_frame in zip(sample["s2"], (0, 2), strict=True):
        expected_top_left = (12.0 + source_frame * 1000.0 + 1 + 4 - 10.0) / 2.0
        torch.testing.assert_close(frame[0, 1, 1], torch.tensor(expected_top_left))


def test_pastis_dataset_cmap_and_plot(tmp_path: Path) -> None:
    root = write_pastis_fixture(tmp_path)
    dataset = PASTISR1mDataset(root, folds=(1,))
    assert dataset.cmap.N == len(dataset.classes) == 20
    plt.close(dataset.plot(dataset[0]))
