"""Contracts for the palette-rendered segmentation FID and KID metrics."""

from typing import Any

import pytest
import torch
import torch.nn as nn
from matplotlib.colors import ListedColormap
from torchmetrics.image import KernelInceptionDistance
from torchmetrics.image.kid import poly_kernel, poly_mmd
from torchmetrics.utilities import dim_zero_cat

from super_resolved_prediction.utils.metrics.segmentation_fid import (
    SegmentationFID,
    blockwise_poly_mmd,
    patch_grid,
    render_segmentation_rgb,
    segmentation_palette,
)


def test_segmentation_palette_converts_cmap_colors() -> None:
    """Colormap colors become a uint8 ``(num_classes, 3)`` palette."""
    palette = segmentation_palette(ListedColormap(("#000000", "#ff0000")))

    torch.testing.assert_close(palette, torch.tensor([[0, 0, 0], [255, 0, 0]], dtype=torch.uint8))


def test_render_maps_palette_and_whites_void_and_out_of_range() -> None:
    """Ignore-index and out-of-range labels render white; valid labels use the palette."""
    palette = segmentation_palette(ListedColormap(("#000000", "#ff0000")))
    labels = torch.tensor([[[-100, 0], [1, 5]]])

    rendered = render_segmentation_rgb(labels, palette, ignore_index=-100)

    assert rendered.shape == (1, 3, 2, 2) and rendered.dtype == torch.uint8
    expected = torch.tensor(
        [
            [[255, 0], [255, 255]],
            [[255, 0], [0, 255]],
            [[255, 0], [0, 255]],
        ],
        dtype=torch.uint8,
    )
    torch.testing.assert_close(rendered[0], expected)


def test_render_whites_prediction_on_target_void() -> None:
    """Prediction pixels on the target's void render white, as on the target render."""
    palette = segmentation_palette(ListedColormap(("#000000", "#ff0000")))
    target = torch.tensor([[[2, 1]]])
    prediction = torch.tensor([[[1, 1]]])

    rendered_target = render_segmentation_rgb(target, palette, ignore_index=2)
    rendered_prediction = render_segmentation_rgb(
        prediction, palette, ignore_index=2, void_mask=target.eq(2)
    )

    torch.testing.assert_close(rendered_prediction, rendered_target)


class _RecordingFrechet(nn.Module):
    """FID stand-in with two samples per set, recording the autocast state of each call."""

    real_features_num_samples = torch.tensor(2)
    fake_features_num_samples = torch.tensor(2)

    def __init__(self) -> None:
        super().__init__()
        self.autocast_seen: list[bool] = []

    def update(self, images: torch.Tensor, real: bool) -> None:
        self.autocast_seen.append(torch.is_autocast_enabled("cpu"))

    def compute(self) -> torch.Tensor:
        self.autocast_seen.append(torch.is_autocast_enabled("cpu"))
        return torch.tensor(21.9998, dtype=torch.float64)


class _FlatFeatures(nn.Module):
    """Inception stand-in: flattened renders in [0, 1], recording the autocast state."""

    def __init__(self) -> None:
        super().__init__()
        self.autocast_seen: list[bool] = []

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.autocast_seen.append(torch.is_autocast_enabled("cpu"))
        return images.flatten(1).double() / 255


def _stub_metric() -> SegmentationFID:
    metric = SegmentationFID(ListedColormap(("#000000", "#ff0000")), ignore_index=-100)
    metric.fid, metric.pfid = _RecordingFrechet(), _RecordingFrechet()
    metric.kid = KernelInceptionDistance(feature=_FlatFeatures())
    metric.pkid = KernelInceptionDistance(feature=_FlatFeatures())
    return metric


def test_distances_run_in_float32_under_mixed_precision_autocast() -> None:
    """bf16 autocast must not reach the Inception features, the Frechet distance or the MMD."""
    metric = _stub_metric()
    labels = torch.zeros(2, 4, 4, dtype=torch.long)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        metric.update(labels, labels)
        distances = metric.compute()

    for fid, kid in ((metric.fid, metric.kid), (metric.pfid, metric.pkid)):
        assert fid.autocast_seen == [False, False, False]
        assert kid.inception.autocast_seen == [False, False]
    assert {value.dtype for value in distances.values()} == {torch.float32}
    assert distances.keys() == {"fid", "kid", "pfid", "pkid"}


def test_kid_is_the_unbiased_mmd_over_every_sample() -> None:
    """KID equals torchmetrics' subset estimate when its single subset holds every sample."""
    metric = _stub_metric()
    # Any: ty resolves Metric.update/compute as a union with the abstract base variants.
    reference: Any = KernelInceptionDistance(feature=_FlatFeatures(), subsets=1, subset_size=6)
    generator = torch.Generator().manual_seed(0)
    target = torch.randint(0, 2, (6, 3, 3), generator=generator)
    prediction = torch.randint(0, 2, (6, 3, 3), generator=generator)
    palette = segmentation_palette(ListedColormap(("#000000", "#ff0000")))

    metric.update(prediction, target)
    reference.update(render_segmentation_rgb(target, palette, ignore_index=-100), real=True)
    reference.update(render_segmentation_rgb(prediction, palette, ignore_index=-100), real=False)
    kid_mean, _ = reference.compute()

    torch.testing.assert_close(metric.compute()["kid"], kid_mean.float())


def test_patch_grid_cuts_row_major_native_patches() -> None:
    """500 x 750 px gives 2 x 3 patches of 250 px; a render under 500 px is one patch."""
    images = torch.arange(2 * 500 * 750).reshape(2, 1, 500, 750)

    patches = patch_grid(images)

    assert patches.shape == (12, 1, 250, 250)
    for index, patch in enumerate(patches):
        sample, row, col = index // 6, index % 6 // 3, index % 3
        torch.testing.assert_close(
            patch, images[sample, :, row * 250 : (row + 1) * 250, col * 250 : (col + 1) * 250]
        )
    torch.testing.assert_close(patch_grid(images[..., :4, :4]), images[..., :4, :4])
    with pytest.raises(AssertionError):
        patch_grid(images[..., :501])  # 501 px is not 2 equal patches


def test_pkid_is_the_unbiased_mmd_over_every_patch() -> None:
    """pKID scores the 2 x 2 patches of each 500 px render, KID the full renders."""
    metric = _stub_metric()
    generator = torch.Generator().manual_seed(0)
    target = torch.randint(0, 2, (3, 500, 500), generator=generator)
    prediction = torch.randint(0, 2, (3, 500, 500), generator=generator)
    palette = segmentation_palette(ListedColormap(("#000000", "#ff0000")))
    real = render_segmentation_rgb(target, palette, ignore_index=-100)
    fake = render_segmentation_rgb(prediction, palette, ignore_index=-100)

    metric.update(prediction, target)
    distances = metric.compute()

    assert len(dim_zero_cat(metric.pkid.real_features)) == 12
    torch.testing.assert_close(
        distances["pkid"],
        blockwise_poly_mmd(
            patch_grid(real).flatten(1).double() / 255, patch_grid(fake).flatten(1).double() / 255
        ).float(),
    )


@pytest.mark.parametrize("block_size", [1, 4, 7])
def test_blockwise_poly_mmd_matches_full_kernels(block_size: int) -> None:
    """Row-block sums give torchmetrics' full-kernel MMD², including partial last blocks."""
    generator = torch.Generator().manual_seed(0)
    real, fake = torch.rand(2, 7, 5, generator=generator, dtype=torch.float64)

    torch.testing.assert_close(
        blockwise_poly_mmd(real, fake, block_size), poly_mmd(real, fake), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("block_size", [1, 4, 9])
def test_blockwise_poly_mmd_unequal_sizes(block_size: int) -> None:
    """Sets of different sizes: within-set sums over distinct pairs, cross sum over ``m n``."""
    generator = torch.Generator().manual_seed(0)
    real = torch.rand(9, 5, generator=generator, dtype=torch.float64)
    fake = torch.rand(4, 5, generator=generator, dtype=torch.float64)
    k_rr, k_ff, k_rf = poly_kernel(real, real), poly_kernel(fake, fake), poly_kernel(real, fake)
    expected = (
        (k_rr.sum() - k_rr.trace()) / (9 * 8)
        + (k_ff.sum() - k_ff.trace()) / (4 * 3)
        - 2 * k_rf.sum() / (9 * 4)
    )

    torch.testing.assert_close(
        blockwise_poly_mmd(real, fake, block_size), expected, rtol=1e-12, atol=1e-12
    )


def test_compute_reports_nan_until_two_samples_each() -> None:
    """FID and KID are undefined below two samples per set and are reported as NaN, not raised."""
    metric = SegmentationFID(ListedColormap(("#000000", "#ff0000")), ignore_index=-100)
    metric.fid.real_features_num_samples.fill_(1)
    metric.fid.fake_features_num_samples.fill_(3)

    assert all(torch.isnan(value) for value in metric.compute().values())

    metric.fid.real_features_num_samples.fill_(2)
    metric.fid.fake_features_num_samples.fill_(1)

    assert all(torch.isnan(value) for value in metric.compute().values())
