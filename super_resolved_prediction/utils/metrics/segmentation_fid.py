"""Frechet and kernel Inception distances between palette renders of segmentation maps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from lightning.pytorch import LightningModule
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.typing import ColorType
from torch import Tensor, nn
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance
from torchmetrics.image.kid import poly_kernel
from torchmetrics.utilities import dim_zero_cat


def segmentation_palette(cmap: ListedColormap) -> Tensor:
    """Convert a dataset colormap into a ``(num_classes, 3)`` uint8 palette."""
    colors = cast(Sequence[ColorType], cmap.colors)
    return torch.tensor(
        [tuple(round(channel * 255) for channel in to_rgb(color)) for color in colors],
        dtype=torch.uint8,
    )


def render_segmentation_rgb(
    labels: Tensor, palette: Tensor, ignore_index: int, void_mask: Tensor | None = None
) -> Tensor:
    """Render ``(batch, height, width)`` label maps as palette RGB uint8 images.

    Ignore-index and out-of-range pixels render as white. Predictions never carry the ignore
    index, so pass the target's void pixels as ``void_mask`` to also render them white on the
    prediction: void regions then look identical on ground-truth and prediction renders.
    """
    valid = labels.ge(0) & labels.lt(len(palette)) & labels.ne(ignore_index)
    if void_mask is not None:
        valid &= ~void_mask
    rendered = palette[labels.clamp(0, len(palette) - 1)]
    rendered[~valid] = 255
    return rendered.permute(0, 3, 1, 2).contiguous()


# Side of the native-resolution patches of pFID/pKID, close to Inception's 299 px input.
PATCH_SIZE = 250


def patch_grid(images: Tensor) -> Tensor:
    """Cut ``(B, C, H, W)`` renders into a grid of about ``PATCH_SIZE`` px patches, row-major.

    A side gets ``side // PATCH_SIZE`` patches (at least one), and must divide by that number: 512
    px gives 2 patches of 256, 1000 px 4 of 250, 1200 px 4 of 300, 1280 px 5 of 256.
    """
    height, width = images.shape[-2:]
    rows, cols = max(height // PATCH_SIZE, 1), max(width // PATCH_SIZE, 1)
    assert height % rows == 0 and width % cols == 0, (height, width)
    patches = images.unflatten(2, (rows, height // rows)).unflatten(4, (cols, width // cols))
    return patches.permute(0, 2, 4, 1, 3, 5).flatten(0, 2).contiguous()


def blockwise_poly_mmd(real: Tensor, fake: Tensor, block_entries: int = 1 << 26) -> Tensor:
    """Unbiased MMD² of torchmetrics' ``poly_mmd``, summed over row blocks of the kernels.

    ``poly_mmd`` holds three ``N × N`` kernels at once (about 60 GB in float64 for FLAIR-HUB's
    50,700 test samples); row blocks of at most ``block_entries`` kernel entries (512 MB in float64)
    keep memory bounded whatever the set sizes (FLAIR-HUB's p-KID has 202,800 patches, next to the
    model on the GPU). The sets may differ in
    size: each within-set sum is divided by its number of distinct pairs, the cross sum by
    ``m n``, which is ``poly_mmd`` when they do not. The block sums are added in float64, so
    float32 features (e.g. on a GPU) only round the kernel values.
    """
    assert real.shape[1:] == fake.shape[1:], (real.shape, fake.shape)
    m, n = len(real), len(fake)
    block_size = max(1, block_entries // max(m, n))

    def within(features: Tensor) -> Tensor:
        total = features.new_zeros((), dtype=torch.float64)
        for start in range(0, len(features), block_size):
            kernel = poly_kernel(features[start : start + block_size], features)
            total = total + kernel.sum(dtype=torch.float64) - kernel.diagonal(start).double().sum()
        return total

    cross = real.new_zeros((), dtype=torch.float64)
    for start in range(0, m, block_size):
        cross = cross + poly_kernel(real[start : start + block_size], fake).sum(
            dtype=torch.float64
        )
    return within(real) / (m * (m - 1)) + within(fake) / (n * (n - 1)) - 2 * cross / (m * n)


class SegmentationFID(nn.Module):
    """FID and KID between RGB renders of predicted and ground-truth segmentation maps.

    Uses the classic pretrained InceptionV3 weights ported from pytorch-fid (mseitzer), through
    torchmetrics' default ``FrechetInceptionDistance`` settings (pool3, 2048-d features). KID
    (Bińkowski et al., 2018) shares that network and uses the paper's cubic polynomial kernel.
    Ground-truth renders form the real set and prediction renders the generated set. pFID and
    pKID (patch FID of Chai et al., 2022) are the same distances on the ``patch_grid`` patches of
    each render: Inception sees them near their native resolution, where its 299 px resize of a
    full render (e.g. 1200 px on VermontLC) hides detail.
    """

    # Loosely typed because ty resolves ``Metric.update``/``compute`` as a union with the
    # abstract ``*_, **__`` base variants and flags every concrete call.
    fid: Any
    kid: Any
    pfid: Any
    pkid: Any

    def __init__(self, cmap: ListedColormap, ignore_index: int) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.register_buffer("palette", segmentation_palette(cmap))
        self.fid = FrechetInceptionDistance(feature=2048)
        self.kid = KernelInceptionDistance(feature=self.fid.inception)
        self.pfid = FrechetInceptionDistance(feature=self.fid.inception)
        self.pkid = KernelInceptionDistance(feature=self.fid.inception)

    def update(self, prediction: Tensor, target: Tensor) -> None:
        """Accumulate rendered prediction (fake) and ground-truth (real) Inception features.

        The full renders feed ``fid``/``kid`` and their patches ``pfid``/``pkid``.

        Runs in float32 even under mixed-precision autocast: bf16 Inception features and a
        bf16 matrix square root would round the FID (e.g. to even integers above 256).
        """
        palette = cast(Tensor, self.palette)
        # Mask the target's void pixels on the prediction too, as in the test visualizations:
        # otherwise only the real renders have white void regions.
        void = target.eq(self.ignore_index)
        with torch.autocast(target.device.type, enabled=False):
            real = render_segmentation_rgb(target, palette, self.ignore_index)
            fake = render_segmentation_rgb(prediction, palette, self.ignore_index, void)
            for metric in (self.fid, self.kid):
                metric.update(real, real=True)
                metric.update(fake, real=False)
            real, fake = patch_grid(real), patch_grid(fake)
            for metric in (self.pfid, self.pkid):
                metric.update(real, real=True)
                metric.update(fake, real=False)

    def compute(self) -> dict[str, Tensor]:
        """Compute ``fid``, ``kid``, ``pfid`` and ``pkid`` between the feature sets, in float32.

        All are NaN when either set holds fewer than two renders: the metrics are undefined there
        (single-sample test sets in tiny evaluation fixtures).
        """
        names = ("fid", "kid", "pfid", "pkid")
        if (
            int(self.fid.real_features_num_samples) < 2
            or int(self.fid.fake_features_num_samples) < 2
        ):
            return {name: torch.tensor(float("nan")) for name in names}
        palette = cast(Tensor, self.palette)
        distances: dict[str, Tensor] = {}
        with torch.autocast(palette.device.type, enabled=False):
            for prefix, fid, kid in (("", self.fid, self.kid), ("p", self.pfid, self.pkid)):
                # KID is the unbiased MMD² over every sample, not torchmetrics' random-subset
                # mean: it is that mean's expectation, needs no subset size (the default 1000
                # exceeds small test sets) and adds no sampling noise.
                with kid.sync_context():
                    distances[f"{prefix}kid"] = blockwise_poly_mmd(
                        dim_zero_cat(kid.real_features).double(),
                        dim_zero_cat(kid.fake_features).double(),
                    ).float()
                distances[f"{prefix}fid"] = fid.compute().float()
        return {name: distances[name] for name in names}

    def reset(self) -> None:
        """Clear the accumulated feature sets."""
        for metric in (self.fid, self.kid, self.pfid, self.pkid):
            metric.reset()


def dataset_test_cmap(module: LightningModule) -> ListedColormap:
    """Fetch the test dataset's segmentation colormap through the datamodule."""
    datamodule = getattr(module.trainer, "datamodule", None)
    if datamodule is None:
        raise RuntimeError("fid_metric=True requires the module to be attached to a Trainer.")
    dataset = datamodule.data_test
    cmap = getattr(dataset, "cmap", None)
    if cmap is None:
        raise RuntimeError(
            f"fid_metric=True requires the test dataset to define a class colormap (`cmap`); "
            f"got {type(dataset).__name__} without one."
        )
    return cast(ListedColormap, cmap)
