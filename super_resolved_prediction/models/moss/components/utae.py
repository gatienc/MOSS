"""U-TAE: U-Net with Temporal Attention Encoder for satellite time series.

Based on the paper "Panoptic Segmentation of Satellite Image Time Series with
Convolutional Temporal Attention Networks" (Garnot & Landrieu, ICCV 2021).
Ported from https://github.com/VSainteuf/utae-paps (MIT License).

Differences from utae-paps:
- The U-TAE is always an encoder: it returns the last decoder feature map and a separate head
  produces the predictions (no ``out_conv``, ``encoder`` or ``return_maps`` options).
- ``smart_forward`` never builds a full-size dummy input to infer the output shape (that doubled
  the memory and overflowed 2^31-element tensors on large inputs). It runs every frame and resets
  the pads, so ``torch.compile`` captures the encoder in one graph; only a BatchNorm block in
  training skips the pads, so its statistics see valid frames only.
- ``TemporalAggregator`` always applies the pad mask instead of branching on ``pad_mask.any()``
  (identical output, no data-dependent branch for ``torch.compile``).
- The LTAE input GroupNorm skips padded dates (see ``ltae.py``).
- ``utae_encoder_repetitions`` / ``utae_decoder_repetitions`` set the number of 3×3 convs of each
  block (deeper blocks, same resolutions); the default 2 is the utae-paps architecture.
"""

from fractions import Fraction
from typing import ClassVar, Literal, cast

import torch
import torch.nn as nn

from super_resolved_prediction.models.moss.components.ltae import LTAE2d
from super_resolved_prediction.models.moss.components.norm import build_norm_layer

PaddingMode = Literal["zeros", "reflect", "replicate", "circular"]


class UTAE(nn.Module):
    """U-Net with Temporal Attention Encoder for spatio-temporal encoding of SITS.

    Processes a sequence of (B, T, C, H, W) images through a shared spatial encoder,
    fuses temporal information with an LTAE at the bottleneck, then decodes back to
    spatial feature maps using attention-weighted skip connections.

    Args:
        input_dim: Number of input channels per timestep.
        utae_encoder_widths: Channel widths for each encoder stage (top to bottom).
            Length defines the number of stages (downsampling steps + 1).
        utae_decoder_widths: Channel widths for each decoder stage (top to bottom).
            Must have same length as utae_encoder_widths, with same bottom width.
        utae_encoder_repetitions: Number of 3×3 convs of each encoder block (the input block, then
            one down block per later stage), one per ``utae_encoder_widths`` entry. A down block
            has one strided conv, then that many 3×3 convs (at least 2: the first sets the width,
            the others are the residual branch). ``None`` is 2 everywhere, the utae-paps
            architecture.
        utae_decoder_repetitions: Number of 3×3 convs after the skip concatenation of each up
            block (at least 2, as in a down block), one per decoder stage but the bottom one
            (``len(utae_decoder_widths) - 1`` entries, top to bottom). ``None`` is 2 everywhere.
        str_conv_k: Kernel size for strided up/down convolutions.
        str_conv_s: Stride for strided up/down convolutions.
        str_conv_p: Padding for strided up/down convolutions.
        agg_mode: Skip connection aggregation mode:
            - ``att_group``: Attention-weighted average with channel grouping.
            - ``att_mean``: Attention-weighted average across heads.
            - ``mean``: Simple temporal average excluding padded dates.
        encoder_norm: Normalization type for encoder (``group``, ``batch``, ``instance``).
        n_head: Number of attention heads in LTAE.
        d_model: LTAE model dimension (input is projected to this).
        d_k: LTAE key-query dimension.
        pad_value: Value used for temporal padding (used for pad masks).
        padding_mode: Spatial padding strategy for convolutions.
    """

    # Output grid size over the input grid size; ``MOSS`` decodes onto a finer grid.
    output_scale: Fraction = Fraction(1)
    # ``MOSS`` upsamples onto its top level bilinearly instead of with a transposed conv.
    bilinear_top_up_block: ClassVar[bool] = False

    def __init__(
        self,
        input_dim: int,
        utae_encoder_widths: list[int] | None = None,
        utae_decoder_widths: list[int] | None = None,
        str_conv_k: int = 4,
        str_conv_s: int = 2,
        str_conv_p: int = 1,
        agg_mode: str = "att_group",
        encoder_norm: str = "group",
        n_head: int = 16,
        d_model: int = 256,
        d_k: int = 4,
        pad_value: float = 0.0,
        padding_mode: PaddingMode = "reflect",
        utae_encoder_repetitions: list[int] | None = None,
        utae_decoder_repetitions: list[int] | None = None,
        ltae_target_doy_query: bool = False,
        ltae_target_doy_rel_bias: bool = False,
    ) -> None:
        super().__init__()
        if utae_encoder_widths is None:
            utae_encoder_widths = [64, 64, 64, 128]
        if utae_decoder_widths is None:
            utae_decoder_widths = [32, 32, 64, 128]
        if utae_encoder_repetitions is None:
            utae_encoder_repetitions = [2] * len(utae_encoder_widths)
        if utae_decoder_repetitions is None:
            utae_decoder_repetitions = [2] * (len(utae_decoder_widths) - 1)
        assert (
            len(utae_encoder_widths) == len(utae_decoder_widths) == len(utae_encoder_repetitions)
        )
        assert len(utae_decoder_repetitions) == len(utae_decoder_widths) - 1
        assert utae_encoder_widths[-1] == utae_decoder_widths[-1]

        self.n_stages = len(utae_encoder_widths)
        self.utae_encoder_widths = utae_encoder_widths
        self.utae_decoder_widths = utae_decoder_widths
        self.pad_value = pad_value

        self.in_conv: TemporallySharedBlock = ConvBlock(
            nkernels=[input_dim] + [utae_encoder_widths[0]] * utae_encoder_repetitions[0],
            pad_value=pad_value,
            norm=encoder_norm,
            padding_mode=padding_mode,
        )
        self.down_blocks = nn.ModuleList(
            DownConvBlock(
                d_in=utae_encoder_widths[i],
                d_out=utae_encoder_widths[i + 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                pad_value=pad_value,
                norm=encoder_norm,
                padding_mode=padding_mode,
                repetitions=utae_encoder_repetitions[i + 1],
            )
            for i in range(self.n_stages - 1)
        )
        self.up_blocks = nn.ModuleList(
            UpConvBlock(
                d_in=utae_decoder_widths[i],
                d_out=utae_decoder_widths[i - 1],
                d_skip=utae_encoder_widths[i - 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                norm="batch",
                padding_mode=padding_mode,
                repetitions=utae_decoder_repetitions[i - 1],
                bilinear=i == 1 and self.bilinear_top_up_block,
            )
            for i in range(self.n_stages - 1, 0, -1)
        )
        self.temporal_encoder = LTAE2d(
            in_channels=utae_encoder_widths[-1],
            d_model=d_model,
            n_head=n_head,
            mlp=[d_model, utae_encoder_widths[-1]],
            return_att=True,
            d_k=d_k,
            target_doy_query=ltae_target_doy_query,
            target_doy_rel_bias=ltae_target_doy_rel_bias,
        )
        self.temporal_aggregator = TemporalAggregator(mode=agg_mode)

    def forward(
        self,
        input: torch.Tensor,
        temporal_embedding: torch.Tensor | None = None,
        target_doy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a (B, T, C, H, W) time series into a (B, utae_decoder_widths[0], H', W') feature
        map.

        ``(H', W')`` is ``(H, W)`` times ``output_scale``.

        Args:
            input: Satellite time series; dates equal to ``pad_value`` everywhere are padding.
            temporal_embedding: (B, T) day-of-year positions, or ``None`` for no positional
                encoding.
            target_doy: Optional (B,) target acquisition day-of-year for LTAE attention
                conditioning.
        """
        pad_mask = (input == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)  # BxT
        out = self.in_conv.smart_forward(input)
        feature_maps = [out]
        # SPATIAL ENCODER
        for down_block in cast(list[DownConvBlock], self.down_blocks):
            out = down_block.smart_forward(feature_maps[-1])
            feature_maps.append(out)
        # TEMPORAL ENCODER
        out, att = self.temporal_encoder(
            feature_maps[-1],
            temporal_embedding=temporal_embedding,
            pad_mask=pad_mask,
            target_doy=target_doy,
        )
        # SPATIAL DECODER
        for i, up_block in enumerate(self.up_blocks):
            skip = self.temporal_aggregator(
                feature_maps[-(i + 2)], pad_mask=pad_mask, attn_mask=att
            )
            out = up_block(out, skip)
        return out


class TemporallySharedBlock(nn.Module):
    """Base class for blocks that share weights across the temporal dimension.

    ``smart_forward`` merges the batch and temporal dimensions of a 5-D input, applies the block to
    every (batch x date) position, and restores the temporal dimension.
    """

    def __init__(self, pad_value: float | None = None) -> None:
        super().__init__()
        self.pad_value = pad_value

    def smart_forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply the block to a 4-D (B, C, H, W) or 5-D (B, T, C, H, W) input.

        Padded frames are reset to ``pad_value``. A BatchNorm block in training skips them, so its
        statistics only see valid frames. Every other block normalizes each frame on its own, so
        it runs every frame and resets the pads afterwards: shapes then do not depend on the
        data, which lets ``torch.compile`` capture the encoder without graph breaks.
        """
        if input.dim() == 4:
            return self.forward(input)

        b, t, c, h, w = input.shape
        out = input.view(b * t, c, h, w)
        if self.pad_value is not None:
            pad_mask = (out == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)
            batch_statistics = self.training and any(
                isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)) for module in self.modules()
            )
            if not batch_statistics:
                out = self.forward(out).masked_fill(pad_mask[:, None, None, None], self.pad_value)
            elif pad_mask.any():
                valid = self.forward(out[~pad_mask])
                temp = valid.new_full((b * t, *valid.shape[1:]), self.pad_value)
                temp[~pad_mask] = valid
                out = temp
            else:
                out = self.forward(out)
        else:
            out = self.forward(out)
        _, c, h, w = out.shape
        return out.view(b, t, c, h, w)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ConvLayer(nn.Module):
    """A sequence of Conv2d → Norm → ReLU layers.

    Args:
        nkernels: List of channel sizes, one per conv layer.
        norm: Normalization type (``batch``, ``instance``, ``group``, or None).
        k: Kernel size.
        s: Stride.
        p: Padding.
        n_groups: Number of groups for GroupNorm.
        last_relu: Whether to apply ReLU after the final conv.
        padding_mode: Convolution padding mode.
    """

    def __init__(
        self,
        nkernels: list[int],
        norm: str | None = "batch",
        k: int = 3,
        s: int = 1,
        p: int = 1,
        n_groups: int = 4,
        last_relu: bool = True,
        padding_mode: PaddingMode = "reflect",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []

        for i in range(len(nkernels) - 1):
            layers.append(
                nn.Conv2d(
                    in_channels=nkernels[i],
                    out_channels=nkernels[i + 1],
                    kernel_size=k,
                    padding=p,
                    stride=s,
                    padding_mode=padding_mode,
                )
            )
            nl = build_norm_layer(norm, nkernels[i + 1], n_groups)
            if nl is not None:
                layers.append(nl)
            if last_relu or i < len(nkernels) - 2:
                layers.append(nn.ReLU())

        self.conv = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.conv(input)


class ConvBlock(TemporallySharedBlock):
    """A single convolutional block (ConvLayer) shared across timesteps."""

    def __init__(
        self,
        nkernels: list[int],
        pad_value: float | None = None,
        norm: str | None = "batch",
        last_relu: bool = True,
        padding_mode: PaddingMode = "reflect",
    ) -> None:
        super().__init__(pad_value=pad_value)
        self.conv = ConvLayer(
            nkernels=nkernels, norm=norm, last_relu=last_relu, padding_mode=padding_mode
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.conv(input)


class DownConvBlock(TemporallySharedBlock):
    """Downsampling block: one stride conv, then ``repetitions`` 3×3 convs.

    The first 3×3 conv maps ``d_in`` to ``d_out``; the ``repetitions - 1`` others are a residual
    branch.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        k: int,
        s: int,
        p: int,
        pad_value: float | None = None,
        norm: str = "batch",
        padding_mode: PaddingMode = "reflect",
        repetitions: int = 2,
    ) -> None:
        super().__init__(pad_value=pad_value)
        assert repetitions >= 2, repetitions
        self.down = ConvLayer(
            nkernels=[d_in, d_in], norm=norm, k=k, s=s, p=p, padding_mode=padding_mode
        )
        self.conv1 = ConvLayer(nkernels=[d_in, d_out], norm=norm, padding_mode=padding_mode)
        self.conv2 = ConvLayer(
            nkernels=[d_out] * repetitions, norm=norm, padding_mode=padding_mode
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = self.down(input)
        out = self.conv1(out)
        out = out + self.conv2(out)
        return out


class UpConvBlock(nn.Module):
    """Upsampling block: transposed conv, concat with the 1×1-conv skip, ``repetitions`` 3×3
    convs.

    The first 3×3 conv maps the concatenation to ``d_out``; the ``repetitions - 1`` others are a
    residual branch. With ``bilinear``, the transposed conv is a bilinear ``s``× upsampling and a
    conv3×3.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        k: int,
        s: int,
        p: int,
        norm: str = "batch",
        d_skip: int | None = None,
        padding_mode: PaddingMode = "reflect",
        repetitions: int = 2,
        bilinear: bool = False,
    ) -> None:
        super().__init__()
        assert repetitions >= 2, repetitions
        d = d_out if d_skip is None else d_skip
        self.skip_conv = nn.Sequential(
            nn.Conv2d(in_channels=d, out_channels=d, kernel_size=1),
            nn.BatchNorm2d(d),
            nn.ReLU(),
        )
        upsample: list[nn.Module] = (
            [
                nn.Upsample(scale_factor=s, mode="bilinear"),
                nn.Conv2d(d_in, d_out, kernel_size=3, padding=1, padding_mode=padding_mode),
            ]
            if bilinear
            else [nn.ConvTranspose2d(d_in, d_out, kernel_size=k, stride=s, padding=p)]
        )
        self.up = nn.Sequential(*upsample, nn.BatchNorm2d(d_out), nn.ReLU())
        self.conv1 = ConvLayer(nkernels=[d_out + d, d_out], norm=norm, padding_mode=padding_mode)
        self.conv2 = ConvLayer(
            nkernels=[d_out] * repetitions, norm=norm, padding_mode=padding_mode
        )

    def forward(self, input: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        out = self.up(input)
        out = torch.cat([out, self.skip_conv(skip)], dim=1)
        out = self.conv1(out)
        out = out + self.conv2(out)
        return out


class TemporalAggregator(nn.Module):
    """Aggregate (B, T, C, H, W) skip feature maps into (B, C, H, W), excluding padded dates.

    Args:
        mode: ``att_group`` (attention-weighted average, one LTAE head per channel group),
            ``att_mean`` (attention averaged over heads), or ``mean`` (plain average).
    """

    def __init__(self, mode: str = "mean") -> None:
        super().__init__()
        self.mode = mode

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor, attn_mask: torch.Tensor
    ) -> torch.Tensor:
        """Aggregate ``x`` with the (B, T) ``pad_mask`` and (heads, B, T, h, w) ``attn_mask``."""
        valid = (~pad_mask).float()
        if self.mode == "att_group":
            n_heads, b, t, h, w = attn_mask.shape
            attn = attn_mask.view(n_heads * b, t, h, w)
            if x.shape[-2] > w:
                attn = nn.Upsample(size=x.shape[-2:], mode="bilinear", align_corners=False)(attn)
            else:
                attn = nn.AvgPool2d(kernel_size=w // x.shape[-2])(attn)
            attn = attn.view(n_heads, b, t, *x.shape[-2:])
            attn = attn * valid[None, :, :, None, None]
            out = torch.stack(x.chunk(n_heads, dim=2))  # hxBxTxC/hxHxW
            out = attn[:, :, :, None, :, :] * out
            out = out.sum(dim=2)  # sum on temporal dim -> hxBxC/hxHxW
            return torch.cat([group for group in out], dim=1)  # -> BxCxHxW
        if self.mode == "att_mean":
            attn = attn_mask.mean(dim=0)  # average over heads -> BxTxHxW
            attn = nn.Upsample(size=x.shape[-2:], mode="bilinear", align_corners=False)(attn)
            attn = attn * valid[:, :, None, None]
            return (x * attn[:, :, None, :, :]).sum(dim=1)
        out = x * valid[:, :, None, None, None]
        return out.sum(dim=1) / valid.sum(dim=1)[:, None, None, None]
