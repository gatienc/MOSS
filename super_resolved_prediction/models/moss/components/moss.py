"""MOSS encoder: a U-TAE whose top level is on a finer grid than the input.

MOSS is the encoder shared by MOSS-Lite (supervised) and MOSS-Flow (discrete flow matching).
"""

from fractions import Fraction
from typing import get_args

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from super_resolved_prediction.models.moss.components.aligner import (
    S2_10M_BANDS,
    LucasKanadeAlign,
    Registration,
    lucas_kanade,
    temporal_median,
    translate,
)
from super_resolved_prediction.models.moss.components.utae import (
    UTAE,
    ConvBlock,
    PaddingMode,
    TemporallySharedBlock,
)


class UpsamplingInConv(TemporallySharedBlock):
    """Input-grid conv block, bilinear upsampling by ``scale``, a fine-grid conv block, then
    optional Lucas–Kanade registration of every date.

    Replaces the U-TAE ``in_conv``: the per-date maps it returns are on the input grid times
    ``scale`` and feed the first down block and the top skip connection. Unless ``registration``
    is ``"none"``, every date is translated onto the temporal median of the valid dates; padded
    dates stay equal to ``pad_value``. The shift is estimated on the input grid, scaled by
    ``scale`` and applied to every fine-grid channel. ``"projected"`` computes it from a learned
    1×1 conv–ReLU–conv projection of the input bands onto one channel and its temporal median,
    bounded by two input pixels; ``"gauss_newton"`` uses the ``lucas_kanade`` shift of the input's
    10 m bands onto their temporal median, bounded by one input pixel.

    Args:
        in_conv: Input-grid conv block.
        conv: Fine-grid conv block.
        scale: Fine grid size over the input grid size.
        pad_value: Value of the padded dates.
        registration: Shift estimate (``Registration``).
        input_dim: Input bands, the input of the ``"projected"`` projection.
        input_width: Hidden channels of the ``"projected"`` projection.
    """

    pad_value: float

    def __init__(
        self,
        in_conv: ConvBlock,
        conv: ConvBlock,
        scale: Fraction,
        pad_value: float,
        registration: Registration,
        input_dim: int,
        input_width: int,
    ) -> None:
        super().__init__(pad_value=pad_value)
        assert registration in get_args(Registration), registration
        self.in_conv = in_conv
        self.conv = conv
        self.scale = scale
        self.registration = registration
        if registration == "projected":
            self.projection = nn.Sequential(
                nn.Conv2d(input_dim, input_width, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(input_width, 1, kernel_size=1),
            )
            self.lucas_kanade = LucasKanadeAlign(1, max_shift=2.0)

    def forward(self, input: Tensor) -> Tensor:
        h, w = input.shape[-2:]
        size = (round(h * self.scale), round(w * self.scale))
        return self.conv(F.interpolate(self.in_conv(input), size=size, mode="bilinear"))

    def smart_forward(self, input: Tensor) -> Tensor:
        """Map a (B, T, C, H, W) series to (B, T, width, H·scale, W·scale) registered features."""
        out = super().smart_forward(input)
        if self.registration == "none":
            return out
        assert input.dim() == 5, input.shape
        b, t = input.shape[:2]
        pad_mask = (input == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)  # BxT
        if self.registration == "gauss_newton":
            bands = input[:, :, list(S2_10M_BANDS)]
            shifts = lucas_kanade(bands, temporal_median(bands, pad_mask))
        else:
            keys = self.projection(input.flatten(0, 1)).unflatten(0, (b, t))
            shifts = self.lucas_kanade(keys, temporal_median(keys, pad_mask))
        out = translate(out.flatten(0, 1), shifts * float(self.scale)).unflatten(0, (b, t))
        return out.masked_fill(pad_mask[:, :, None, None, None], self.pad_value)


class MOSS(UTAE):
    """U-TAE with a super-resolved top level.

    ``in_conv`` is an ``UpsamplingInConv``: a conv block on the input grid (``input_width``,
    ``input_repetitions``), bilinear upsampling onto the fine grid (``fine_scale`` times the input
    grid), and a fine conv block
    (``fine_width``, ``fine_repetitions``), optionally followed by the Lucas–Kanade registration
    of the dates (``registration``; ``"none"`` by default). The U-TAE below it (down blocks, LTAE,
    attention-weighted skips, up blocks) starts from the fine grid: ``utae_encoder_widths`` and
    ``utae_encoder_repetitions`` are those of the down blocks (one per level below the fine grid),
    ``utae_decoder_widths`` and ``utae_decoder_repetitions`` those of the up blocks (top to
    bottom, the last one outputs the level above the bottleneck; the bottleneck width is
    ``utae_encoder_widths[-1]``). The top skip aggregates the fine-grid dates via the
    ``TemporalAggregator``; the top up block upsamples bilinearly before its conv. The output is
    on the fine grid, ``utae_decoder_widths[0]`` channels.

    The fine grid size must be divisible by ``2 ** len(utae_encoder_widths)``; ``UTAEModel`` pads the
    input for it.

    Args:
        input_width: Channels of the input-grid conv block.
        input_repetitions: Number of 3×3 convs of the input-grid conv block.
        fine_width: Channels of the fine-grid conv block, and of the top skip.
        fine_repetitions: Number of 3×3 convs of the fine-grid conv block.
        fine_scale: Fine grid size over the input grid size: a simple fraction, such as 2 or
            4/3, so the fine grid is exact for any input GSD.
        registration: Shift estimate of the dates (``Registration``, see ``UpsamplingInConv``).
        Every other argument is the ``UTAE`` one.
    """

    bilinear_top_up_block = True

    def __init__(
        self,
        input_dim: int,
        input_width: int,
        fine_width: int,
        utae_encoder_widths: list[int],
        utae_decoder_widths: list[int],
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
        input_repetitions: int = 2,
        fine_repetitions: int = 1,
        fine_scale: float = 2.0,
        registration: Registration = "none",
        ltae_target_doy_query: bool = False,
        ltae_target_doy_rel_bias: bool = False,
    ) -> None:
        assert len(utae_encoder_widths) == len(utae_decoder_widths)
        if utae_encoder_repetitions is None:
            utae_encoder_repetitions = [2] * len(utae_encoder_widths)
        # The parent U-TAE counts the fine level as its level 0; its in_conv is replaced below.
        super().__init__(
            input_dim,
            [fine_width, *utae_encoder_widths],
            [*utae_decoder_widths, utae_encoder_widths[-1]],
            str_conv_k,
            str_conv_s,
            str_conv_p,
            agg_mode,
            encoder_norm,
            n_head,
            d_model,
            d_k,
            pad_value,
            padding_mode,
            [fine_repetitions, *utae_encoder_repetitions],
            utae_decoder_repetitions,
            ltae_target_doy_query=ltae_target_doy_query,
            ltae_target_doy_rel_bias=ltae_target_doy_rel_bias,
        )
        self.output_scale = Fraction(fine_scale).limit_denominator(100)
        assert abs(self.output_scale - fine_scale) < 1e-9, f"fine_scale={fine_scale} is not simple"
        self.in_conv = UpsamplingInConv(
            ConvBlock(
                nkernels=[input_dim] + [input_width] * input_repetitions,
                norm=encoder_norm,
                padding_mode=padding_mode,
            ),
            ConvBlock(
                nkernels=[input_width] + [fine_width] * fine_repetitions,
                norm=encoder_norm,
                padding_mode=padding_mode,
            ),
            self.output_scale,
            pad_value,
            registration,
            input_dim,
            input_width,
        )
