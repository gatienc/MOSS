"""Time-conditioned U-Net used by MOSS-Flow endpoint models."""

from typing import Any

import torch
from diffusers import UNet2DModel
from torch import Tensor, nn
from torch.nn import functional as F


class FlowUNet(nn.Module):
    """Predict raw task-head endpoint logits from a flow state and conditioning time.

    Conditioning time lives in ``[0, 1]``. Diffusers' time embedding is conventionally trained on
    diffusion timesteps, so it is scaled to ``[0, 1000]`` before passing it to the U-Net.
    """

    timestep_scale = 1000.0

    def __init__(
        self,
        channels: int = 19,
        base: int = 32,
        num_blocks: int = 4,
        layers_per_block: int = 1,
        max_channels: int | None = None,
    ) -> None:
        super().__init__()
        block_out_channels = tuple(
            min(base * 2**index, max_channels) if max_channels is not None else base * 2**index
            for index in range(num_blocks)
        )
        self.spatial_multiple = 2 ** (num_blocks - 1)
        self.unet: Any = UNet2DModel(
            sample_size=None,
            in_channels=channels,
            out_channels=channels,
            layers_per_block=layers_per_block,
            block_out_channels=block_out_channels,
            down_block_types=("DownBlock2D",) * num_blocks,
            up_block_types=("UpBlock2D",) * num_blocks,
            norm_num_groups=8,
            add_attention=False,
        )
        # A deterministic zero endpoint is preferable to a random initial flow. The composed
        # segmentation head maps it to uniform probabilities.
        nn.init.zeros_(self.unet.conv_out.weight)
        if self.unet.conv_out.bias is not None:
            nn.init.zeros_(self.unet.conv_out.bias)

    def condition_on(self, condition_channels: int) -> None:
        """Append randomly initialized fixed-condition channels to the input convolution.

        Idempotent: reloading a pickled ``FlowUNet`` re-runs ``__init__``, which must not
        append the conditioning channels a second time.
        """
        if getattr(self, "_condition_channels", None) == condition_channels:
            return
        input_conv = self.unet.conv_in
        conditioned_conv = nn.Conv2d(
            input_conv.in_channels + condition_channels,
            input_conv.out_channels,
            kernel_size=input_conv.kernel_size,
            stride=input_conv.stride,
            padding=input_conv.padding,
            bias=input_conv.bias is not None,
            device=input_conv.weight.device,
            dtype=input_conv.weight.dtype,
        )
        input_bias = input_conv.bias
        conditioned_bias = conditioned_conv.bias
        with torch.no_grad():
            conditioned_conv.weight[:, : input_conv.in_channels].copy_(input_conv.weight)
            if input_bias is not None and conditioned_bias is not None:
                conditioned_bias.copy_(input_bias)
        self.unet.conv_in = conditioned_conv
        self._condition_channels = condition_channels

    def forward(self, state: Tensor, time: Tensor) -> Tensor:
        """Predict raw endpoint parameters while preserving the input grid.

        Args:
            state: Flow state of shape ``(B, C, H, W)``.
            time: Per-sample conditioning scalar in ``[0, 1]`` (the discrete path's mixture
                weight ``kappa``).

        Returns:
            Raw endpoint parameters with the same spatial shape as ``state``.
        """
        height, width = state.shape[-2:]
        pad_height = (-height) % self.spatial_multiple
        pad_width = (-width) % self.spatial_multiple
        if pad_height or pad_width:
            state = F.pad(state, (0, pad_width, 0, pad_height), mode="reflect")
        prediction = self.unet(state, time * self.timestep_scale, return_dict=False)[0]
        return prediction[..., :height, :width]
