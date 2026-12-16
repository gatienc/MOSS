"""Sinusoidal temporal embedding for time series transformer models.

Ported from https://github.com/VSainteuf/utae-paps (MIT License).
"""

import torch
import torch.nn as nn


class TemporalEmbedding(nn.Module):
    """Sinusoidal temporal embedding for temporal sequences.

    Encodes time positions using sine/cosine functions of different frequencies,
    as described in the Transformer paper. For each position t, the encoding
    at dimension i is sin(t / T^(2i/d)) for even i and cos(t / T^(2i/d)) for odd i.

    Args:
        d: Dimension of the temporal embedding.
        T: Period hyperparameter controlling the frequency range.
        repeat: If provided, repeats the encoding this many times along the last dim.
        offset: Offset for the frequency indices (default 0).
    """

    freq_denom: torch.Tensor

    def __init__(self, d: int, T: int = 1000, repeat: int | None = None, offset: int = 0) -> None:
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        self.register_buffer(
            "freq_denom",
            torch.pow(T, 2 * (torch.arange(offset, offset + d).float() // 2) / d),
        )

    def forward(self, dates: torch.Tensor) -> torch.Tensor:
        """Compute temporal embeddings for given day-of-year positions.

        Args:
            dates: Tensor of shape (B, T) containing day-of-year positions.

        Returns:
            Tensor of shape (B, T, d) (or (B, T, d * repeat) when ``repeat`` is set).
        """
        sinusoid_table = dates[:, :, None] / self.freq_denom[None, None, :]  # B x T x C
        sinusoid_table[:, :, 0::2] = torch.sin(sinusoid_table[:, :, 0::2])
        sinusoid_table[:, :, 1::2] = torch.cos(sinusoid_table[:, :, 1::2])

        if self.repeat is not None:
            sinusoid_table = torch.cat([sinusoid_table for _ in range(self.repeat)], dim=-1)

        return sinusoid_table
