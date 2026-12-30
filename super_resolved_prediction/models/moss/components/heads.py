"""Direct SR head that maps U-TAE decoder features onto the target grid."""

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from super_resolved_prediction.models.moss.components.norm import build_norm_layer


class TargetDoyFiLM(nn.Module):
    """Zero-initialized sin/cos(DOY) AdaLN / FiLM conditioning on target-grid features.

    Encodes ``target_doy`` (day of year in ``[1, 366]``) with harmonic Fourier features
    ``[sin(2*pi*k*doy/365.25), cos(2*pi*k*doy/365.25)]`` for ``k = 1..num_harmonics``, projects
    through a small SiLU MLP whose final linear layer is zero-initialized, and modulates normalized
    features residually:

        ``y = x + LayerNorm_C(x) * gamma + beta``

    At initialization ``gamma = beta = 0`` so the module is an exact identity while providing
    immediate non-zero first-step gradients for both scale and shift.
    """

    freqs: Tensor

    def __init__(
        self,
        channels: int,
        *,
        hidden_dim: int = 64,
        num_harmonics: int = 2,
    ) -> None:
        super().__init__()
        if num_harmonics < 1:
            raise ValueError(f"num_harmonics must be >= 1, got {num_harmonics}")
        freqs = torch.arange(1, num_harmonics + 1, dtype=torch.float32) * (2.0 * math.pi / 365.25)
        self.register_buffer("freqs", freqs, persistent=False)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=channels, affine=False)
        out_proj = nn.Linear(hidden_dim, 2 * channels)
        nn.init.zeros_(out_proj.weight)
        nn.init.zeros_(out_proj.bias)
        self.mlp = nn.Sequential(
            nn.Linear(2 * num_harmonics, hidden_dim),
            nn.SiLU(),
            out_proj,
        )

    def forward(self, x: Tensor, target_doy: Tensor) -> Tensor:
        """Modulate ``x`` ``(B, C, H, W)`` with per-sample ``target_doy`` ``(B,)``."""
        doy = target_doy.reshape(-1).to(device=x.device, dtype=torch.float32)
        freqs = self.freqs.to(device=x.device, dtype=torch.float32)
        angles = doy[:, None] * freqs[None, :]
        emb = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1).to(dtype=x.dtype)
        gamma, beta = self.mlp(emb).chunk(2, dim=-1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return x + self.norm(x) * gamma + beta


class ProgressiveUpsampleHead(nn.Module):
    """Upsample decoder features onto the target grid, then refine and classify them.

    ``forward_features`` bilinearly interpolates decoder features straight onto the target grid
    (optionally followed by zero-init ``sin/cos(target_doy)`` AdaLN/FiLM conditioning when
    ``use_target_doy_film=True``). ``classify`` applies the ``last_refine`` conv blocks (3×3 conv
    + optional norm + ReLU) and the 3×3 classifier. Flow matching conditions on
    ``forward_features``, and evaluates ``classify`` only during joint training
    (``JointLiteTraining``). With ``share_last_refine``, ``forward_features`` also applies
    ``last_refine``, so the flow conditions on its output and ``classify`` is the classifier alone.

    Args:
        feature_dim: Decoder channels.
        num_classes: Classifier output channels.
        last_refine_hidden_dim: One width per target-grid conv before the classifier; may be
            empty.
        norm: Refinement normalization, or None to omit it.
        share_last_refine: Move the ``last_refine`` convs from ``classify`` into
            ``forward_features``.
        use_target_doy_film: Apply zero-init ``sin/cos(target_doy)`` AdaLN/FiLM after bilinear
            upsampling (shared by both the MOSS-Lite and MOSS-Flow heads).
        doy_film_harmonics: Number of annual Fourier harmonics for ``target_doy`` encoding.
        doy_film_hidden_dim: Hidden width of the ``target_doy`` FiLM MLP.
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        *,
        last_refine_hidden_dim: list[int],
        norm: Literal["group", "batch", "instance"] | None = "batch",
        share_last_refine: bool = False,
        use_target_doy_film: bool = False,
        doy_film_harmonics: int = 2,
        doy_film_hidden_dim: int = 64,
        feature_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        refined_channels = (last_refine_hidden_dim or [feature_dim])[-1]
        self.share_last_refine = share_last_refine
        self.use_target_doy_film = use_target_doy_film
        self.feature_out_channels = refined_channels if share_last_refine else feature_dim
        self.norm = norm
        self.doy_film: TargetDoyFiLM | None = (
            TargetDoyFiLM(
                feature_dim,
                hidden_dim=doy_film_hidden_dim,
                num_harmonics=doy_film_harmonics,
            )
            if use_target_doy_film
            else None
        )
        self.feature_drop: nn.Module = (
            nn.Dropout2d(p=feature_dropout) if feature_dropout > 0.0 else nn.Identity()
        )
        self.last_refine = self._conv_stack(feature_dim, last_refine_hidden_dim)
        self.classifier = nn.Conv2d(
            refined_channels,
            num_classes,
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
        )

    def _conv_stack(self, in_channels: int, widths: list[int]) -> nn.Sequential:
        """Build a refinement chain through the requested widths."""
        layers: list[nn.Module] = []
        for width in widths:
            layers.append(
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1, padding_mode="reflect")
            )
            norm = build_norm_layer(self.norm, width)
            if norm is not None:
                layers.append(norm)
            layers.append(nn.ReLU())
            in_channels = width
        return nn.Sequential(*layers)

    def forward_features(
        self,
        features: Tensor,
        target_size: tuple[int, int],
        target_doy: Tensor | None = None,
    ) -> Tensor:
        """Bilinearly interpolate decoder features onto the target grid and optionally apply DOY FiLM."""
        x = F.interpolate(features, size=target_size, mode="bilinear")
        if self.doy_film is not None and target_doy is not None:
            x = self.doy_film(x, target_doy)
        x = self.feature_drop(x)
        return self.last_refine(x) if self.share_last_refine else x

    def classify(self, features: Tensor) -> Tensor:
        """Apply the 3×3 classifier, after ``last_refine`` unless it is shared."""
        return self.classifier(features if self.share_last_refine else self.last_refine(features))

    def forward(
        self,
        features: Tensor,
        target_size: tuple[int, int],
        target_doy: Tensor | None = None,
    ) -> Tensor:
        return self.classify(self.forward_features(features, target_size, target_doy=target_doy))
