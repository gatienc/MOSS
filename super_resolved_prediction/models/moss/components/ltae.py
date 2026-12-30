"""Lightweight Temporal Attention Encoder (LTAE) for image time series.

Ported from https://github.com/VSainteuf/utae-paps (MIT License).
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn

from super_resolved_prediction.models.moss.components.temporal_embedding import (
    TemporalEmbedding,
)


def masked_group_norm(x: torch.Tensor, valid: torch.Tensor, norm: nn.GroupNorm) -> torch.Tensor:
    """Apply ``norm`` to (N, C, T) sequences with statistics taken over valid dates only.

    Equals ``norm(x)`` when every date is valid. Padded dates are still normalized, with the
    valid dates' statistics, and attention masks them out downstream. Computed in float32 like
    autocast's ``group_norm``.

    Args:
        x: (N, C, T) sequences.
        valid: (N, T) mask, ``True`` for real dates; every sequence has at least one.
        norm: Affine GroupNorm providing the groups, ``eps``, and parameters.
    """
    n, c, t = x.shape
    groups = x.float().view(n, norm.num_groups, c // norm.num_groups, t)
    weight = valid[:, None, None, :].to(groups.dtype)
    count = weight.sum(dim=-1, keepdim=True) * groups.shape[2]
    mean = (groups * weight).sum(dim=(-2, -1), keepdim=True) / count
    var = ((groups - mean).square() * weight).sum(dim=(-2, -1), keepdim=True) / count
    out = ((groups - mean) * torch.rsqrt(var + norm.eps)).view(n, c, t)
    return out * norm.weight[:, None] + norm.bias[:, None]


class LTAE2d(nn.Module):
    """Lightweight Temporal Attention Encoder for image time series.

    Attention-based sequence encoder that maps a sequence of images to a single feature map.
    A shared LTAE is applied independently to all pixel positions of the image sequence.
    Uses multi-head attention with a learned query vector shared across positions.

    Unlike utae-paps, whose input GroupNorm pools statistics over every date including the
    zero-valued padding, the input normalization skips padded dates, so a sample's output does
    not depend on how much padding its batch adds.

    Args:
        in_channels: Number of channels of the input embeddings.
        n_head: Number of attention heads.
        d_k: Dimension of the key and query vectors.
        mlp: Widths of the MLP layers after attention head concatenation.
        dropout: Dropout rate.
        d_model: If provided, input is projected to this dimension first.
        T: Period for positional encoding.
        return_att: If True, return attention masks alongside embeddings.
    """

    def __init__(
        self,
        in_channels: int = 128,
        n_head: int = 16,
        d_k: int = 4,
        mlp: list[int] | None = None,
        dropout: float = 0.2,
        d_model: int = 256,
        T: int = 1000,
        return_att: bool = False,
        target_doy_query: bool = False,
        target_doy_rel_bias: bool = False,
    ) -> None:
        super().__init__()
        if mlp is None:
            mlp = [256, 128]
        self.in_channels = in_channels
        self.mlp_config = copy.deepcopy(mlp)
        self.return_att = return_att
        self.n_head = n_head
        self.d_k = d_k
        self.target_doy_query = target_doy_query
        self.target_doy_rel_bias = target_doy_rel_bias

        if d_model is not None:
            self.d_model = d_model
            self.inconv = nn.Conv1d(in_channels, d_model, 1)
        else:
            self.d_model = in_channels
            self.inconv = None
        assert self.mlp_config[0] == self.d_model

        self.temporal_embedding = TemporalEmbedding(self.d_model // n_head, T=T, repeat=n_head)

        self.attention_heads = MultiHeadAttention(n_head=n_head, d_k=d_k, d_in=self.d_model)
        self.doy_freqs: torch.Tensor
        self.register_buffer(
            "doy_freqs",
            torch.tensor([1.0, 2.0], dtype=torch.float32) * (2.0 * math.pi / 365.25),
            persistent=False,
        )
        self.target_query_mlp: nn.Sequential | None = None
        if target_doy_query:
            q_out = nn.Linear(32, n_head * d_k)
            nn.init.zeros_(q_out.weight)
            nn.init.zeros_(q_out.bias)
            self.target_query_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), q_out)

        self.rel_bias_mlp: nn.Sequential | None = None
        if target_doy_rel_bias:
            b_out = nn.Linear(32, n_head)
            nn.init.zeros_(b_out.weight)
            nn.init.zeros_(b_out.bias)
            self.rel_bias_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), b_out)
        self.in_norm = nn.GroupNorm(num_groups=n_head, num_channels=self.in_channels)
        self.out_norm = nn.GroupNorm(num_groups=n_head, num_channels=mlp[-1])

        layers: list[nn.Module] = []
        for i in range(len(self.mlp_config) - 1):
            layers.extend(
                [
                    nn.Linear(self.mlp_config[i], self.mlp_config[i + 1]),
                    nn.BatchNorm1d(self.mlp_config[i + 1]),
                    nn.ReLU(),
                ]
            )
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        temporal_embedding: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
        target_doy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Forward pass of the LTAE.

        Args:
            x: Input tensor of shape (B, T, C, H, W).
            temporal_embedding: Day-of-year positions of shape (B, T).
            pad_mask: Boolean mask of shape (B, T), True for padded positions.
            target_doy: Optional target acquisition day-of-year of shape (B,).

        Returns:
            If return_att is True: (output of shape (B, C_out, H, W), attention masks).
            Otherwise: output tensor only.
        """
        sz_b, seq_len, d, h, w = x.shape
        if pad_mask is not None:
            pad_mask_expanded = (
                pad_mask.unsqueeze(-1).repeat(1, 1, h).unsqueeze(-1).repeat(1, 1, 1, w)
            )  # BxTxHxW
            pad_mask_expanded = (
                pad_mask_expanded.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            )
        else:
            pad_mask_expanded = None

        out = x.permute(0, 3, 4, 1, 2).contiguous().view(sz_b * h * w, seq_len, d)
        out = out.permute(0, 2, 1)
        if pad_mask_expanded is None:
            out = self.in_norm(out)
        else:
            out = masked_group_norm(out, ~pad_mask_expanded, self.in_norm)
        out = out.permute(0, 2, 1)

        if self.inconv is not None:
            out = self.inconv(out.permute(0, 2, 1)).permute(0, 2, 1)

        if temporal_embedding is not None:
            te = (
                temporal_embedding.unsqueeze(-1).repeat(1, 1, h).unsqueeze(-1).repeat(1, 1, 1, w)
            )  # BxTxHxW
            te = te.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            out = out + self.temporal_embedding(te)

        query_offset: torch.Tensor | None = None
        if self.target_query_mlp is not None and target_doy is not None:
            td = target_doy.reshape(sz_b).to(device=out.device, dtype=torch.float32)
            freqs = self.doy_freqs.to(device=out.device, dtype=torch.float32)
            ang = td[:, None] * freqs[None, :]  # (B, 2)
            emb = torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1).to(dtype=out.dtype)
            dq = self.target_query_mlp(emb).view(sz_b, self.n_head, self.d_k)  # (B, H, d_k)
            query_offset = (
                dq.permute(1, 0, 2)
                .unsqueeze(2)
                .expand(self.n_head, sz_b, h * w, self.d_k)
                .reshape(self.n_head, sz_b * h * w, self.d_k)
            )

        attn_bias: torch.Tensor | None = None
        if (
            self.rel_bias_mlp is not None
            and target_doy is not None
            and temporal_embedding is not None
        ):
            td = target_doy.reshape(sz_b, 1).to(device=out.device, dtype=torch.float32)
            te_f = temporal_embedding.to(device=out.device, dtype=torch.float32)  # (B, T)
            freqs = self.doy_freqs.to(device=out.device, dtype=torch.float32)
            ang = (te_f - td)[:, :, None] * freqs[None, None, :]  # (B, T, 2)
            emb = torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1).to(dtype=out.dtype)
            bias = self.rel_bias_mlp(emb)  # (B, T, n_head)
            attn_bias = (
                bias.permute(2, 0, 1)
                .unsqueeze(2)
                .expand(self.n_head, sz_b, h * w, seq_len)
                .reshape(self.n_head * sz_b * h * w, seq_len)
            )

        out, attn = self.attention_heads(
            out, pad_mask=pad_mask_expanded, query_offset=query_offset, attn_bias=attn_bias
        )

        out = out.permute(1, 0, 2).contiguous().view(sz_b * h * w, -1)  # concat heads
        out = self.dropout(self.mlp(out))
        out = self.out_norm(out) if self.out_norm is not None else out
        out = out.view(sz_b, h, w, -1).permute(0, 3, 1, 2)

        attn = attn.view(self.n_head, sz_b, h, w, seq_len).permute(0, 1, 4, 2, 3)

        if self.return_att:
            return out, attn
        return out


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention with a learned query vector shared across positions.

    Modified from https://github.com/jadore801120/attention-is-all-you-need-pytorch.

    Args:
        n_head: Number of attention heads.
        d_k: Dimension of query/key vectors.
        d_in: Input feature dimension.
    """

    def __init__(self, n_head: int, d_k: int, d_in: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_in = d_in

        self.Q = nn.Parameter(torch.zeros((n_head, d_k)))
        nn.init.normal_(self.Q, mean=0, std=np.sqrt(2.0 / d_k))

        self.fc1_k = nn.Linear(d_in, n_head * d_k)
        nn.init.normal_(self.fc1_k.weight, mean=0, std=np.sqrt(2.0 / d_k))

        # float(): a numpy scalar here gets wrapped as a CPU tensor under torch.compile,
        # whose dispatch-key set differs between grad/no_grad and breaks a dynamo guard.
        self.attention = ScaledDotProductAttention(temperature=float(np.sqrt(d_k)))

    def forward(
        self,
        v: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        query_offset: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head attention.

        Args:
            v: Value tensor of shape (N, seq_len, d_in).
            pad_mask: Boolean mask of shape (N, seq_len), True for padded positions.
            query_offset: Optional per-position query offset of shape (n_head, N, d_k).
            attn_bias: Optional pre-softmax attention logit bias of shape (n_head * N, seq_len).

        Returns:
            Tuple of (output tensor of shape (n_head, N, d_in//n_head),
                     attention weights of shape (n_head, N, seq_len)).
        """
        n_head, d_k, d_in = self.n_head, self.d_k, self.d_in
        sz_b, seq_len, _ = v.size()

        # expand, not a stack of sz_b copies: a Python loop over the pixels fixes the batch size
        # in a compiled graph and makes the graph grow with it.
        q_base = self.Q.unsqueeze(1).expand(n_head, sz_b, d_k)
        if query_offset is not None:
            q_base = q_base + query_offset
        q = q_base.reshape(-1, d_k)  # (n*b) x d_k
        k = self.fc1_k(v).view(sz_b, seq_len, n_head, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)  # (n*b) x seq x d_k

        if pad_mask is not None:
            pad_mask = pad_mask.repeat((n_head, 1))

        v = torch.stack(v.split(v.shape[-1] // n_head, dim=-1)).view(n_head * sz_b, seq_len, -1)
        output, attn = self.attention(q, k, v, pad_mask=pad_mask, attn_bias=attn_bias)

        attn = attn.view(n_head, sz_b, 1, seq_len)
        attn = attn.squeeze(dim=2)
        output = output.view(n_head, sz_b, 1, d_in // n_head)
        output = output.squeeze(dim=2)

        return output, attn


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention.

    Modified from https://github.com/jadore801120/attention-is-all-you-need-pytorch.

    Args:
        temperature: Scaling factor for dot products.
        attn_dropout: Dropout rate on attention weights.
    """

    def __init__(self, temperature: float, attn_dropout: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute scaled dot-product attention.

        Args:
            q: Query tensor of shape (N, d_k).
            k: Key tensor of shape (N, seq_len, d_k).
            v: Value tensor of shape (N, seq_len, d_v).
            pad_mask: Boolean mask of shape (N, seq_len).
            attn_bias: Optional pre-softmax logit bias of shape (N, seq_len).

        Returns:
            Tuple of (output, attention weights).
        """
        attn = torch.matmul(q.unsqueeze(1), k.transpose(1, 2))
        attn = attn / self.temperature
        if attn_bias is not None:
            attn = attn + attn_bias.unsqueeze(1)
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(1), -1e3)
        attn = self.softmax(attn)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn
