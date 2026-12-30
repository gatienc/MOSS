"""Pretrained backbone and head weight transfer across MOSS tasks and checkpoints.

Supports loading encoder (and optionally upsampling-head) weights from checkpoints produced by
other MOSS modules or sibling branches (for example, Open-Canopy ``MOSSFlowRegressionLitModule``
checkpoints whose pickled ``hyper_parameters`` reference task-specific classes absent here).
"""

from __future__ import annotations

import logging
import pickle
import types
from pathlib import Path
from typing import Any, Literal

import torch
from lightning import LightningModule
from torch import Tensor, nn

log = logging.getLogger(__name__)

PretrainedScope = Literal["encoder", "encoder_and_refine", "encoder_and_head"]


class _SafeFallbackUnpickler(pickle.Unpickler):
    """Unpickler that substitutes harmless placeholders for missing non-tensor metadata classes."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError):

            class _MissingCheckpointClass:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def __setstate__(self, state: Any) -> None:
                    pass

            return _MissingCheckpointClass


def _safe_pickle_module() -> types.SimpleNamespace:
    namespace = {name: getattr(pickle, name) for name in dir(pickle)}
    namespace["Unpickler"] = _SafeFallbackUnpickler
    return types.SimpleNamespace(**namespace)


def _strip_compile_prefix(key: str) -> str:
    return key.replace("._orig_mod.", ".")


def load_checkpoint_state_dict(ckpt_path: str | Path) -> dict[str, Tensor]:
    """Load and normalize the ``state_dict`` from a Lightning or raw PyTorch checkpoint."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")
    raw = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
        pickle_module=_safe_pickle_module(),
    )
    state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint {path} does not contain a valid state_dict")
    return {_strip_compile_prefix(k): v for k, v in state_dict.items() if isinstance(v, Tensor)}


def _detect_prefix(keys: set[str], candidates: tuple[str, ...]) -> str | None:
    for prefix in candidates:
        if any(k.startswith(prefix) for k in keys):
            return prefix
    return None


def load_pretrained_weights(
    model: LightningModule,
    ckpt_path: str | Path,
    *,
    scope: PretrainedScope = "encoder_and_refine",
) -> dict[str, int]:
    """Transfer compatible MOSS encoder (and optionally head) weights into ``model``.

    Args:
        model: Target ``MOSSLiteLitModule`` or ``MOSSFlowLitModule``.
        ckpt_path: Source Lightning checkpoint (e.g. Open-Canopy or Stage-1 MOSS-Lite).
        scope:
            - ``"encoder"``: transfer ``encoder.*`` weights only.
            - ``"encoder_and_refine"``: transfer ``encoder.*`` and head ``last_refine.*`` weights,
              leaving ``classifier.*`` freshly initialized for the new task.
            - ``"encoder_and_head"``: transfer ``encoder.*`` and all head weights including
              ``classifier.*`` (e.g. Stage-1 MOSS-Lite -> Stage-2 MOSS-Joint).

    Returns:
        Counts dictionary ``{"encoder": ..., "head": ..., "total": ...}``.
    """
    if scope not in ("encoder", "encoder_and_refine", "encoder_and_head"):
        raise ValueError(f"Unsupported pretrained_scope: {scope!r}")

    src_sd = load_checkpoint_state_dict(ckpt_path)
    dst_sd = model.state_dict()
    src_keys = set(src_sd)
    dst_keys = set(dst_sd)

    src_enc = _detect_prefix(src_keys, ("utae.encoder.", "model.encoder.", "encoder."))
    dst_enc = _detect_prefix(dst_keys, ("utae.encoder.", "model.encoder.", "encoder."))
    if src_enc is None or dst_enc is None:
        raise ValueError(
            f"Could not align encoder prefixes between checkpoint ({src_enc}) and model ({dst_enc})"
        )

    src_head = _detect_prefix(src_keys, ("feature_head.", "model.seg_head.", "seg_head."))
    dst_head = _detect_prefix(dst_keys, ("feature_head.", "model.seg_head.", "seg_head."))

    to_load: dict[str, Tensor] = {}
    enc_count = 0
    head_count = 0

    for src_key, tensor in src_sd.items():
        if src_key.startswith(src_enc):
            dst_key = dst_enc + src_key.removeprefix(src_enc)
            if dst_key in dst_sd:
                if tuple(tensor.shape) != tuple(dst_sd[dst_key].shape):
                    raise ValueError(
                        f"Encoder shape mismatch for {dst_key}: "
                        f"checkpoint has {tuple(tensor.shape)}, model expects "
                        f"{tuple(dst_sd[dst_key].shape)}"
                    )
                to_load[dst_key] = tensor
                enc_count += 1
        elif scope != "encoder" and src_head is not None and dst_head is not None:
            if not src_key.startswith(src_head):
                continue
            suffix = src_key.removeprefix(src_head)
            if scope == "encoder_and_refine" and not suffix.startswith("last_refine."):
                continue
            dst_key = dst_head + suffix
            if dst_key in dst_sd:
                if tuple(tensor.shape) != tuple(dst_sd[dst_key].shape):
                    raise ValueError(
                        f"Head shape mismatch for {dst_key}: "
                        f"checkpoint has {tuple(tensor.shape)}, model expects "
                        f"{tuple(dst_sd[dst_key].shape)}"
                    )
                to_load[dst_key] = tensor
                head_count += 1

    if enc_count == 0:
        raise ValueError(f"Matched 0 encoder tensors from {ckpt_path}")

    # Use nn.Module.load_state_dict directly so intentional partial transfer does not trip
    # MOSSFlowLitModule.load_state_dict's full-checkpoint guard for resume/eval.
    nn.Module.load_state_dict(model, to_load, strict=False)
    log.info(
        "Loaded %d pretrained tensors from %s (scope=%s: encoder=%d, head=%d, fresh=%d)",
        len(to_load),
        ckpt_path,
        scope,
        enc_count,
        head_count,
        len(dst_sd) - len(to_load),
    )
    return {"encoder": enc_count, "head": head_count, "total": len(to_load)}
