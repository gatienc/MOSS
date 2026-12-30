"""Anywidget animated Sentinel-2 time-series + live prediction 4-panel viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anywidget
import traitlets

_DIR = Path(__file__).resolve().parent


class S2LiveViewerWidget(anywidget.AnyWidget):
    """Zero-lag client-side animated S2 viewer alongside GT, Live Prediction, and Error map."""

    _esm = _DIR / "s2_live_viewer_widget.js"
    _css = _DIR / "s2_live_viewer_widget.css"

    n_frames = traitlets.Int(0).tag(sync=True)
    s2_h = traitlets.Int(0).tag(sync=True)
    s2_w = traitlets.Int(0).tag(sync=True)
    hr_h = traitlets.Int(0).tag(sync=True)
    hr_w = traitlets.Int(0).tag(sync=True)
    dates = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)
    cloudy_flags = traitlets.List(traitlets.Bool(), default_value=[]).tag(sync=True)

    s2_rgb_frames = traitlets.Bytes(b"").tag(sync=True)
    s2_rgb_median = traitlets.Bytes(b"").tag(sync=True)
    s2_fc_frames = traitlets.Bytes(b"").tag(sync=True)
    s2_fc_median = traitlets.Bytes(b"").tag(sync=True)
    gt_rgb = traitlets.Bytes(b"").tag(sync=True)
    pred_rgb = traitlets.Bytes(b"").tag(sync=True)
    err_rgb = traitlets.Bytes(b"").tag(sync=True)
    meta = traitlets.Dict(default_value={}).tag(sync=True)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> S2LiveViewerWidget:
        """Construct a widget instance directly from ``build_live_viewer_payload`` output."""
        return cls(**payload)
