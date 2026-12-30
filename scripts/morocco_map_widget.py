"""Interactive Leaflet AnyWidget for clicking Morocco blocks directly in marimo."""

from __future__ import annotations

from pathlib import Path

import anywidget
import traitlets

_DIR = Path(__file__).resolve().parent


class MoroccoMapWidget(anywidget.AnyWidget):
    """Bidirectional Leaflet satellite map that syncs clicked `selected_bound_id` to Python."""

    _esm = _DIR / "morocco_map_widget.js"
    _css = _DIR / "morocco_map_widget.css"

    bounds_geojson = traitlets.Unicode('{"type":"FeatureCollection","features":[]}').tag(sync=True)
    centroids_geojson = traitlets.Unicode('{"type":"FeatureCollection","features":[]}').tag(
        sync=True
    )
    selected_bound_id = traitlets.Unicode("b0000").tag(sync=True)
    height_px = traitlets.Int(520).tag(sync=True)
