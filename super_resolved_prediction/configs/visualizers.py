"""Composed post-test visualisation strategies."""

from hydra_zen import builds

from super_resolved_prediction.utils.logged_viz.predict_viz import (
    FlowTestVisualizer,
    SegmentationTestVisualizer,
)

SegmentationTestVisualizerConfig = builds(
    SegmentationTestVisualizer,
    num_samples=5,
    populate_full_signature=True,
)
FlowTestVisualizerConfig = builds(
    FlowTestVisualizer,
    num_samples=5,
    populate_full_signature=True,
)
