"""Shared flow-matching model configuration definitions."""

from hydra_zen import builds

from super_resolved_prediction.models.flow_matching.components.flow_heads import (
    BinarySegmentationFlowHead,
    SegmentationFlowHead,
)
from super_resolved_prediction.models.flow_matching.components.flow_unet import FlowUNet

FlowUNetConfig = builds(
    FlowUNet,
    channels="${model.flow_head.channels}",
    base=16,
    num_blocks=4,
    layers_per_block=1,
    max_channels=None,
    populate_full_signature=True,
)


def segmentation_flow_head(
    num_classes: int,
    ignore_index: int,
    *,
    binary: bool = False,
) -> object:
    """Build a categorical or one-channel binary flow endpoint head."""
    if binary:
        return builds(
            BinarySegmentationFlowHead,
            ignore_index=ignore_index,
            zen_meta={"channels": 1},
            populate_full_signature=True,
        )
    return builds(
        SegmentationFlowHead,
        num_classes=num_classes,
        ignore_index=ignore_index,
        zen_meta={"channels": num_classes},
        populate_full_signature=True,
    )
