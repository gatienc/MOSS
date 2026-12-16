"""Loss configuration definitions."""

from hydra_zen import builds, make_config
from torch import nn

from super_resolved_prediction.models.moss.components.losses import (
    BinaryCrossEntropyLoss,
    SegmentationKLLoss,
)

## Loss Configs

# Each loss config provides a ``criterion`` field that the segmentation model
# receives as its loss function. The ``ignore_index`` is resolved from the
# dataset-specific model config (``${model.ignore_index}``), matching the
# value used for metrics in the LightningModule.

CrossEntropyLossConfig = make_config(
    criterion=builds(
        nn.CrossEntropyLoss,
        ignore_index="${model.ignore_index}",
    ),
)

SegmentationKLLossConfig = make_config(
    criterion=builds(
        SegmentationKLLoss,
        ignore_index="${model.ignore_index}",
    ),
)

BinaryCrossEntropyLossConfig = make_config(
    criterion=builds(
        BinaryCrossEntropyLoss,
        ignore_index="${model.ignore_index}",
    ),
)
