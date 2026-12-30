"""Optimizer and scheduler configuration definitions."""

from hydra_zen import builds
from timm.optim import Muon
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

## Optimizer & Scheduler

# Default optimizer. timm's Muon flattens convolution kernels and falls back to AdamW for biases
# and norms; its ``match_rms_adamw`` scaling lets both share an Adam-sized LR.
MuonOptimizerConfig = builds(
    Muon,
    lr=1e-3,
    zen_partial=True,
    populate_full_signature=True,
)

# The supervised plateau scheduler multiplies the LR by 0.2 after 5 epochs without an absolute
# improvement of 1e-4 in the monitored metric; flow recipes use ``flow_reduce_on_plateau``.
ReduceLROnPlateauSchedulerConfig = builds(
    ReduceLROnPlateau,
    mode="max",
    factor=0.2,
    patience=5,
    threshold=1e-4,
    threshold_mode="abs",
    zen_partial=True,
    populate_full_signature=True,
)

CosineAnnealingSchedulerConfig = builds(
    CosineAnnealingLR,
    T_max="${trainer.max_epochs}",
    eta_min=1e-5,
    zen_partial=True,
    populate_full_signature=True,
)
