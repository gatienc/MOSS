"""Checkpoint and test-metric helpers shared by MOSS-Lite and MOSS-Flow."""

from typing import Any, Literal

from lightning import LightningModule
from torch import Tensor
from torchmetrics import F1Score, Metric, Precision, Recall

from super_resolved_prediction.utils.metrics.chamfer_distance import ChamferDistance
from super_resolved_prediction.utils.metrics.segmentation_fid import (
    SegmentationFID,
    dataset_test_cmap,
)

_F1_SCORES = {"f1": F1Score, "precision": Precision, "recall": Recall}


def f1_score_metrics(
    num_classes: int, ignore_index: int, names: tuple[str, ...] = tuple(_F1_SCORES)
) -> dict[str, Metric]:
    """F1 with its precision/recall decomposition (GeoSR benchmarks), restricted to ``names``.

    Binary tasks score the positive class (e.g. buildings/roads), multiclass tasks the macro mean
    over all classes, so macro F1 is not the harmonic mean of the precision and recall.
    """
    task: Literal["binary", "multiclass"] = "binary" if num_classes == 2 else "multiclass"
    return {
        name: _F1_SCORES[name](
            task, num_classes=num_classes, average="macro", ignore_index=ignore_index
        )
        for name in names
    }


def clone_checkpoint_state_dict(checkpoint: dict[str, Any]) -> None:
    """Clone the state dict before saving (the modules' ``on_save_checkpoint``).

    Its tensors share storage with the init-arg modules saved in ``hyper_parameters``, and
    rebuilding (``load_from_checkpoint``) re-initialises weights in place — without the clone, the
    shared storage would be overwritten and the trained weights lost.
    """
    checkpoint["state_dict"] = {
        key: value.detach().clone() for key, value in checkpoint["state_dict"].items()
    }


def update_test_fid(
    fid: SegmentationFID | None,
    module: LightningModule,
    prediction: Tensor,
    target: Tensor,
    ignore_index: int,
) -> SegmentationFID:
    """Accumulate a test batch into the palette-rendered FID metric, built on first use."""
    if fid is None:
        fid = SegmentationFID(dataset_test_cmap(module), ignore_index).to(module.device)
    fid.update(prediction, target)
    return fid


def log_test_distances(
    module: LightningModule, fid: SegmentationFID | None, chamfer: ChamferDistance, prefix: str
) -> None:
    """Log ``{prefix}/fid``/``kid`` (when built) and the boundary Chamfer distances; reset Chamfer.

    The caller drops the FID afterwards: each test builds its own on first use. A FID kept
    across tests (eval ``samplings``) fails its next update on GPU, its Inception weights being
    inference tensors of the previous test.
    """
    if fid is not None:
        module.log_dict(
            {f"{prefix}/{name}": value for name, value in fid.compute().items()}, sync_dist=True
        )
    distances = chamfer.compute()
    for name in ("chamfer-L1", "chamfer-L1_pred_to_gt", "chamfer-L1_gt_to_pred"):
        module.log(f"{prefix}/{name}", distances[name], sync_dist=True)
    chamfer.reset()
