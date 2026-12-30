"""MOSS-Lite: the supervised segmentation LightningModule.

It holds a ``UTAEModel`` (``MOSS`` encoder + upsampling head).
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics import MaxMetric, MeanMetric, MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassJaccardIndex,
)

from super_resolved_prediction.models.moss.components.grid import target_grid
from super_resolved_prediction.models.moss.components.losses import SegmentationKLLoss
from super_resolved_prediction.models.moss.components.lr_schedulers import LinearWarmup
from super_resolved_prediction.models.moss.components.segmentation_lifecycle import (
    clone_checkpoint_state_dict,
    f1_score_metrics,
    log_test_distances,
    update_test_fid,
)
from super_resolved_prediction.models.moss.components.utae import UTAE
from super_resolved_prediction.models.moss.components.utae_model import UTAEModel
from super_resolved_prediction.utils.metrics.chamfer_distance import ChamferDistance
from super_resolved_prediction.utils.metrics.segmentation_fid import SegmentationFID


def weight_init(module: nn.Module) -> None:
    """Kaiming uniform initialization for Conv2d, ConvTranspose2d, and Linear.

    Leaves normalization layers (BatchNorm, GroupNorm, InstanceNorm, LayerNorm) and other module
    types unchanged.
    """
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


def supervised_segmentation_step(
    logits: Tensor, target: Tensor, criterion: nn.Module, ignore_index: int
) -> tuple[Tensor, Tensor]:
    """Loss and label-grid predictions of upsampling-head logits (MOSS-Lite).

    One logit channel is a binary task (foreground logit, threshold 0). On the label grid, the
    criterion compares the labels. On a coarser grid, every output cell receives the class
    distribution of the labels it covers (the ``segmentation_kl`` criterion; a binary cell its
    foreground fraction), and the predictions are upsampled to the labels (nearest).

    Args:
        logits: (B, C, h, w) logits on the prediction grid.
        target: (B, H, W) integer labels.
        criterion: Supervised loss of the label grid, or ``SegmentationKLLoss`` off it.
        ignore_index: Label value excluded from the loss and from the predicted classes.
    """
    native = logits.shape[-2:] == target.shape[-2:]
    binary = logits.shape[1] == 1
    # Off the label grid, labels are compared as cell histograms (KL); on it, the KL equals the
    # cleaner cross-entropy.
    native_loss = "binary_cross_entropy" if binary else "cross_entropy"
    assert isinstance(criterion, SegmentationKLLoss) != native, (
        f"Prediction grid {tuple(logits.shape[-2:])} against labels "
        f"{tuple(target.shape[-2:])}: select "
        f"loss={native_loss if native else 'segmentation_kl'}."
    )
    loss = criterion(logits[:, 0] if binary and native else logits, target)
    if not native:
        if not binary and 0 <= ignore_index < logits.shape[1]:
            logits = logits.clone()
            logits[:, ignore_index] = float("-inf")
        # Class logits are propagated as labels, never interpolated as continuous values.
        logits = F.interpolate(logits, size=target.shape[-2:], mode="nearest-exact")
    return loss, (logits[:, 0] >= 0).long() if binary else torch.argmax(logits, dim=1)


class MOSSLiteLitModule(LightningModule):
    """Supervised semantic segmentation of a ``UTAEModel``.

    Binary tasks (``num_classes == 2``) use one foreground logit and a 0.5 probability
    threshold. Multi-class tasks use one logit per class and categorical decoding. The module
    supports configurable losses, accuracy, and mIoU. With ``f1_metric=True`` it additionally logs
    F1 and its precision / recall decomposition: positive-class scores for binary tasks, otherwise
    macro means over all classes.

    Args:
        encoder: UTAE/MOSS encoder.
        seg_head: Upsampling head module (features -> logits).
        criterion: Loss module (logits, targets -> scalar loss).
        optimizer: Partially-initialized optimizer class.
        scheduler: Optional LR scheduler.
        compile: Whether to compile the model with ``torch.compile``.
        warmup: Optional linear LR warmup, applied per optimizer step in ``optimizer_step``;
            the scheduler then governs as usual (it also steps during warmup).
        scheduler_monitor: Metric monitored by a ``ReduceLROnPlateau`` scheduler.
        num_classes: Number of output classes.
        ignore_index: Label index to ignore in metrics (the loss uses its own
            ``ignore_index`` from the ``criterion``).
        input_gsd: Exact ground sampling distance of the input S2 pixels, in metres.
        target_gsd: Ground sampling distance of the prediction grid (``target_grid`` of the
            input grid). When this grid is not the label grid, the loss compares cell class
            histograms (``segmentation_kl``) and metrics use the predictions upsampled to the
            labels.
        f1_metric: When ``True``, log ``{stage}/f1``, ``{stage}/precision`` and
            ``{stage}/recall`` on val and test: positive-class scores for binary
            tasks, macro means over all classes for multiclass tasks.
        fid_metric: When ``True`` (default), log ``test/fid`` and ``test/kid`` on test
            only: the Fréchet and kernel Inception distances between RGB palette renders
            of the predictions and of the ground-truth labels (classic pytorch-fid
            Inception weights). Requires the test dataset to define a ``cmap``;
            debug runs disable it automatically to skip the weight download.
    """

    def __init__(
        self,
        encoder: UTAE,
        seg_head: nn.Module,
        criterion: nn.Module | None,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        compile: bool = True,
        # segmentation-specific
        num_classes: int = 19,
        ignore_index: int = -100,
        input_gsd: float = 10.0,
        target_gsd: float | None = None,
        warmup: LinearWarmup | None = None,
        scheduler_monitor: str = "val/loss",
        f1_metric: bool = False,
        fid_metric: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.model: UTAEModel = UTAEModel(encoder=encoder, seg_head=seg_head)
        self.model.apply(weight_init)
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.scheduler_monitor = scheduler_monitor

        ## Input validation
        assert target_gsd is not None, "MOSSLiteLitModule requires model.target_gsd."
        if criterion is None:
            raise TypeError("criterion must be provided. Got criterion=None.")

        self.criterion = criterion
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.input_gsd = input_gsd
        self.target_gsd = target_gsd

        ## Metrics
        metric_kwargs: dict[str, Any] = {
            "num_classes": num_classes,
            "ignore_index": ignore_index,
        }
        # Accuracy uses micro averaging -> overall pixel accuracy (matches the
        # UTAE paper's reported "Accuracy"), not macro per-class recall.
        self.train_acc = MulticlassAccuracy(average="micro", **metric_kwargs)
        self.val_acc = MulticlassAccuracy(average="micro", **metric_kwargs)
        self.test_acc = MulticlassAccuracy(average="micro", **metric_kwargs)
        self.train_iou = MulticlassJaccardIndex(**metric_kwargs)
        self.val_iou = MulticlassJaccardIndex(**metric_kwargs)
        self.test_iou = MulticlassJaccardIndex(**metric_kwargs)

        self.val_f1_scores: MetricCollection | None = None
        self.test_f1_scores: MetricCollection | None = None
        if f1_metric:
            f1_scores = MetricCollection({**f1_score_metrics(num_classes, ignore_index)})
            self.val_f1_scores = f1_scores.clone(prefix="val/")
            self.test_f1_scores = f1_scores.clone(prefix="test/")

        self.val_iou_best = MaxMetric()

        # Boundary Chamfer distance — computed during test only, in meters (the
        # label grid's GSD is derived per batch from the input GSD and the input/label ratio).
        # Void pixels are dilated by 2 px so boundaries hugging void regions
        # (patch borders, void polygon outlines) don't count as class edges.
        self.test_chamfer = ChamferDistance(
            ignore_index=ignore_index,
            void_dilation=2,
        )
        self.fid_metric = fid_metric
        self.test_fid: SegmentationFID | None = None

    def forward(
        self,
        s2: Tensor,
        target_size: tuple[int, int],
        temporal_embedding: Tensor,
        target_doy: Tensor | None = None,
    ) -> Tensor:
        """Forward pass.

        Args:
            s2: (B, T, C, H, W) time series.
            target_size: (H_target, W_target) spatial output size.
            temporal_embedding: (B, T) day-of-year temporal embedding relative to
                reference date.
            target_doy: Optional (B,) target acquisition day-of-year.

        Returns:
            Logits of shape ``(B, C_out, H_target, W_target)``.
        """
        return self.model(
            s2, target_size, temporal_embedding=temporal_embedding, target_doy=target_doy
        )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        clone_checkpoint_state_dict(checkpoint)

    def configure_optimizers(self) -> Any:
        hparams: Any = self.hparams
        model = self.trainer.model
        assert model is not None
        optimizer = hparams.optimizer(params=model.parameters())
        if hparams.warmup is not None:
            hparams.warmup.initialize(optimizer)
        if hparams.scheduler is None:
            return {"optimizer": optimizer}

        scheduler = hparams.scheduler(optimizer=optimizer)
        lr_scheduler_config: dict[str, Any] = {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
        }
        # ``monitor`` is only meaningful for ReduceLROnPlateau; Lightning warns if set otherwise.
        if isinstance(scheduler, ReduceLROnPlateau):
            lr_scheduler_config["monitor"] = self.scheduler_monitor
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: Any,
        optimizer_closure: Any = None,
    ) -> None:
        """Apply the linear LR warmup on top of the scheduler."""
        hparams: Any = self.hparams
        if hparams.warmup is not None:
            hparams.warmup.apply(
                optimizer,
                epoch=epoch,
                batch_idx=batch_idx,
                steps_per_epoch=max(int(self.trainer.num_training_batches), 1),
            )
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    def setup(self, stage: str) -> None:
        hparams: Any = self.hparams
        if hparams.compile and stage in ("fit", "test") and self.model._compiled_call_impl is None:
            # In place: parameter names stay unchanged, so the post-fit test can load the best
            # checkpoint into this module. The test keeps every date, so its batch length
            # varies: dynamo makes that dimension dynamic at the second shape, so the test
            # compiles a few times at its start and not for each batch.
            self.model.compile()

    def on_train_epoch_end(self) -> None:
        """Log the global weight L2 norm every training epoch."""
        total_sq = sum(param.norm(2).item() ** 2 for param in self.model.parameters())
        self.log("train/weight_norm", total_sq**0.5, on_step=False, on_epoch=True)

    ## Model step

    def model_step(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Shared forward + loss computation for segmentation."""
        s2 = batch["s2"]
        target = batch["target"].long()
        output_size = target_grid(s2.shape, self.input_gsd, self.target_gsd)
        logits = self(
            s2, output_size, batch["temporal_enc_s2"], target_doy=batch.get("target_doy")
        )
        loss, preds = supervised_segmentation_step(
            logits, target, self.criterion, self.ignore_index
        )
        return loss, preds, target

    ## Training

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        loss, preds, target = self.model_step(batch)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.train_acc(preds, target)
        self.train_iou(preds, target)
        self.log("train/acc", self.train_acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/miou", self.train_iou, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch: dict[str, Tensor], batch_idx: int) -> None:
        loss, preds, target = self.model_step(batch)
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.val_acc(preds, target)
        self.val_iou(preds, target)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/miou", self.val_iou, on_step=False, on_epoch=True)
        if self.val_f1_scores is not None:
            self.val_f1_scores(preds, target)
            self.log_dict(self.val_f1_scores, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch: dict[str, Tensor], batch_idx: int) -> dict[str, Tensor]:
        loss, preds, target = self.model_step(batch)
        self.test_loss(loss)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.test_acc(preds, target)
        self.test_iou(preds, target)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/miou", self.test_iou, on_step=False, on_epoch=True)
        if self.test_f1_scores is not None:
            self.test_f1_scores(preds, target)
            self.log_dict(self.test_f1_scores, on_step=False, on_epoch=True, prog_bar=True)
        # ── Chamfer distance on the native label grid ────────────────────────
        # Input and labels cover the same footprint: the label GSD follows from the input GSD.
        self.test_chamfer.update(
            preds, target, gsd=self.input_gsd * batch["s2"].shape[-1] / preds.shape[-1]
        )

        if self.fid_metric:
            self.test_fid = update_test_fid(self.test_fid, self, preds, target, self.ignore_index)
        return {"preds": preds}

    def on_test_epoch_end(self) -> None:
        log_test_distances(self, self.test_fid, self.test_chamfer, "test")
        self.test_fid = None

    ## Epoch-level hooks

    def on_validation_epoch_end(self) -> None:
        # torchmetrics' generic Metric stub incorrectly treats compute as unbound here.
        iou = cast(Tensor, self.val_iou.compute())  # ty: ignore[missing-argument]
        self.val_iou_best(iou)
        self.log(
            "val/miou_best",
            cast(Tensor, self.val_iou_best.compute()),  # ty: ignore[missing-argument]
            sync_dist=True,
            prog_bar=True,
        )

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_iou.reset()
        if self.val_f1_scores is not None:
            self.val_f1_scores.reset()
        self.val_iou_best.reset()
