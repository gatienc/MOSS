"""MOSS-Flow: discrete segmentation flow matching LightningModule."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
from itertools import chain
from typing import Any, Literal, cast

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules.module import _IncompatibleKeys
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassJaccardIndex

from super_resolved_prediction.models.flow_matching.components.discrete_flow import (
    discrete_corrector_sample,
    discrete_euler_sample,
    discrete_flow_loss,
    sample_target_classes,
    sample_uniform_state,
)
from super_resolved_prediction.models.flow_matching.components.flow_heads import (
    BinarySegmentationFlowHead,
    SegmentationFlowHead,
)
from super_resolved_prediction.models.flow_matching.components.flow_unet import FlowUNet
from super_resolved_prediction.models.flow_matching.components.joint_lite import (
    JointLiteTraining,
)
from super_resolved_prediction.models.flow_matching.components.kappa_schedulers import (
    CubicKappaScheduler,
    LinearKappaScheduler,
)
from super_resolved_prediction.models.moss.components.grid import target_grid
from super_resolved_prediction.models.moss.components.heads import ProgressiveUpsampleHead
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


class MOSSFlowLitModule(pl.LightningModule):
    """MOSS-Flow: discrete segmentation flow matching with categorical mixture states.

    With ``joint_lite``, the module also trains the feature head's classifier (MOSS-Lite) on the
    flow condition, and logs its metrics as ``{stage}/lite/*``. Validation and test metrics sample
    with ``sampling_steps`` categorical Euler updates, or with ``discrete_corrector_sample`` (Gat
    et al., 2024) when ``sampler="corrector"``. The last update reads out the endpoint mode when
    ``argmax_last`` is true, and a categorical draw otherwise.
    """

    def __init__(
        self,
        encoder: UTAE,
        feature_head: ProgressiveUpsampleHead,
        flow_model: FlowUNet,
        flow_head: SegmentationFlowHead | BinarySegmentationFlowHead,
        kappa_scheduler: CubicKappaScheduler | LinearKappaScheduler,
        optimizer: torch.optim.Optimizer,
        input_gsd: float,
        target_gsd: float,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        warmup: LinearWarmup | None = None,
        num_classes: int = 20,
        f1_metric: bool = False,
        fid_metric: bool = True,
        validation_times: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
        sampling_steps: int = 10,
        utae_learning_rate: float = 1e-3,
        compile: bool = True,
        scheduler_monitor: str = "val/flow_loss",
        joint_lite: JointLiteTraining | None = None,
        argmax_last: bool = True,
        sampler: Literal["euler", "corrector"] = "euler",
        corrector_strength: float = 10.0,
        cond_drop_prob: float = 0.0,
        guidance_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if not validation_times or any(not 0.0 <= time <= 1.0 for time in validation_times):
            raise ValueError("validation_times must be a non-empty sequence in [0, 1]")
        if not isinstance(feature_head, ProgressiveUpsampleHead):
            raise TypeError(
                "Flow matching requires a ProgressiveUpsampleHead that produces target-grid "
                f"features; got {type(feature_head).__name__}."
            )
        if utae_learning_rate < 0:
            raise ValueError("UTAE learning rate must be non-negative")

        self.utae = UTAEModel(encoder=encoder)
        self.feature_head = feature_head
        self.flow_model = flow_model
        self.flow_head = flow_head
        self.utae_learning_rate = utae_learning_rate
        flow_model.condition_on(feature_head.feature_out_channels)
        self.kappa_scheduler = kappa_scheduler
        self.input_gsd = input_gsd
        self.target_gsd = target_gsd
        self.num_classes = num_classes
        self.fid_metric = fid_metric
        self.validation_times = tuple(validation_times)
        self.sampling_steps = sampling_steps
        self.joint_lite = joint_lite
        self.argmax_last = argmax_last
        self.sampler = sampler
        self.corrector_strength = corrector_strength
        self.cond_drop_prob = cond_drop_prob
        self.guidance_scale = guidance_scale

        self.validation_sampling_times = tuple(
            float(time) for time in torch.linspace(0.0, 1.0, sampling_steps + 1)[1:]
        )
        metric_args = {
            "num_classes": flow_head.num_classes,
            "ignore_index": flow_head.ignore_index,
        }
        # Dynamic metric kwargs are valid for torchmetrics, but ty loses their literal types.
        self.val_refined_acc = nn.ModuleList(
            MulticlassAccuracy(average="micro", **metric_args)  # ty: ignore[invalid-argument-type]
            for _ in self.validation_sampling_times
        )
        self.val_refined_iou = nn.ModuleList(
            MulticlassJaccardIndex(**metric_args)  # ty: ignore[invalid-argument-type]
            for _ in self.validation_sampling_times
        )
        self.test_refined_acc = MulticlassAccuracy(average="micro", **metric_args)  # ty: ignore[invalid-argument-type]
        self.test_refined_iou = MulticlassJaccardIndex(**metric_args)  # ty: ignore[invalid-argument-type]
        self.test_chamfer = ChamferDistance(ignore_index=flow_head.ignore_index, void_dilation=2)
        self.test_lite_chamfer = ChamferDistance(
            ignore_index=flow_head.ignore_index, void_dilation=2
        )
        self.test_fid: SegmentationFID | None = None
        self.test_lite_fid: SegmentationFID | None = None
        self.val_refined_f1: nn.ModuleList | None = None
        self.test_refined_f1: Metric | None = None
        self.val_refined_precision_recall: MetricCollection | None = None
        self.test_refined_precision_recall: MetricCollection | None = None
        if f1_metric:
            self.val_refined_f1 = nn.ModuleList(
                f1_score_metrics(flow_head.num_classes, flow_head.ignore_index, ("f1",))["f1"]
                for _ in self.validation_sampling_times
            )
            self.test_refined_f1 = f1_score_metrics(
                flow_head.num_classes, flow_head.ignore_index, ("f1",)
            )["f1"]
            precision_recall = MetricCollection(
                {
                    **f1_score_metrics(
                        flow_head.num_classes, flow_head.ignore_index, ("precision", "recall")
                    )
                }
            )
            self.val_refined_precision_recall = precision_recall.clone(prefix="val/refined_")
            self.test_refined_precision_recall = precision_recall.clone(prefix="test/")
        if joint_lite is not None:
            joint_lite.configure_metrics(num_classes, f1_metric=f1_metric)
        self.save_hyperparameters(logger=False)

    @property
    def ignore_index(self) -> int:
        return self.flow_head.ignore_index

    def working_shape(self, input_shape: Sequence[int]) -> tuple[int, int]:
        """The flow grid: ``target_gsd`` over the footprint of the input grid."""
        return target_grid(input_shape, self.input_gsd, self.target_gsd)

    def prepare_target(
        self, batch: Mapping[str, Tensor], working_size: tuple[int, int]
    ) -> tuple[Tensor, Tensor]:
        """Targets on the flow grid: hard labels, or pooled cell histograms when coarser."""
        labels = batch["target"].long()
        if working_size == labels.shape[-2:]:
            return labels, labels.ne(self.ignore_index)

        support = F.interpolate(
            labels.ne(self.ignore_index).float()[:, None], size=working_size, mode="area"
        )[:, 0]
        valid = support > 0
        if self.flow_head.channels == 1:
            foreground = F.interpolate(
                labels.eq(1).float()[:, None], size=working_size, mode="area"
            )[:, 0]
            target = foreground / support.clamp_min(torch.finfo(support.dtype).eps)
        else:
            one_hot = (
                F.one_hot(
                    labels.clamp(0, self.flow_head.num_classes - 1), self.flow_head.num_classes
                )
                .permute(0, 3, 1, 2)
                .float()
            )
            one_hot *= labels.ne(self.ignore_index)[:, None]
            target = F.interpolate(one_hot, size=working_size, mode="area")
            target = target / support[:, None].clamp_min(torch.finfo(target.dtype).eps)

        return target, valid

    def decode(self, endpoint: Tensor) -> Tensor:
        """Convert flow-space probabilities or one-hot states to integer class labels."""
        if self.flow_head.channels == 1:
            return (endpoint[:, 0] >= 0.5).long()
        return endpoint.argmax(dim=1)

    @staticmethod
    def _sampling_time_label(time: float) -> str:
        """Format a stable compact time label for metric keys."""
        return f"{time:.6f}".rstrip("0").rstrip(".")

    def setup(self, stage: str) -> None:
        hparams: Any = self.hparams
        if (
            hparams.compile
            and stage in ("fit", "test")
            and self.flow_model._compiled_call_impl is None
        ):
            self.utae.encoder.compile()
            self.flow_model.compile()

    @staticmethod
    def _generator(device: torch.device, seed: int | None) -> torch.Generator | None:
        """Create one optional reproducible generator on the active device."""
        return None if seed is None else torch.Generator(device=device).manual_seed(seed)

    def _condition_features(self, batch: Mapping[str, Tensor]) -> Tensor:
        """Build target-grid features without evaluating a classification head."""
        target_size = self.working_shape(batch["s2"].shape)
        target_doy = batch.get("target_doy")
        context = nullcontext() if self.training else torch.no_grad()
        with context:
            decoder_features = self.utae.get_features(
                batch["s2"], batch["temporal_enc_s2"], target_doy=target_doy
            )
            condition = self.feature_head.forward_features(
                decoder_features, target_size, target_doy=target_doy
            )
        if condition.shape[-2:] != target_size:
            raise ValueError(
                "Feature head must produce the flow grid exactly: "
                f"expected {target_size}, got {tuple(condition.shape[-2:])}."
            )
        return condition

    def _prepare_flow_batch(
        self,
        batch: Mapping[str, Tensor],
        *,
        noise_seed: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Extract flow conditioning features, target classes, valid mask, and initial noise."""
        condition = self._condition_features(batch)
        target, valid = self.prepare_target(batch, (condition.shape[-2], condition.shape[-1]))
        generator = self._generator(condition.device, noise_seed)
        # Draw target classes before initial noise to keep the generator draw order deterministic.
        target = sample_target_classes(self.flow_head, target, valid, generator=generator)
        initial = sample_uniform_state(self.flow_head, condition, generator=generator)
        return target, valid, condition, initial

    def _predict(self, state: Tensor, time: Tensor, condition: Tensor) -> Tensor:
        """Run the flow U-Net conditioned on ``condition``."""
        return self.flow_model(torch.cat((state, condition), dim=1), time)

    def _predict_guided(self, state: Tensor, time: Tensor, condition: Tensor) -> Tensor:
        """Run CFG-guided flow U-Net when ``guidance_scale != 1.0``, else single conditional pass."""
        if self.guidance_scale == 1.0:
            return self._predict(state, time, condition)
        b = state.shape[0]
        state_cat = torch.cat((state, state), dim=0)
        cond_cat = torch.cat((condition, torch.zeros_like(condition)), dim=0)
        time_cat = torch.cat((time, time), dim=0)
        logits_cond, logits_uncond = self._predict(state_cat, time_cat, cond_cat).split(b, dim=0)
        return logits_uncond + self.guidance_scale * (logits_cond - logits_uncond)

    def training_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> Tensor:
        target, valid, condition, initial = self._prepare_flow_batch(batch)
        kappa = self.kappa_scheduler.sample(condition.shape[0], condition.device)
        flow_condition = condition
        if self.cond_drop_prob > 0.0:
            keep = (
                torch.rand((condition.shape[0], 1, 1, 1), device=condition.device)
                >= self.cond_drop_prob
            ).to(condition.dtype)
            flow_condition = condition * keep
        flow_loss = discrete_flow_loss(
            partial(self._predict, condition=flow_condition),
            self.flow_head,
            initial,
            target,
            valid,
            kappa,
        )
        self.log("train/flow_loss", flow_loss, on_step=True, on_epoch=True, prog_bar=True)
        if self.joint_lite is None:
            return flow_loss
        lite_loss, _ = self.joint_lite.step(
            self.feature_head.classify(condition), batch["target"].long()
        )
        epoch = self.current_epoch + batch_idx / max(int(self.trainer.num_training_batches), 1)
        w_lite = self.joint_lite.lite_weight(epoch)
        self.log("train/lite_loss", lite_loss, on_step=True, on_epoch=True)
        self.log("train/w_lite", w_lite, on_step=True, on_epoch=False)
        self.log("train/w_flow", 1.0 - w_lite, on_step=True, on_epoch=False)
        return w_lite * lite_loss + (1.0 - w_lite) * flow_loss

    def _update_lite_metrics(
        self, condition: Tensor, batch: Mapping[str, Tensor], stage: str
    ) -> Tensor | None:
        """Score the MOSS-Lite head on the flow condition during joint training."""
        if self.joint_lite is None:
            return None
        target = batch["target"].long()
        loss, preds = self.joint_lite.step(self.feature_head.classify(condition), target)
        metrics = self.joint_lite.val_metrics if stage == "val" else self.joint_lite.test_metrics
        metrics(preds, self.joint_lite.prepare_target(target))
        self.log(f"{stage}/lite/loss", loss, on_epoch=True, sync_dist=True)
        self.log_dict(metrics, on_epoch=True, sync_dist=True)
        return preds

    def _validation_loss(
        self,
        target: Tensor,
        valid: Tensor,
        condition: Tensor,
        initial: Tensor,
        batch_idx: int,
    ) -> Tensor:
        """Mean deterministic validation flow loss across the configured flow times."""
        predict = partial(self._predict, condition=condition)
        losses = [
            discrete_flow_loss(
                predict,
                self.flow_head,
                initial,
                target,
                valid,
                condition.new_full((condition.shape[0],), time),
                generator=self._generator(
                    condition.device, batch_idx * len(self.validation_times) + index
                ),
            )
            for index, time in enumerate(self.validation_times)
        ]
        return torch.stack(losses).mean()

    def _log_validation_metrics(
        self, refined_predictions: Sequence[Tensor], target: Tensor
    ) -> None:
        """Update and log per-step sampled validation metrics."""
        for time, prediction, accuracy, iou in zip(
            self.validation_sampling_times,
            refined_predictions,
            self.val_refined_acc,
            self.val_refined_iou,
            strict=True,
        ):
            label = self._sampling_time_label(time)
            accuracy(prediction, target)
            iou(prediction, target)
            self.log(
                f"val/refined_acc_t{label}",
                cast(Metric, accuracy),
                logger=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                f"val/refined_miou_t{label}",
                cast(Metric, iou),
                logger=False,
                on_epoch=True,
                sync_dist=True,
            )
        if self.val_refined_f1 is not None:
            for time, prediction, f1 in zip(
                self.validation_sampling_times,
                refined_predictions,
                self.val_refined_f1,
                strict=True,
            ):
                label = self._sampling_time_label(time)
                f1(prediction, target)
                self.log(
                    f"val/refined_f1_t{label}",
                    cast(Metric, f1),
                    logger=False,
                    on_epoch=True,
                    sync_dist=True,
                )
        if self.val_refined_precision_recall is not None:
            self.val_refined_precision_recall(refined_predictions[-1], target)
            self.log_dict(self.val_refined_precision_recall, on_epoch=True, sync_dist=True)

    def validation_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> None:
        target, valid, condition, initial = self._prepare_flow_batch(batch, noise_seed=batch_idx)
        val_loss = self._validation_loss(target, valid, condition, initial, batch_idx)
        self.log(
            "val/flow_loss",
            val_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=condition.shape[0],
            sync_dist=True,
        )
        self._update_lite_metrics(condition, batch, "val")
        native_target = batch["target"].long()
        predictions: list[Tensor] = []

        def record_state(state: Tensor, time: Tensor) -> None:
            """Decode the sample at each integration boundary for per-step metrics."""
            t = float(time)
            if not any(abs(t - boundary) < 1e-6 for boundary in self.validation_sampling_times):
                return
            if abs(t - 1.0) < 1e-6:
                endpoint = state.detach()
            else:
                endpoint = self.flow_head.prediction(
                    self._predict(state, time.expand(state.shape[0]), condition)
                ).detach()
            predictions.append(self._native_predictions(endpoint, batch)[0])

        self._sample_flow(
            condition,
            initial,
            on_state=record_state,
            generator=self._generator(initial.device, batch_idx),
        )
        self._log_validation_metrics(predictions, native_target)

    def on_validation_epoch_end(self) -> None:
        """Log metrics from the final sampled endpoint."""
        metric_groups = {
            "acc": self.val_refined_acc,
            "miou": self.val_refined_iou,
        }
        if self.val_refined_f1 is not None:
            metric_groups["f1"] = self.val_refined_f1
        for name, metrics in metric_groups.items():
            self.log(
                f"val/refined_{name}",
                cast(Metric, metrics[-1]),
                on_epoch=True,
                prog_bar=name == "f1",
                sync_dist=True,
            )

    def _native_predictions(
        self, refined: Tensor, batch: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        """Decode flow output on the native label grid, resizing when the flow grid is coarser."""
        target = batch["target"].long()
        if refined.shape[-2:] != target.shape[-2:]:
            refined = F.interpolate(refined, size=target.shape[-2:], mode="nearest-exact")
        return self.decode(refined), target

    def _test_predictions(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Sampled prediction, native target, and flow condition."""
        _, _, condition, initial = self._prepare_flow_batch(batch)
        refined = self._sample_flow(condition, initial)
        return *self._native_predictions(refined, batch), condition

    def _update_distances(
        self,
        chamfer: ChamferDistance,
        fid: SegmentationFID | None,
        prediction: Tensor,
        target: Tensor,
        batch: Mapping[str, Tensor],
    ) -> SegmentationFID | None:
        """Update boundary Chamfer and, when enabled, the FID; return the (built) FID."""
        label_gsd = self.input_gsd * batch["s2"].shape[-1] / target.shape[-1]
        chamfer.update(prediction, target, gsd=label_gsd)
        if not self.fid_metric:
            return fid
        return update_test_fid(fid, self, prediction, target, self.ignore_index)

    def test_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> dict[str, Tensor]:
        refined_prediction, target, condition = self._test_predictions(batch)
        self.test_refined_acc(refined_prediction, target)
        self.test_refined_iou(refined_prediction, target)
        self.log("test/acc", self.test_refined_acc, on_epoch=True, sync_dist=True, prog_bar=True)
        self.log("test/miou", self.test_refined_iou, on_epoch=True, sync_dist=True)
        if self.test_refined_f1 is not None:
            self.test_refined_f1(refined_prediction, target)
            self.log("test/f1", self.test_refined_f1, on_epoch=True, sync_dist=True)
        if self.test_refined_precision_recall is not None:
            self.test_refined_precision_recall(refined_prediction, target)
            self.log_dict(self.test_refined_precision_recall, on_epoch=True, sync_dist=True)
        self.test_fid = self._update_distances(
            self.test_chamfer, self.test_fid, refined_prediction, target, batch
        )
        lite_prediction = self._update_lite_metrics(condition, batch, "test")
        if lite_prediction is not None:
            lite_target = (
                self.joint_lite.prepare_target(target) if self.joint_lite is not None else target
            )
            self.test_lite_fid = self._update_distances(
                self.test_lite_chamfer, self.test_lite_fid, lite_prediction, lite_target, batch
            )
        return {"preds": refined_prediction}

    def on_test_epoch_end(self) -> None:
        log_test_distances(self, self.test_fid, self.test_chamfer, "test")
        self.test_fid = None
        if self.joint_lite is not None:
            log_test_distances(self, self.test_lite_fid, self.test_lite_chamfer, "test/lite")
            self.test_lite_fid = None

    def model_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Produce midpoint flow loss, sampled prediction, and native target."""
        target, valid, condition, initial = self._prepare_flow_batch(batch)
        refined_flow = self._sample_flow(condition, initial)
        refined, native_target = self._native_predictions(refined_flow, batch)
        loss = discrete_flow_loss(
            partial(self._predict, condition=condition),
            self.flow_head,
            initial,
            target,
            valid,
            initial.new_full((initial.shape[0],), 0.5),
        )
        return loss, refined, native_target

    def flow_visualization_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Return full-grid sampled prediction and target."""
        refined, target, _ = self._test_predictions(batch)
        return refined, target

    def _sample_flow(
        self,
        condition: Tensor,
        initial: Tensor,
        *,
        on_state: Callable[[Tensor, Tensor], None] | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        predict = partial(self._predict_guided, condition=condition)
        if self.sampler == "corrector":
            return discrete_corrector_sample(
                predict,
                self.flow_head,
                initial,
                steps=self.sampling_steps,
                on_state=on_state,
                generator=generator,
                argmax_last=self.argmax_last,
                strength=self.corrector_strength,
            )
        return discrete_euler_sample(
            predict,
            self.flow_head,
            initial,
            steps=self.sampling_steps,
            on_state=on_state,
            generator=generator,
            argmax_last=self.argmax_last,
        )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        clone_checkpoint_state_dict(checkpoint)

    def configure_optimizers(self) -> Any:
        hparams: Any = self.hparams
        utae_group = {
            "params": chain(self.utae.parameters(), self.feature_head.parameters()),
            "lr": self.utae_learning_rate,
            "warmup": True,
            "utae": True,
        }
        optimizer = hparams.optimizer(
            params=[{"params": self.flow_model.parameters(), "warmup": True}, utae_group]
        )
        warmup: LinearWarmup | None = hparams.warmup
        if warmup is not None:
            warmup.initialize(optimizer)
        if hparams.scheduler is None:
            return {"optimizer": optimizer}

        scheduler = hparams.scheduler(optimizer=optimizer)
        scheduler_config: dict[str, Any] = {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
        }
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler_config["monitor"] = hparams.scheduler_monitor
            scheduler_config["frequency"] = self.trainer.check_val_every_n_epoch or 1
        return {"optimizer": optimizer, "lr_scheduler": scheduler_config}

    def optimizer_step(
        self, epoch: int, batch_idx: int, optimizer: Any, optimizer_closure: Any = None
    ) -> None:
        hparams: Any = self.hparams
        warmup: LinearWarmup | None = hparams.warmup
        if warmup is not None:
            warmup.apply(
                optimizer,
                epoch=epoch,
                batch_idx=batch_idx,
                steps_per_epoch=max(int(self.trainer.num_training_batches), 1),
            )
        self._log_learning_rates(optimizer)
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    def _log_learning_rates(self, optimizer: torch.optim.Optimizer) -> None:
        """Log flow and semantic U-TAE group learning rates for experiment dashboards."""
        self.log("train/lr", optimizer.param_groups[0]["lr"], on_step=True, on_epoch=False)
        self.log("train/lr/flow", optimizer.param_groups[0]["lr"], on_step=True, on_epoch=False)
        for group in optimizer.param_groups[1:]:
            if group.get("utae"):
                self.log("train/lr/utae", group["lr"], on_step=True, on_epoch=False)

    def lr_scheduler_step(
        self,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        metric: Any | None,
    ) -> None:
        """Delay plateau schedulers until warmup + joint transition; step epoch schedulers after warmup."""
        if isinstance(scheduler, ReduceLROnPlateau):
            if self.plateau_tracking():
                super().lr_scheduler_step(scheduler, metric)
            return
        hparams: Any = self.hparams
        warmup: LinearWarmup | None = hparams.warmup
        if warmup is None or not warmup.is_active(self.current_epoch):
            super().lr_scheduler_step(scheduler, metric)

    def plateau_tracking(self) -> bool:
        """Whether warmup and the joint transition are over, so the plateau monitors act."""
        hparams: Any = self.hparams
        warmup: LinearWarmup | None = hparams.warmup
        if warmup is not None and warmup.is_active(self.current_epoch):
            return False
        return self.joint_lite is None or not self.joint_lite.is_active(self.current_epoch)

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> _IncompatibleKeys:
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        core_prefixes = ("utae.", "feature_head.", "flow_model.")
        missing = [key for key in result.missing_keys if key.startswith(core_prefixes)]
        unexpected = [key for key in result.unexpected_keys if key.startswith(core_prefixes)]
        if missing or unexpected:
            raise RuntimeError(
                "MOSS-Flow checkpoint must contain both encoder/head and flow weights; "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        return result
