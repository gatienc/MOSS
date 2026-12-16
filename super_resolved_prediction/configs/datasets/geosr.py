"""Shared GeoSR-Bench-TS configuration building blocks."""

from dataclasses import dataclass
from functools import partial

from hydra_zen import ZenStore, builds
from omegaconf import DictConfig, OmegaConf

from super_resolved_prediction.datamodules.geosr import GeoSRDataModule
from super_resolved_prediction.datasets.geosr import GEOSR_TASK_SPECS
from super_resolved_prediction.models.flow_matching.segmentation_flow_matching import (
    MOSSFlowLitModule,
)
from super_resolved_prediction.models.moss.components.moss import MOSS
from super_resolved_prediction.models.moss.moss_lite import MOSSLiteLitModule

from ..flow_matching.models import FlowUNetConfig, segmentation_flow_head
from ..flow_matching.training import (
    FLOW_MAX_EPOCHS,
    moss_joint_ema_experiment,
    moss_joint_experiment,
)

# MOSS, the default encoder of every GeoSR model builder (MOSS-Lite and MOSS-Flow recipes): the
# top level is on twice the input grid (~5 m), and the decoder output is on that grid. In the
# flow models it is the conditioning encoder only; heads track the decoder width via
# feature_dim="${model.encoder.utae_decoder_widths[0]}".
MOSSGeoSRNetConfig = builds(
    MOSS,
    input_dim=10,
    input_width=128,  # input block, 10 m
    input_repetitions=2,
    fine_width=128,  # fine block, 5 m
    fine_repetitions=2,
    utae_encoder_widths=[128, 128],  # down blocks: 10 m, 20 m (bottleneck)
    utae_encoder_repetitions=[2, 2],
    utae_decoder_widths=[128, 128],  # up blocks: 5 m (output), 10 m
    utae_decoder_repetitions=[2, 2],
    fine_scale=2.0,
    populate_full_signature=True,
)

# Epoch budget of the GeoSR recipes, except flow matching (FLOW_MAX_EPOCHS).
GEOSR_MAX_EPOCHS = 100


def geosr_segmentation_model(
    num_classes: int,
    target_gsd: float,
    encoder: object = MOSSGeoSRNetConfig,
) -> object:
    """Build a GeoSR supervised segmentation configuration for the selected encoder."""
    # hydra-zen's metaclass builder overloads do not model these interpolated configs.
    return builds(  # ty: ignore[no-matching-overload]
        MOSSLiteLitModule,
        encoder=encoder,
        seg_head="${head.head}",
        criterion="${loss.criterion}",
        optimizer="${optimizer}",
        scheduler="${scheduler}",
        num_classes=num_classes,
        input_gsd="${data.input_gsd}",
        target_gsd=target_gsd,
        scheduler_monitor="val/f1",
        f1_metric=True,
        populate_full_signature=True,
    )


def geosr_supervised_experiment(
    data: str,
    model: str,
    *,
    binary: bool = False,
    batch_size: int = 16,
    eval_batch_size: int = 16,
    test_batch_size: int | None = None,
) -> DictConfig:
    """Build a GeoSR MOSS-Lite supervised preset on the native target grid."""
    return OmegaConf.create(
        {
            "defaults": [
                {"override /data": data},
                {"override /model": model},
                {"override /head": "direct"},
                {"override /loss": "binary_cross_entropy" if binary else "cross_entropy"},
                {"override /callbacks": "default"},
                {"override /test_visualizer": "segmentation"},
                {"override /scheduler": "reduce_on_plateau"},
                {"override /warmup": "linear"},
            ],
            "tags": ["geosr", data, "segmentation", "moss_lite"],
            "optimized_metric": "val/f1",
            # test_batch_size stays free for metrics that need small batches (e.g. FID/chamfer
            # on the test split).
            "data": {
                "batch_size": batch_size,
                "eval_batch_size": eval_batch_size,
                **({} if test_batch_size is None else {"test_batch_size": test_batch_size}),
            },
            "callbacks": _geosr_f1_callbacks(),
            "trainer": {"max_epochs": GEOSR_MAX_EPOCHS},
            # Binary tasks emit a single logit channel regardless of the model's class count.
            **({} if not binary else {"head": {"head": {"num_classes": 1}}}),
        }
    )


def _geosr_f1_callbacks() -> dict[str, object]:
    """Align supervised segmentation checkpointing and stopping with its F1 scheduler."""
    return {
        "model_checkpoint": {"monitor": "val/f1", "mode": "max"},
        "early_stopping": {"monitor": "val/f1", "mode": "max", "min_delta": 1e-4},
    }


def geosr_flow_experiment(
    data: str,
    model: str,
    *,
    binary: bool = False,
    batch_size: int = 64,
    eval_batch_size: int = 1,
    test_batch_size: int | None = None,
    accumulate_grad_batches: int = 1,
) -> DictConfig:
    """Build a full-patch GeoSR MOSS-Flow preset."""
    return OmegaConf.create(
        {
            "defaults": [
                {"override /data": data},
                {"override /model": model},
                {"override /loss": None},
                {"override /kappa_scheduler": "cubic"},
                {"override /head": "direct"},
                {"override /scheduler": "flow_reduce_on_plateau"},
                {"override /warmup": "linear"},
                {"override /callbacks": "segmentation_flow_matching"},
                {"override /test_visualizer": "flow"},
            ],
            "tags": ["geosr", data, "moss_flow"],
            "wandb": {"group": "moss_flow"},
            "data": {
                "batch_size": batch_size,
                "eval_batch_size": eval_batch_size,
                **({} if test_batch_size is None else {"test_batch_size": test_batch_size}),
            },
            "trainer": {
                "max_epochs": FLOW_MAX_EPOCHS,
                "log_every_n_steps": 1,
                "accumulate_grad_batches": accumulate_grad_batches,
            },
            # Checkpoint, stop, and reduce the LR on the sampled F1 (an improvement counts from 0.2 points).
            "optimized_metric": "val/refined_f1",
            "callbacks": {
                "model_checkpoint": {"monitor": "val/refined_f1", "mode": "max"},
                "early_stopping": {
                    "monitor": "val/refined_f1",
                    "mode": "max",
                    "min_delta": 2e-3,
                },
            },
            "scheduler": {"mode": "max", "threshold": 2e-3, "threshold_mode": "abs"},
            "model": {"scheduler_monitor": "val/refined_f1"},
            # The paper's test sampler: 3 Euler steps, argmax at the last one.
            "test_sampling": {"sampling_steps": 3, "argmax_last": True},
            # Binary tasks emit a single logit channel regardless of the model's class count.
            **({} if not binary else {"head": {"head": {"num_classes": 1}}}),
        }
    )


def geosr_segmentation_flow_model(
    num_classes: int,
    target_gsd: float,
    *,
    ignore_index: int = -100,
    binary: bool = False,
    encoder: object = MOSSGeoSRNetConfig,
) -> object:
    """Build a GeoSR MOSS-Flow configuration."""
    # hydra-zen's metaclass builder overloads do not model these interpolated configs.
    return builds(  # ty: ignore[no-matching-overload]
        MOSSFlowLitModule,
        encoder=encoder,
        feature_head="${head.head}",
        flow_model=FlowUNetConfig,
        flow_head=segmentation_flow_head(num_classes, ignore_index, binary=binary),
        input_gsd="${data.input_gsd}",
        target_gsd=target_gsd,
        num_classes=num_classes,
        f1_metric=True,
        # Validation samples with one step; test uses ``test_sampling``.
        sampling_steps=1,
        optimizer="${optimizer}",
        scheduler="${scheduler}",
        validation_times=(0.1, 0.3, 0.5, 0.7, 0.9),
        utae_learning_rate=1e-3,
        populate_full_signature=True,
    )


@dataclass(frozen=True)
class GeoSRRecipe:
    """One GeoSR-Bench-TS segmentation task.

    Its ``GEOSR_TASK_SPECS`` entry gives the exact input GSD and the label GSD, the target grid of
    MOSS-Lite and MOSS-Flow.
    """

    name: str
    batch_size: int = 16
    eval_batch_size: int = 16
    test_batch_size: int = 1  # test keeps every date; FID and chamfer are sample-wise
    flow_eval_batch_size: int = 1
    # The flow recipes' optimizer batch of 12 accumulates this many micro-batches.
    flow_accumulate: int = 1


GEOSR_DATASETS = (
    GeoSRRecipe("chesapeake_rsc"),
    GeoSRRecipe("road_detection"),
    GeoSRRecipe(
        "us_buildings",
        eval_batch_size=16,
        flow_eval_batch_size=32,
    ),
    GeoSRRecipe(
        "vermont_lc",
        # 128 channels on the 1200 px grid: accumulate 2 micro-batches of 6 to stay within
        # the int32 tensor indexing limit (2^31 elements).
        eval_batch_size=8,
        flow_accumulate=2,
    ),
)


def register_geosr(store: ZenStore) -> None:
    """Register the data, model and experiment configs of every ``GEOSR_DATASETS`` task."""
    experiment = partial(store, group="experiment", package="_global_")

    for d in GEOSR_DATASETS:
        name = f"geosr_{d.name}"
        spec = GEOSR_TASK_SPECS[d.name]
        binary = spec.num_classes == 2
        supervised = partial(
            geosr_supervised_experiment,
            binary=binary,
            batch_size=d.batch_size,
            eval_batch_size=d.eval_batch_size,
            test_batch_size=d.test_batch_size,
        )
        flow = partial(
            geosr_flow_experiment,
            binary=binary,
            batch_size=12 // d.flow_accumulate,
            accumulate_grad_batches=d.flow_accumulate,
            eval_batch_size=d.flow_eval_batch_size,
            test_batch_size=d.test_batch_size,
        )
        flow_model = partial(
            geosr_segmentation_flow_model,
            spec.num_classes,
            spec.target_gsd,
            binary=binary,
        )

        data_dir = f"${{paths.data_dir}}/GeoSR-Bench-TS/S2/{spec.directory_name}"
        data = builds(
            GeoSRDataModule,
            data_dir=data_dir,
            train_frames=16,
            dataset_name=name,
            input_gsd=spec.input_gsd,
            populate_full_signature=True,
        )
        store(data, name=name, group="data")
        model = partial(geosr_segmentation_model, spec.num_classes)
        store(model(spec.target_gsd), name=f"moss_lite_{name}", group="model")
        store(flow_model(), name=f"moss_flow_{name}", group="model")
        experiment(supervised(name, f"moss_lite_{name}"), name=f"{name}_moss_lite")
        experiment(flow(name, f"moss_flow_{name}"), name=f"{name}_moss_flow")
        joint = moss_joint_experiment(
            # MOSS-Lite also classifies the validation condition: its own eval batch keeps
            # the 128-channel target-grid features under the 2^31-element kernel limit.
            flow(name, f"moss_flow_{name}", eval_batch_size=d.eval_batch_size),
            "f1",
            "binary_cross_entropy" if binary else "cross_entropy",
            "moss_joint",
        )
        experiment(joint, name=f"{name}_moss_joint")
        experiment(moss_joint_ema_experiment(joint), name=f"{name}_moss_joint_ema")
