"""Morocco tree-crown segmentation configuration definitions."""

from functools import partial

from hydra_zen import ZenStore, builds
from omegaconf import DictConfig, OmegaConf

from super_resolved_prediction.datamodules.morocco import MoroccoDataModule
from super_resolved_prediction.datasets.morocco import MOROCCO_IGNORE_INDEX
from super_resolved_prediction.models.flow_matching.segmentation_flow_matching import (
    MOSSFlowLitModule,
)
from super_resolved_prediction.models.moss.components.moss import MOSS
from super_resolved_prediction.models.moss.moss_lite import MOSSLiteLitModule

from ..flow_matching.models import FlowUNetConfig, segmentation_flow_head
from ..flow_matching.training import (
    moss_joint_ema_experiment,
    moss_joint_experiment,
)

# Exact Open-Canopy MOSS encoder architecture (matches Jean Zay run 58306711 epoch_076.ckpt):
# levels at 5, 10, 20 and 40 m with 32-channel decoder output.
MOSSOpenCanopyNetConfig = builds(
    MOSS,
    input_dim=10,
    input_width=64,
    fine_width=64,
    utae_encoder_widths=[64, 64, 64],
    utae_decoder_widths=[32, 32, 32],
    input_repetitions=2,
    fine_repetitions=1,
    fine_scale=2.0,
    populate_full_signature=True,
)

MOROCCO_MAX_EPOCHS = 100

MoroccoDataConfig = builds(
    MoroccoDataModule,
    data_dir="${paths.data_dir}/Morocco-S2-TS",
    dataset_name="morocco",
    fold=0,
    include_pre_2017_in_train=True,
    # Exclude 2008-2013 blocks (>90d before Sentinel-2 launch), keeping 2015-2024 (125 blocks).
    max_train_temporal_offset_days=90,
    patch_size_s2=60,
    train_stride_s2=30,
    # Cap crops per giant block (b0020/b0021/b0023) so all ~105 training blocks stay balanced.
    max_train_crops_per_block=8,
    input_gsd=10.0,
    # Start at 1.5 m (400x400 via nearest-neighbor resize from 0.5 m) to match Open-Canopy's GSD;
    # override ``data.target_gsd=0.5`` later to train directly on the native 0.5 m (1200x1200) grid.
    target_gsd=1.5,
    d4_augment=True,
    norm_stats="open_canopy",
    batch_size=16,
    eval_batch_size=16,
    test_batch_size=1,
    num_workers=8,
    pin_memory=True,
    train_frames=16,
    populate_full_signature=True,
)

MOSSLiteMoroccoModelConfig = builds(
    MOSSLiteLitModule,
    encoder=MOSSOpenCanopyNetConfig,
    seg_head="${head.head}",
    criterion="${loss.criterion}",
    optimizer="${optimizer}",
    scheduler="${scheduler}",
    num_classes=2,
    ignore_index=MOROCCO_IGNORE_INDEX,
    input_gsd="${data.input_gsd}",
    target_gsd="${data.target_gsd}",
    scheduler_monitor="val/f1",
    f1_metric=True,
    fid_metric=False,
    populate_full_signature=True,
)

MOSSFlowMoroccoModelConfig = builds(  # ty: ignore[no-matching-overload]
    MOSSFlowLitModule,
    encoder=MOSSOpenCanopyNetConfig,
    feature_head="${head.head}",
    flow_model=FlowUNetConfig,
    flow_head=segmentation_flow_head(2, MOROCCO_IGNORE_INDEX, binary=True),
    input_gsd="${data.input_gsd}",
    target_gsd="${data.target_gsd}",
    num_classes=2,
    f1_metric=True,
    fid_metric=False,
    # 3 Euler steps during validation (35 val tiles = ~2 batches/GPU) gives live multi-step
    # discrete flow F1/recall curves on sparse 3 m trees without slowing down epochs.
    sampling_steps=3,
    optimizer="${optimizer}",
    scheduler="${scheduler}",
    validation_times=(0.1, 0.3, 0.5, 0.7, 0.9),
    # Gentle encoder LR preserves Open-Canopy's tree-vs-cropland S2 features while FlowUNet adapts.
    utae_learning_rate=2e-4,
    populate_full_signature=True,
)


MOSSFlowMorocco3ClassModelConfig = builds(  # ty: ignore[no-matching-overload]
    MOSSFlowLitModule,
    encoder=MOSSOpenCanopyNetConfig,
    feature_head="${head.head}",
    flow_model=FlowUNetConfig,
    flow_head=segmentation_flow_head(3, MOROCCO_IGNORE_INDEX, binary=False),
    input_gsd="${data.input_gsd}",
    target_gsd="${data.target_gsd}",
    num_classes=3,
    f1_metric=True,
    fid_metric=False,
    sampling_steps=3,
    optimizer="${optimizer}",
    scheduler="${scheduler}",
    validation_times=(0.1, 0.3, 0.5, 0.7, 0.9),
    utae_learning_rate=2e-4,
    populate_full_signature=True,
)


def _morocco_moss_lite_experiment() -> DictConfig:
    return OmegaConf.create(
        {
            "defaults": [
                {"override /data": "morocco"},
                {"override /model": "moss_lite_morocco"},
                {"override /head": "direct"},
                {"override /loss": "binary_cross_entropy"},
                {"override /callbacks": "default"},
                {"override /test_visualizer": "segmentation"},
                {"override /scheduler": "reduce_on_plateau"},
                {"override /warmup": "linear"},
            ],
            "tags": ["morocco", "segmentation", "moss_lite"],
            # Monitor smooth BCE val/loss: on scattered 3 m trees (~7-9% cover), threshold-0.5
            # val/f1 stays near 0 early on and would prematurely trigger LR decay / early stop.
            "optimized_metric": "val/loss",
            "callbacks": {
                "model_checkpoint": {"monitor": "val/loss", "mode": "min"},
                "early_stopping": {
                    "monitor": "val/loss",
                    "mode": "min",
                    "min_delta": 1e-4,
                    "patience": 25,
                },
            },
            "scheduler": {
                "mode": "min",
                "threshold": 1e-4,
                "threshold_mode": "abs",
                "patience": 10,
            },
            "model": {"scheduler_monitor": "val/loss"},
            "trainer": {"max_epochs": MOROCCO_MAX_EPOCHS},
            "head": {"head": {"num_classes": 1}},
        }
    )


def _morocco_moss_flow_experiment() -> DictConfig:
    return OmegaConf.create(
        {
            "defaults": [
                {"override /data": "morocco"},
                {"override /model": "moss_flow_morocco"},
                {"override /loss": None},
                {"override /kappa_scheduler": "cubic"},
                {"override /head": "direct"},
                {"override /scheduler": "flow_reduce_on_plateau"},
                {"override /warmup": "linear"},
                {"override /callbacks": "segmentation_flow_matching"},
                {"override /test_visualizer": "flow"},
            ],
            "tags": ["morocco", "segmentation", "moss_flow"],
            "wandb": {"group": "moss_flow"},
            "data": {"batch_size": 12, "eval_batch_size": 8, "test_batch_size": 1},
            "trainer": {"max_epochs": 300, "log_every_n_steps": 1},
            "optimized_metric": "val/flow_loss",
            "callbacks": {
                "model_checkpoint": {"monitor": "val/flow_loss", "mode": "min"},
                "early_stopping": {
                    "monitor": "val/flow_loss",
                    "mode": "min",
                    "min_delta": 1e-4,
                    "patience": 40,
                },
            },
            "scheduler": {
                "mode": "min",
                "threshold": 1e-4,
                "threshold_mode": "abs",
                "patience": 15,
            },
            "model": {"scheduler_monitor": "val/flow_loss"},
            "test_sampling": {
                "sampling_steps": 20,
                "sampler": "euler",
                "argmax_last": True,
            },
            "head": {"head": {"num_classes": 1}},
        }
    )


def register_morocco(store: ZenStore) -> None:
    """Register Morocco data, model, and experiment configs with the Hydra ZenStore."""
    experiment = partial(store, group="experiment", package="_global_")
    store(MoroccoDataConfig, name="morocco", group="data")
    store(MOSSLiteMoroccoModelConfig, name="moss_lite_morocco", group="model")
    store(MOSSFlowMoroccoModelConfig, name="moss_flow_morocco", group="model")
    store(MOSSFlowMorocco3ClassModelConfig, name="moss_flow_morocco_3class", group="model")

    flow = _morocco_moss_flow_experiment()
    joint = OmegaConf.merge(
        moss_joint_experiment(flow, "f1", "binary_cross_entropy", "moss_joint"),
        {
            "optimized_metric": "val/flow_loss",
            "callbacks": {
                "model_checkpoint": {"monitor": "val/flow_loss", "mode": "min"},
                "early_stopping": {
                    "monitor": "val/flow_loss",
                    "mode": "min",
                    "min_delta": 1e-4,
                    "patience": 40,
                },
                "lite_checkpoint": {"monitor": "val/lite/loss", "mode": "min"},
            },
            "scheduler": {
                "mode": "min",
                "threshold": 1e-4,
                "threshold_mode": "abs",
                "patience": 15,
            },
            "model": {
                "scheduler_monitor": "val/flow_loss",
                "joint_lite": {"transition_epochs": 50.0},
            },
        },
    )
    assert isinstance(joint, DictConfig)

    # 3-class discrete flow (background / outer_tree / inner_tree) + area-weighted geosampling
    flow_3class = OmegaConf.merge(
        flow,
        {
            "tags": ["morocco", "segmentation", "moss_flow", "3class"],
            "data": {
                "num_classes": 3,
                "geosampling": True,
                "area_sampling_power": 0.5,
                "train_samples_per_epoch": 512,
            },
            "head": {"head": {"num_classes": 3}},
        },
    )
    assert isinstance(flow_3class, DictConfig)
    flow_3class.defaults = [
        {"override /model": "moss_flow_morocco_3class"}
        if hasattr(d, "get") and d.get("override /model") == "moss_flow_morocco"
        else d
        for d in flow.defaults
    ]
    joint_3class = OmegaConf.merge(
        moss_joint_experiment(flow_3class, "f1", "cross_entropy", "moss_joint"),
        {
            "optimized_metric": "val/flow_loss",
            "callbacks": {
                "model_checkpoint": {"monitor": "val/flow_loss", "mode": "min"},
                "early_stopping": {
                    "monitor": "val/flow_loss",
                    "mode": "min",
                    "min_delta": 1e-4,
                    "patience": 40,
                },
                "lite_checkpoint": {"monitor": "val/lite/loss", "mode": "min"},
            },
            "scheduler": {
                "mode": "min",
                "threshold": 1e-4,
                "threshold_mode": "abs",
                "patience": 15,
            },
            "model": {
                "scheduler_monitor": "val/flow_loss",
                "joint_lite": {"transition_epochs": 50.0},
            },
        },
    )
    assert isinstance(joint_3class, DictConfig)

    experiment(_morocco_moss_lite_experiment(), name="morocco_moss_lite")
    experiment(flow, name="morocco_moss_flow")
    experiment(joint, name="morocco_moss_joint")
    joint_ema = moss_joint_ema_experiment(joint)
    experiment(joint_ema, name="morocco_moss_joint_ema")

    joint_ema_cos = OmegaConf.create(OmegaConf.to_container(joint_ema, resolve=False))
    assert isinstance(joint_ema_cos, DictConfig)
    joint_ema_cos.pop("scheduler", None)
    joint_ema_cos.defaults = [
        {"override /scheduler": "cosine"}
        if hasattr(d, "get") and d.get("override /scheduler") is not None
        else d
        for d in joint_ema_cos.defaults
    ]
    experiment(joint_ema_cos, name="morocco_moss_joint_ema_cosine")
    experiment(joint_3class, name="morocco_moss_joint_3class")
    experiment(moss_joint_ema_experiment(joint_3class), name="morocco_moss_joint_3class_ema")

    # Recommended default: Binary MOSS-Lite (is_tree, BCE) + 3-Class Discrete Flow (bg/outer/inner)
    # with BatchNorm in last_refine (for encoder_and_refine transfer), zero-init LTAE relative-lag
    # target-DOY attention bias (+10d train jitter), geosampling, and EMA.
    joint_3c_binlite = OmegaConf.merge(
        moss_joint_experiment(flow_3class, "f1", "binary_cross_entropy", "moss_joint"),
        {
            "tags": ["morocco", "segmentation", "3class", "binlite", "relbias", "moss_joint"],
            "optimized_metric": "val/flow_loss",
            "data": {"target_doy_jitter_days": 10.0},
            "callbacks": {
                "model_checkpoint": {"monitor": "val/flow_loss", "mode": "min"},
                "early_stopping": {
                    "monitor": "val/flow_loss",
                    "mode": "min",
                    "min_delta": 1e-4,
                    "patience": 40,
                },
                "lite_checkpoint": {"monitor": "val/lite/loss", "mode": "min"},
            },
            "scheduler": {
                "mode": "min",
                "threshold": 1e-4,
                "threshold_mode": "abs",
                "patience": 15,
            },
            "head": {"head": {"num_classes": 1, "norm": "batch"}},
            "model": {
                "encoder": {"ltae_target_doy_rel_bias": True},
                "scheduler_monitor": "val/flow_loss",
                "joint_lite": {"transition_epochs": 50.0, "binary_target": True},
            },
        },
    )
    assert isinstance(joint_3c_binlite, DictConfig)
    joint_3c_binlite_ema = moss_joint_ema_experiment(joint_3c_binlite)
    experiment(joint_3c_binlite_ema, name="morocco_moss_joint_3class_binlite_ema")

    # Native 0.5 m default (patch_size_s2=60 -> 1200x1200, eff. batch 24 on 2 GPUs,
    # lean 6-block FlowUNet capped at 64 ch for ~90 m receptive field without overfitting).
    joint_3c_binlite_05m_ema = OmegaConf.merge(
        joint_3c_binlite_ema,
        {
            "tags": [
                "morocco",
                "segmentation",
                "3class",
                "binlite",
                "0p5m",
                "nb6c64",
                "relbias",
                "moss_joint",
                "ema",
            ],
            "data": {
                "target_gsd": 0.5,
                "patch_size_s2": 60,
                "batch_size": 2,
                "eval_batch_size": 2,
                "test_batch_size": 1,
            },
            "model": {
                "flow_model": {
                    "num_blocks": 6,
                    "max_channels": 64,
                }
            },
            "trainer": {"accumulate_grad_batches": 6},
        },
    )
    assert isinstance(joint_3c_binlite_05m_ema, DictConfig)
    experiment(joint_3c_binlite_05m_ema, name="morocco_moss_joint_3class_binlite_05m_ema")
