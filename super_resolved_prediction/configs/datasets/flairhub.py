"""FLAIRHUB configuration definitions."""

from hydra_zen import builds
from omegaconf import OmegaConf

from super_resolved_prediction.datamodules.flairhub import FLAIRHUBDataModule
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

# Every recipe predicts on the label grid: 512 px over the 102.4 m tile.
FLAIRHUB_TARGET_GSD = 0.2

FLAIRHUBLandCoverDataConfig = builds(
    FLAIRHUBDataModule,
    data_dir="${paths.data_dir}/FLAIRHUB",
    # The head classifies 128 channels on the 512 px grid: a micro-batch of 64 exceeds
    # the int32 index limit (2^31 elements) of reflect-padded convolutions.
    # Every recipe accumulates 16 micro-batches of 32 into an effective batch size of 512.
    batch_size=32,
    eval_batch_size=32,
    num_workers=8,
    pin_memory=True,
    # 32-frame budget: validation keeps 32 evenly spaced dates (matching the training temporal
    # shape); test keeps every date.
    train_frames=32,
    # Exact S2 pixel: 10 px cover the 102.4 m tile of the 512 px, 0.2 m labels.
    input_gsd=10.24,
    populate_full_signature=True,
)

# Levels at 5.12 and 10.24 m (twice the input grid, then the input grid): the 10 px input
# patches keep a 10 px bottleneck.
MOSSFlairhubNetConfig = builds(
    MOSS,
    input_dim=10,
    input_width=128,
    fine_width=128,
    fine_repetitions=2,
    utae_encoder_widths=[128],
    utae_decoder_widths=[128],
    fine_scale=2.0,
    populate_full_signature=True,
)

MOSSLiteFlairhubLandCoverModelConfig = builds(
    MOSSLiteLitModule,
    encoder=MOSSFlairhubNetConfig,
    seg_head="${head.head}",
    criterion="${loss.criterion}",
    optimizer="${optimizer}",
    scheduler="${scheduler}",
    # COSIA classes 15-18 load as the ignored -100 (FLAIR-HUB's 15-class protocol).
    num_classes=15,
    scheduler_monitor="val/miou",
    input_gsd="${data.input_gsd}",
    target_gsd=FLAIRHUB_TARGET_GSD,
    populate_full_signature=True,
)

FlairhubLandcoverMOSSLiteExperimentConfig = OmegaConf.create(
    {
        "defaults": [
            {"override /data": "flairhub_landcover"},
            {"override /model": "moss_lite_flairhub_landcover"},
            {"override /head": "direct"},
            {"override /loss": "cross_entropy"},
            {"override /callbacks": "default"},
            {"override /test_visualizer": "segmentation"},
            {"override /scheduler": "reduce_on_plateau"},
            {"override /warmup": "linear"},
        ],
        "tags": ["flairhub", "landcover", "moss_lite"],
        "optimized_metric": "val/miou_best",
        # At most 100 epochs; the plateau scheduler (patience 5) and early stopping
        # (patience 15, 1e-4 absolute) follow val/miou.
        "trainer": {"max_epochs": 100, "accumulate_grad_batches": 16},
        "callbacks": {"early_stopping": {"monitor": "val/miou", "min_delta": 1e-4}},
    }
)

# hydra-zen's metaclass builder overload does not model this composed config.
MOSSFlowFlairhubLandCoverModelConfig = builds(  # ty: ignore[no-matching-overload]
    MOSSFlowLitModule,
    encoder=MOSSFlairhubNetConfig,
    feature_head="${head.head}",
    flow_model=FlowUNetConfig,
    # The ignored COSIA classes load as -100.
    flow_head=segmentation_flow_head(15, -100),
    input_gsd="${data.input_gsd}",
    target_gsd=FLAIRHUB_TARGET_GSD,
    optimizer="${optimizer}",
    scheduler="${scheduler}",
    num_classes=15,
    validation_times=(0.1, 0.3, 0.5, 0.7, 0.9),
    sampling_steps=1,
    utae_learning_rate=1e-3,
    populate_full_signature=True,
)

FlairhubLandcoverMOSSFlowExperimentConfig = OmegaConf.create(
    {
        "defaults": [
            {"override /data": "flairhub_landcover"},
            {"override /model": "moss_flow_flairhub_landcover"},
            {"override /loss": None},
            {"override /kappa_scheduler": "cubic"},
            {"override /head": "direct"},
            {"override /scheduler": "flow_reduce_on_plateau"},
            {"override /warmup": "linear"},
            {"override /callbacks": "segmentation_flow_matching"},
            {"override /test_visualizer": "flow"},
        ],
        "tags": ["flairhub", "landcover", "moss_flow"],
        "wandb": {"group": "moss_flow"},
        "trainer": {
            "max_epochs": FLOW_MAX_EPOCHS,
            "log_every_n_steps": 10,
            "accumulate_grad_batches": 16,
        },
        # Checkpoint, stop, and reduce the LR on the sampled mIoU, as the PASTIS flow recipe.
        "optimized_metric": "val/refined_miou",
        "callbacks": {
            "model_checkpoint": {"monitor": "val/refined_miou", "mode": "max"},
            "early_stopping": {"monitor": "val/refined_miou", "mode": "max"},
        },
        "scheduler": {"mode": "max"},
        "model": {"scheduler_monitor": "val/refined_miou"},
        # The paper's test sampler: 10 corrector steps at strength 10, argmax at the last one.
        "test_sampling": {
            "sampling_steps": 10,
            "sampler": "corrector",
            "corrector_strength": 10.0,
            "argmax_last": True,
        },
    }
)

FlairhubLandcoverMOSSJointExperimentConfig = moss_joint_experiment(
    FlairhubLandcoverMOSSFlowExperimentConfig, "miou", "cross_entropy", "moss_joint"
)
# A FLAIR-HUB epoch is long (~300 optimizer steps): use a 20-epoch transition.
FlairhubLandcoverMOSSJointExperimentConfig.model.joint_lite = {"transition_epochs": 20.0}

FlairhubLandcoverMOSSJointEMAExperimentConfig = moss_joint_ema_experiment(
    FlairhubLandcoverMOSSJointExperimentConfig
)
