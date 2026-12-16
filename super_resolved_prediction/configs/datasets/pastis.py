"""PASTIS-1m configuration definitions."""

from hydra_zen import builds
from omegaconf import OmegaConf

from super_resolved_prediction.datamodules.pastisr1m import PASTISR1mDataModule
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

PASTISDataConfig = builds(
    PASTISR1mDataModule,
    data_dir="${paths.data_dir}/PASTIS-1m",
    train_folds=(1, 2, 3),
    val_folds=(4,),
    test_folds=(5,),
    # Effective optimizer batch size of 16. If 16 does not fit in GPU memory, lower
    # ``data.batch_size`` and raise ``trainer.accumulate_grad_batches`` so their product stays 16.
    batch_size=16,
    eval_batch_size=8,
    test_batch_size=8,
    num_workers=8,
    pin_memory=True,
    # Validation keeps 16 evenly spaced dates, the training temporal shape; test keeps every
    # date.
    train_frames=16,
    populate_full_signature=True,
)

# Levels at 5, 10, 20 and 40 m: the 128 px input tiles keep a 32 px bottleneck at 40 m.
MOSSPastisNetConfig = builds(
    MOSS,
    input_dim=10,
    input_width=64,
    fine_width=64,
    utae_encoder_widths=[64, 64, 64],
    utae_decoder_widths=[32, 32, 32],
    fine_scale=2.0,
    populate_full_signature=True,
)

# MOSS-Lite and MOSS-Flow predict on the 1 m label grid.
MOSSLitePastisModelConfig = builds(
    MOSSLiteLitModule,
    encoder=MOSSPastisNetConfig,
    seg_head="${head.head}",
    criterion="${loss.criterion}",
    optimizer="${optimizer}",
    scheduler="${scheduler}",
    num_classes=20,
    ignore_index=19,
    input_gsd="${data.input_gsd}",
    target_gsd=1.0,
    scheduler_monitor="val/miou",
    populate_full_signature=True,
)


MOSSFlowPastisModelConfig = builds(  # ty: ignore[no-matching-overload]
    MOSSFlowLitModule,
    encoder=MOSSPastisNetConfig,
    feature_head="${head.head}",
    flow_model=FlowUNetConfig,
    flow_head=segmentation_flow_head(19, 19),
    input_gsd="${data.input_gsd}",
    target_gsd=1.0,
    optimizer="${optimizer}",
    scheduler="${scheduler}",
    num_classes=20,
    validation_times=(0.1, 0.3, 0.5, 0.7, 0.9),
    sampling_steps=1,
    utae_learning_rate=1e-3,
    populate_full_signature=True,
)


PastisMOSSLiteExperimentConfig = OmegaConf.create(
    {
        "defaults": [
            {"override /data": "pastis"},
            {"override /model": "moss_lite_pastis"},
            {"override /head": "direct"},
            {"override /loss": "cross_entropy"},
            {"override /callbacks": "default"},
            {"override /test_visualizer": "segmentation"},
            {"override /scheduler": "reduce_on_plateau"},
            {"override /warmup": "linear"},
        ],
        "tags": ["pastis", "segmentation", "moss_lite"],
        "optimized_metric": "val/miou_best",
        # At most 100 epochs; the plateau scheduler (patience 5) and early stopping
        # (patience 15, 1e-4 absolute) follow val/miou.
        "trainer": {"max_epochs": 100},
        "callbacks": {"early_stopping": {"monitor": "val/miou", "min_delta": 1e-4}},
    }
)


PastisMOSSFlowExperimentConfig = OmegaConf.create(
    {
        "defaults": [
            {"override /data": "pastis"},
            {"override /model": "moss_flow_pastis"},
            {"override /loss": None},
            {"override /kappa_scheduler": "cubic"},
            {"override /head": "direct"},
            {"override /scheduler": "flow_reduce_on_plateau"},
            {"override /warmup": "linear"},
            {"override /callbacks": "segmentation_flow_matching"},
            {"override /test_visualizer": "flow"},
        ],
        "tags": ["pastis", "moss_flow"],
        "wandb": {"group": "moss_flow"},
        "trainer": {"max_epochs": FLOW_MAX_EPOCHS, "log_every_n_steps": 10},
        # Checkpoint, stop, and reduce the LR on the sampled mIoU: the flow loss keeps
        # decreasing long after it peaks. An improvement counts from 0.2 points.
        "optimized_metric": "val/refined_miou",
        "callbacks": {
            "model_checkpoint": {"monitor": "val/refined_miou", "mode": "max"},
            "early_stopping": {
                "monitor": "val/refined_miou",
                "mode": "max",
                "min_delta": 2e-3,
            },
        },
        "scheduler": {"mode": "max", "threshold": 2e-3, "threshold_mode": "abs"},
        "model": {"scheduler_monitor": "val/refined_miou"},
        # The paper's test sampler: 16 corrector steps at strength 10, argmax at the last one.
        "test_sampling": {
            "sampling_steps": 16,
            "sampler": "corrector",
            "corrector_strength": 10.0,
            "argmax_last": True,
        },
    }
)

PastisMOSSJointExperimentConfig = moss_joint_experiment(
    PastisMOSSFlowExperimentConfig, "miou", "cross_entropy", "moss_joint"
)
PastisMOSSJointEMAExperimentConfig = moss_joint_ema_experiment(PastisMOSSJointExperimentConfig)
