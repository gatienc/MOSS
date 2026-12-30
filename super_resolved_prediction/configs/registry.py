"""Hydra-zen ZenStore registration.

Import this module before composing Hydra configs so its registrations are added to the Hydra
ConfigStore. Config definitions and top-level selections live in
:mod:`super_resolved_prediction.configs` and its submodules.
"""

from importlib import import_module
from importlib.util import find_spec

from hydra_zen import ZenStore

from .callbacks import DefaultCallbacksConfig, EMACallbackConfig
from .datasets.flairhub import (
    FLAIRHUBLandCoverDataConfig,
    FlairhubLandcoverMOSSFlowExperimentConfig,
    FlairhubLandcoverMOSSJointEMAExperimentConfig,
    FlairhubLandcoverMOSSJointExperimentConfig,
    FlairhubLandcoverMOSSLiteExperimentConfig,
    MOSSFlowFlairhubLandCoverModelConfig,
    MOSSLiteFlairhubLandCoverModelConfig,
)
from .datasets.geosr import register_geosr
from .datasets.morocco import register_morocco
from .datasets.pastis import (
    MOSSFlowPastisModelConfig,
    MOSSLitePastisModelConfig,
    PASTISDataConfig,
    PastisMOSSFlowExperimentConfig,
    PastisMOSSJointEMAExperimentConfig,
    PastisMOSSJointExperimentConfig,
    PastisMOSSLiteExperimentConfig,
)
from .debug import DebugFDRConfig
from .eval import EvalConfig
from .flow_matching.training import (
    CubicKappaSchedulerConfig,
    FlowMatchingCallbacksConfig,
    FlowReduceLROnPlateauSchedulerConfig,
    JointLiteTrainingConfig,
    LinearWarmupConfig,
    MOSSJointCallbacksConfig,
)
from .heads import DirectHeadConfig
from .logger import ExtrasConfig, JsonlLoggerConfig, WandbJsonlLoggerConfig, WandbLoggerConfig
from .losses import (
    BinaryCrossEntropyLossConfig,
    CrossEntropyLossConfig,
    SegmentationKLLossConfig,
)
from .optimization import (
    CosineAnnealingSchedulerConfig,
    MuonOptimizerConfig,
    ReduceLROnPlateauSchedulerConfig,
)
from .paths import PathsConfig
from .slurm import register_submitit_launcher
from .train import TrainConfig
from .trainers import (
    CPUTrainerConfig,
    DDPTrainerConfig,
    DefaultTrainerConfig,
    GPUTrainerConfig,
)
from .visualizers import (
    FlowTestVisualizerConfig,
    SegmentationTestVisualizerConfig,
)

## ZenStore Registration

store = ZenStore()
if find_spec("hydra_plugins") is not None and find_spec("hydra_plugins.hydra_submitit_launcher"):
    register_submitit_launcher(store)

# Data configs
store(FLAIRHUBLandCoverDataConfig, name="flairhub_landcover", group="data")
store(PASTISDataConfig, name="pastis", group="data")

# Model configs
store(MOSSLiteFlairhubLandCoverModelConfig, name="moss_lite_flairhub_landcover", group="model")
store(
    MOSSFlowFlairhubLandCoverModelConfig,
    name="moss_flow_flairhub_landcover",
    group="model",
)
store(MOSSLitePastisModelConfig, name="moss_lite_pastis", group="model")
store(
    MOSSFlowPastisModelConfig,
    name="moss_flow_pastis",
    group="model",
)

# Head configs
store(DirectHeadConfig, name="direct", group="head")

# Loss configs
store(CrossEntropyLossConfig, name="cross_entropy", group="loss")
store(SegmentationKLLossConfig, name="segmentation_kl", group="loss")
store(BinaryCrossEntropyLossConfig, name="binary_cross_entropy", group="loss")

# Trainer configs
store(DefaultTrainerConfig, name="default", group="trainer")
store(CPUTrainerConfig, name="cpu", group="trainer")
store(GPUTrainerConfig, name="gpu", group="trainer")
store(DDPTrainerConfig, name="ddp", group="trainer")

# Test visualizer configs
store(SegmentationTestVisualizerConfig, name="segmentation", group="test_visualizer")
store(FlowTestVisualizerConfig, name="flow", group="test_visualizer")

# Callback configs
store(DefaultCallbacksConfig, name="default", group="callbacks")
store(FlowMatchingCallbacksConfig, name="segmentation_flow_matching", group="callbacks")
store(MOSSJointCallbacksConfig, name="moss_joint", group="callbacks")
store(EMACallbackConfig, name="default", group="callbacks/ema")

# Logger configs
store(WandbLoggerConfig, name="wandb", group="logger")
store(JsonlLoggerConfig, name="jsonl", group="logger")
store(WandbJsonlLoggerConfig, name="wandb_jsonl", group="logger")

# Optimizer configs
store(MuonOptimizerConfig, name="muon", group="optimizer")

# Scheduler configs
store(ReduceLROnPlateauSchedulerConfig, name="reduce_on_plateau", group="scheduler")
store(CosineAnnealingSchedulerConfig, name="cosine", group="scheduler")
store(
    FlowReduceLROnPlateauSchedulerConfig,
    name="flow_reduce_on_plateau",
    group="scheduler",
)
store(LinearWarmupConfig, name="linear", group="warmup", package="model.warmup")
store(JointLiteTrainingConfig, name="default", group="joint_lite", package="model.joint_lite")

# Flow collaborators are packaged directly into the opt-in flow model.
store(
    CubicKappaSchedulerConfig,
    name="cubic",
    group="kappa_scheduler",
    package="model.kappa_scheduler",
)

# Paths
store(PathsConfig, name="default", group="paths")

# Extras
store(ExtrasConfig, name="default", group="extras")

# Debug configs (global package: they override trainer/logger/etc. at the root)
store(DebugFDRConfig, name="fdr", group="debug", package="_global_")

# Runnable research recipes. Dataset modules own the definitions; this file only exposes them to Hydra.
store(
    FlairhubLandcoverMOSSLiteExperimentConfig,
    name="flairhub_landcover_moss_lite",
    group="experiment",
    package="_global_",
)
store(
    FlairhubLandcoverMOSSFlowExperimentConfig,
    name="flairhub_landcover_moss_flow",
    group="experiment",
    package="_global_",
)
store(
    FlairhubLandcoverMOSSJointExperimentConfig,
    name="flairhub_landcover_moss_joint",
    group="experiment",
    package="_global_",
)
store(
    FlairhubLandcoverMOSSJointEMAExperimentConfig,
    name="flairhub_landcover_moss_joint_ema",
    group="experiment",
    package="_global_",
)
store(
    PastisMOSSLiteExperimentConfig,
    name="pastis_moss_lite",
    group="experiment",
    package="_global_",
)
store(
    PastisMOSSFlowExperimentConfig,
    name="pastis_moss_flow",
    group="experiment",
    package="_global_",
)
store(
    PastisMOSSJointExperimentConfig,
    name="pastis_moss_joint",
    group="experiment",
    package="_global_",
)
store(
    PastisMOSSJointEMAExperimentConfig,
    name="pastis_moss_joint_ema",
    group="experiment",
    package="_global_",
)

register_geosr(store)
register_morocco(store)

# Main configs
store(TrainConfig, name="train")
store(EvalConfig, name="eval")

# Optional gitignored site-specific cluster presets (not shipped in the public repo).
if find_spec("super_resolved_prediction.configs.local_clusters") is not None:
    import_module("super_resolved_prediction.configs.local_clusters").register_local_clusters(
        store
    )

store.add_to_hydra_store()
