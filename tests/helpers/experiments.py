"""Small CPU fixtures and state capture shared by experiment and checkpoint tests."""

from copy import deepcopy
from datetime import date
from fractions import Fraction
from math import lcm
from pathlib import Path
from typing import cast

import lightning as L
import numpy as np
from hydra import compose, initialize
from hydra.core.config_store import ConfigStore
from lightning import Callback
from omegaconf import DictConfig, OmegaConf, open_dict

import super_resolved_prediction.configs.registry  # noqa: F401
from super_resolved_prediction.datasets.geosr import GEOSR_TASK_SPECS
from tests.helpers.flairhub import write_flairhub_fixture
from tests.helpers.geosr import write_packed_geosr_fixture
from tests.helpers.pastis import write_pastis_fixture

FDR_SEED = 42


def registered_experiments() -> list[str]:
    """Discover recipes from Hydra, including any nested experiment groups."""
    store = ConfigStore.instance()

    def recipes(group: str) -> list[str]:
        names = []
        for name in sorted(store.list(group)):
            if name.endswith(".yaml"):
                names.append(f"{group}/{name.removesuffix('.yaml')}".removeprefix("experiment/"))
            else:
                names.extend(recipes(f"{group}/{name}"))
        return names

    return recipes("experiment")


class FDRStateCallback(Callback):
    """Record model state around the single real optimizer step in an FDR run."""

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del trainer
        self.before = {
            name: parameter.detach().cpu().clone()
            for name, parameter in pl_module.named_parameters()
        }

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.global_step_before = pl_module.global_step
        self.optimizer_state_before = deepcopy(trainer.optimizers[0].state_dict())

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del trainer
        self.after = {
            name: parameter.detach().cpu().clone()
            for name, parameter in pl_module.named_parameters()
        }


def tiny_checkpoint_config(
    entrypoint: str,
    tmp_path: Path,
    *,
    max_epochs: int,
    recipe: str = "geosr_road_detection_moss_lite",
    overrides: tuple[str, ...] = (),
) -> DictConfig:
    """Compose one checkpointable CPU run with a single batch per epoch."""
    with initialize(version_base="1.3"):
        cfg = compose(config_name=entrypoint, overrides=[f"experiment={recipe}", *overrides])

    configure_fdr(cfg, recipe, tmp_path)
    with open_dict(cfg):
        cfg.trainer.max_epochs = max_epochs
        cfg.trainer.check_val_every_n_epoch = 1
        cfg.trainer.limit_train_batches = 1
        cfg.trainer.limit_val_batches = 1
        cfg.trainer.limit_test_batches = 1
        cfg.test = False
        if entrypoint == "eval":
            cfg.callbacks = None
    return cfg


def configure_fdr(cfg: DictConfig, recipe: str, tmp_path: Path) -> None:
    """Use local data and reduced CPU resources, preserving the recipe's task policy.

    Dataset adapters are selected by the composed datamodule target, never the recipe name.
    Model widths are reduced, but resolution and initialization stay as configured. FID and external logging/visualization are excluded from these offline runs.
    """
    with open_dict(cfg):
        cfg.task_name = "debug"  # Uses the entrypoints' offline FID policy.
        cfg.logger = None
        cfg.paths.output_dir = str(tmp_path / "run")
        cfg.paths.log_dir = str(tmp_path / "logs")
        cfg.trainer.default_root_dir = str(tmp_path / "run")
        cfg.run_name = f"fdr_{recipe}"
        cfg.trainer.enable_model_summary = False
        cfg.trainer.enable_progress_bar = False
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.precision = "32-true"
        cfg.data.batch_size = 1
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        for key in ("eval_batch_size", "test_batch_size"):
            if key in cfg.data:
                cfg.data[key] = 1
        cfg.test = True
        cfg.test_visualizer = None
        cfg.seed = FDR_SEED
        cfg.trainer.deterministic = True
        # CPU smoke runs stay eager; the compile tests opt in explicitly.
        cfg.model.compile = False
        if cfg.callbacks is None:
            cfg.callbacks = {}
        callbacks = cast(DictConfig, cfg.callbacks)
        with open_dict(callbacks):
            if "model_summary" in callbacks:
                callbacks.model_summary = None
            callbacks.fdr_state = {"_target_": "tests.helpers.experiments.FDRStateCallback"}
        _shrink_model(cfg)

        match cfg.data._target_:
            case "super_resolved_prediction.datamodules.flairhub.FLAIRHUBDataModule":
                cfg.data.data_dir = str(write_flairhub_fixture(tmp_path / "FLAIRHUB"))
                cfg.data.split_column = None
                cfg.data.domain_years = {"D004": ["2021"]}
            case "super_resolved_prediction.datamodules.pastisr1m.PASTISR1mDataModule":
                cfg.data.data_dir = str(write_pastis_fixture(tmp_path / "PASTIS-1m"))
                cfg.data.train_folds = (1,)
                cfg.data.val_folds = (4,)
                cfg.data.test_folds = (5,)
            case "super_resolved_prediction.datamodules.geosr.GeoSRDataModule":
                cfg.data.data_dir = str(_geosr_root(tmp_path, cfg))
            case _:
                raise AssertionError(
                    f"No CPU dataset fixture for {cfg.data._target_} (experiment={recipe}); "
                    "add a dataset adapter in tests/helpers/experiments.py"
                )


def _shrink_model(cfg: DictConfig) -> None:
    """Keep the recipe's model policy while making its one-batch smoke inexpensive."""
    for width in ("input_width", "fine_width"):
        if width in cfg.model.encoder:
            cfg.model.encoder[width] = 8
    cfg.model.encoder.utae_encoder_widths = [8] * len(cfg.model.encoder.utae_encoder_widths)
    cfg.model.encoder.utae_decoder_widths = [8] * len(cfg.model.encoder.utae_decoder_widths)
    cfg.model.encoder.n_head = 2
    cfg.model.encoder.d_model = 8
    cfg.model.encoder.d_k = 2
    cfg.head.head.feature_dim = 8
    # Shrink refinement widths, preserving each list's length (stage/conv counts).
    if "last_refine_hidden_dim" in cfg.head.head and list(cfg.head.head.last_refine_hidden_dim):
        cfg.head.head.last_refine_hidden_dim = [8] * len(cfg.head.head.last_refine_hidden_dim)
    if "flow_model" in cfg.model:
        cfg.model.flow_model.base = 8
        cfg.model.flow_model.num_blocks = 2
        cfg.model.sampling_steps = 1


def _geosr_root(tmp_path: Path, cfg: DictConfig) -> Path:
    """Create packed samples on the recipe's exact grids.

    The S2 side is the smallest one (at least 16 px, for the U-TAE levels) whose label grid (the
    task's label GSD) and prediction grid (``target_gsd``) are integral and even, as on the real
    input footprint.
    """
    dataset_name = cfg.data.dataset_name
    targets: dict[str, np.ndarray] = {
        "geosr_chesapeake_rsc": np.array([[1, 2], [3, 4]], dtype=np.uint8),
        "geosr_road_detection": np.array([[0, 1], [1, 0]], dtype=np.uint8),
        "geosr_us_buildings": np.array([[0, 1], [1, 0]], dtype=np.uint8),
        "geosr_vermont_lc": np.array([[0, 1], [8, 2]], dtype=np.uint8),
    }
    root = tmp_path / dataset_name
    input_gsd = Fraction(str(cfg.data.input_gsd)).limit_denominator(1000)
    label_gsd = GEOSR_TASK_SPECS[dataset_name.removeprefix("geosr_")].target_gsd
    target_gsd = OmegaConf.select(cfg, "model.target_gsd")
    ratios = [input_gsd / Fraction(str(gsd)) for gsd in (label_gsd, target_gsd) if gsd]
    side = lcm(*(ratio.denominator for ratio in ratios))
    while side < 16 or any(side * ratio % 2 for ratio in ratios):
        side *= 2
    frames = np.full((2, 10, side, side), 1_000, dtype=np.float32)
    size = int(side * ratios[0])
    labels = targets[dataset_name]
    target = np.kron(labels, np.ones((size // 2, size // 2), dtype=labels.dtype))
    samples = [(frames, [date(2020, 1, 1), date(2020, 2, 1)], target)]
    for split in ("train", "val", "test"):
        staging = root / f"_{split}"
        write_packed_geosr_fixture(staging, "sample.parquet", samples, crs="EPSG:4326")
        (staging / "train").rename(root / split)
    return root
