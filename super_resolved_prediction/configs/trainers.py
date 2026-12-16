"""Trainer configuration definitions."""

from hydra_zen import builds, make_config
from lightning.pytorch import Trainer

## Trainer Configs

DefaultTrainerConfig = builds(
    Trainer,
    default_root_dir="${paths.output_dir}",
    min_epochs=1,
    max_epochs=300,
    # Terminal redraws are captured verbatim by W&B in ``output.log``. Keep batch-run text logs
    # compact; set ``trainer.enable_progress_bar=true`` for an interactive progress display.
    enable_progress_bar=False,
    devices=1,
    deterministic=False,
    precision="bf16-mixed",
    populate_full_signature=True,
)

CPUTrainerConfig = make_config(
    accelerator="cpu",
    precision="32-true",
    bases=(DefaultTrainerConfig,),
)

GPUTrainerConfig = make_config(
    accelerator="gpu",
    bases=(DefaultTrainerConfig,),
)

DDPTrainerConfig = make_config(
    accelerator="gpu",
    devices=4,
    strategy="ddp",
    sync_batchnorm=True,
    bases=(DefaultTrainerConfig,),
)
