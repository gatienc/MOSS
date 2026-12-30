"""Logger configuration definitions."""

from hydra_zen import builds, make_config
from lightning.pytorch.loggers import WandbLogger

from super_resolved_prediction.utils.logging.jsonl_logger import JsonlLogger

## Logger Configs

WandbLoggerConfig = builds(
    WandbLogger,
    project="Morocco-trees",
    name="${run_name}",
    save_dir="${paths.root_dir}",
    offline="${wandb.offline}",
    # ``mode`` is passed through to wandb.init() (e.g. "offline" without setting Lightning's
    # ``offline`` flag, which rejects model-artifact logging).
    mode="${wandb.mode}",
    id="${run_id}",
    resume="allow",
    log_model=True,
    group="${wandb.group}",
    tags=None,
    populate_full_signature=True,
)

JsonlLoggerConfig = builds(
    JsonlLogger,
    save_dir="${paths.output_dir}",
    name="${run_name}",
    run_id="${run_id}",
    populate_full_signature=True,
)

WandbJsonlLoggerConfig = make_config(wandb=WandbLoggerConfig, jsonl=JsonlLoggerConfig)


## Extras Config

ExtrasConfig = make_config(
    ignore_warnings=False,
    enforce_tags=True,
    print_config=True,
)
