"""Path configuration definition."""

from hydra_zen import make_config

PathsConfig = make_config(
    root_dir=".",
    data_dir="${paths.root_dir}/data",
    log_dir="${paths.root_dir}/logs",
    output_dir="${paths.log_dir}/${task_name}/runs/${run_id}",
)
