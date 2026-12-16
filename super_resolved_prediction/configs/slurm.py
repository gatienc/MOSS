"""Generic Hydra Submitit launcher configurations.

All standard SLURM options come from ``SlurmQueueConf`` and can be overridden directly via
``hydra.launcher.*`` (e.g. ``hydra.launcher.partition=...``, ``hydra.launcher.account=...``,
``hydra.launcher.gpus_per_node=1``, ``hydra.launcher.timeout_min=1200``). Site-specific
presets can live in a gitignored ``super_resolved_prediction/configs/local_clusters.py``
exposing ``register_local_clusters(store)``.
"""

from hydra_zen import ZenStore
from omegaconf import OmegaConf


def register_submitit_launcher(store: ZenStore) -> None:
    """Register the generic ``cluster=slurm`` Submitit preset."""
    from hydra_plugins.hydra_submitit_launcher.config import SlurmQueueConf

    slurm_launcher = SlurmQueueConf(
        name="${run_name}",
        signal_delay_s=300,
        # Hydra resolves interpolations at runtime.
        max_num_timeout="${submitit.max_num_timeout}",  # ty: ignore[invalid-argument-type]
    )
    store(slurm_launcher, name="slurm", group="hydra/launcher")
    store(
        OmegaConf.create({"defaults": [{"override /hydra/launcher": "slurm"}]}),
        name="slurm",
        group="cluster",
        package="_global_",
    )
