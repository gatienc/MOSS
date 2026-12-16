import logging

from hydra_zen import instantiate
from lightning import Callback
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

log = logging.getLogger(__name__)


def instantiate_callbacks(callbacks_cfg: DictConfig) -> list[Callback]:
    """Instantiates callbacks from config.

    :param callbacks_cfg: A DictConfig object containing callback configurations.
    :return: A list of instantiated callbacks.
    """
    callbacks: list[Callback] = []

    if not callbacks_cfg:
        log.info("No callback configs found! Skipping..")
        return callbacks

    if not isinstance(callbacks_cfg, DictConfig):
        raise TypeError("Callbacks config must be a DictConfig!")

    for _, cb_conf in callbacks_cfg.items():
        if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:
            log.info(f"Instantiating callback <{cb_conf._target_}>")
            callbacks.append(instantiate(cb_conf))

    return callbacks


def instantiate_loggers(logger_cfg: DictConfig) -> list[Logger]:
    """Instantiate one logger config or an ordered mapping of logger configs.

    :param logger_cfg: A DictConfig containing either a logger ``_target_`` or named logger
        configs.
    :return: Instantiated loggers in configuration order, or an empty list.
    """
    if not logger_cfg:
        log.info("No logger config found! Skipping...")
        return []

    if not isinstance(logger_cfg, DictConfig):
        raise TypeError("Logger config must be a DictConfig!")

    logger_configs = [logger_cfg] if "_target_" in logger_cfg else list(logger_cfg.values())
    if not all(
        isinstance(config, DictConfig) and "_target_" in config for config in logger_configs
    ):
        raise ValueError(
            "Logger config must contain a '_target_' field or be a mapping of named logger configs."
        )

    loggers: list[Logger] = []
    for config in logger_configs:
        log.info(f"Instantiating logger <{config._target_}>")
        instantiated = instantiate(config)
        if instantiated is not None:
            loggers.append(instantiated)
    return loggers
