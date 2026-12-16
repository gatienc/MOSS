"""Centralized logging configuration via dictConfig.

Uses a logging Filter for rank-zero gating in multi-GPU setups — no custom LoggerAdapter or
decorator needed.
"""

import logging
import logging.config
import sys


class _RankZeroFilter(logging.Filter):
    """Only passes records on global rank 0 (or when rank is not yet set).

    Lightning's DDP/fork sets ``lightning_utilities.core.rank_zero.rank_zero_only.rank``
    before training begins. Until then, all logs pass through.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            from lightning_utilities.core.rank_zero import rank_zero_only
        except ImportError:
            return True
        rank = getattr(rank_zero_only, "rank", None)
        return rank is None or rank == 0


def setup_logging(level: str = "INFO") -> None:
    """Configure Python logging via dictConfig.

    Applies a clean, minimal configuration:
    - StreamHandler to stderr with a simple format
    - Rank-zero filter so only one process logs in multi-GPU
    - Noisy third-party loggers (Lightning, PIL, hydra, ...) are quieted

    :param level: The root logging level (e.g. ``"INFO"``, ``"DEBUG"``).
    """
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "simple": {
                    "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    "datefmt": "%H:%M:%S",
                },
            },
            "filters": {
                "rank_zero": {
                    "()": "super_resolved_prediction.utils.logging.pylogger._RankZeroFilter",
                },
            },
            "handlers": {
                "stderr": {
                    "class": "logging.StreamHandler",
                    "level": "DEBUG",
                    "formatter": "simple",
                    "filters": ["rank_zero"],
                    "stream": sys.stderr,
                },
            },
            "root": {
                "level": level,
                "handlers": ["stderr"],
            },
            "loggers": {
                "lightning": {"level": "WARNING"},
                "lightning.pytorch": {"level": "WARNING"},
                "PIL": {"level": "WARNING"},
                "hydra": {"level": "WARNING"},
                "botocore": {"level": "WARNING"},
                "urllib3": {"level": "WARNING"},
                "fsspec": {"level": "WARNING"},
                "wandb.sdk.internal.sender": {"level": "WARNING"},
            },
        }
    )
