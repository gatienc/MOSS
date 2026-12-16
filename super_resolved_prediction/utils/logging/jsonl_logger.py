"""A local JSONL Lightning logger for structured experiment records."""

import json
import os
from argparse import Namespace
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch.loggers import Logger
from lightning_utilities.core.rank_zero import rank_zero_only


class JsonlLogger(Logger):
    """Append metrics and run metadata to one JSON object per line.

    The file lives directly in ``save_dir`` and is intentionally append-only, so a resumed run
    configured with the same output directory retains its full history.
    """

    def __init__(
        self,
        save_dir: str | Path,
        name: str | None = None,
        run_id: str | None = None,
        filename: str = "run.jsonl",
    ) -> None:
        super().__init__()
        self._save_dir = Path(save_dir)
        self._save_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._save_dir / filename
        self._name = name
        self._run_id = run_id
        self._resumed = self._path.exists() and self._path.stat().st_size > 0
        self._hyperparameters_logged = False

    @property
    def name(self) -> str | None:
        """Return the configured run name."""
        return self._name

    @property
    def version(self) -> str:
        """Return the stable JSONL filename as the logger version."""
        return self._path.name

    @property
    def save_dir(self) -> str:
        """Return the directory containing the run record."""
        return str(self._save_dir)

    @property
    def log_dir(self) -> str:
        """Return the directory containing the run record."""
        return str(self._save_dir)

    @property
    def path(self) -> Path:
        """Return the JSONL run-record path."""
        return self._path

    def _append(self, event: str, **payload: Any) -> None:
        record = {"t": datetime.now(UTC).isoformat(), "e": event, **payload}
        with self._path.open("a", encoding="utf-8") as file:
            json.dump(record, file, default=self._json_default, sort_keys=True)
            file.write("\n")
            file.flush()

    @classmethod
    def _json_default(cls, value: Any) -> Any:
        """Convert values crossing the logger boundary into JSON-compatible values."""
        if isinstance(value, torch.Tensor):
            return value.item() if value.ndim == 0 else value.tolist()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Namespace):
            return vars(value)
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, Sequence) and not isinstance(value, str):
            return list(value)
        raise TypeError(f"Cannot serialize {type(value).__name__} to the JSONL run record")

    @rank_zero_only
    def log_hyperparams(
        self, params: dict[str, Any] | Namespace, *args: Any, **kwargs: Any
    ) -> None:
        """Write the initial metadata record once, or a resume lifecycle record thereafter."""
        if self._hyperparameters_logged:
            return
        self._hyperparameters_logged = True
        if self._resumed:
            self._append("status", status="resumed")
            return
        self._append(
            "metadata",
            run_name=self.name,
            run_id=self._run_id,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            event_schema={
                "t": "UTC ISO-8601 timestamp",
                "e": "event name",
                "s": "Lightning step (metrics only)",
                "m": "metric name-to-value mapping (metrics only)",
            },
            hyperparameters=params,
        )
        self._append("status", status="running")

    @rank_zero_only
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Write one Lightning metric event."""
        self._append("metrics", s=step, m=metrics)

    @rank_zero_only
    def log_summary(self, summary: dict[str, Any]) -> None:
        """Write a named summary payload such as model statistics or final metrics."""
        self._append("summary", summary=summary)

    @rank_zero_only
    def log_media(self, key: str, paths: list[Path]) -> None:
        """Write local paths for visualization media uploaded to W&B."""
        self._append(
            "media",
            key=key,
            paths=[str(path.relative_to(self._save_dir)) for path in paths],
        )

    @rank_zero_only
    def log_status(self, status: str) -> None:
        """Write a lifecycle status event."""
        self._append("status", status=status)

    @rank_zero_only
    def finalize(self, status: str) -> None:
        """Write Lightning's phase-completion status."""
        self.log_status(status)
