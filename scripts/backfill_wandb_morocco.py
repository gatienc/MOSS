"""Backfill local Morocco ``run.jsonl`` + ``eval_*.json`` + ``test_viz`` runs into W&B.

Usage::

    uv run python -m scripts.backfill_wandb_morocco --project Morocco-trees
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import wandb


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in data.items():
        full = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(val, dict):
            out.update(_flatten_dict(val, full))
        elif isinstance(val, (int, float, str, bool)) or val is None:
            out[full] = val
    return out


def _infer_group(hp: dict[str, Any], tags: list[str]) -> str:
    if "moss_joint" in tags:
        return "moss_joint"
    if "moss_flow" in tags:
        return "moss_flow"
    if "moss_lite" in tags:
        return "supervised"
    return str(hp.get("wandb", {}).get("group", "morocco"))


def backfill_run(run_dir: Path, *, project: str, dry_run: bool = False) -> bool:
    """Replay one Morocco run directory's JSONL history, eval JSONs, and test_viz PNGs to W&B."""
    jsonl_path = run_dir / "run.jsonl"
    if not jsonl_path.exists():
        return False
    lines = [json.loads(ln) for ln in jsonl_path.read_text().splitlines() if ln.strip()]
    if not lines:
        return False
    meta = lines[0]
    hp = meta.get("hyperparameters", {})
    if "morocco" not in str(hp.get("data", {}).get("dataset_name", "")).lower():
        return False

    run_id = str(meta.get("run_id") or run_dir.name)
    run_name = str(meta.get("run_name") or run_dir.name)
    tags = [str(t) for t in hp.get("tags", ["morocco"])]
    if "backfilled" not in tags:
        tags.append("backfilled")
    group = _infer_group(hp, tags)

    # Merge metric events sharing the same step s so W&B receives monotonic step logs.
    by_step: dict[int, dict[str, Any]] = defaultdict(dict)
    for rec in lines[1:]:
        if rec.get("e") != "metrics":
            continue
        step = int(rec.get("s", 0))
        by_step[step].update(rec.get("m", {}))

    eval_paths = sorted(run_dir.glob("eval_*.json"))
    viz_paths = sorted((run_dir / "test_viz").glob("*.png")) if (run_dir / "test_viz").exists() else []

    if dry_run:
        print(
            f"[dry-run] {run_id} ({run_name}) | steps={len(by_step)} "
            f"evals={len(eval_paths)} viz={len(viz_paths)}"
        )
        return True

    run = wandb.init(
        project=project,
        id=run_id,
        name=run_name,
        group=group,
        tags=tags,
        config=hp,
        resume="allow",
        reinit="finish_previous",
    )
    for step in sorted(by_step):
        run.log(by_step[step], step=step)

    if viz_paths:
        run.log(
            {f"test_viz/{p.stem}": wandb.Image(str(p)) for p in viz_paths},
            step=(max(by_step) + 1) if by_step else 0,
        )

    for ev_path in eval_paths:
        ev_data = json.loads(ev_path.read_text())
        prefix = ev_path.stem.removeprefix("eval_")
        for k, v in _flatten_dict(ev_data, prefix=f"eval/{prefix}").items():
            run.summary[k] = v

    url = run.url
    run.finish()
    print(f"Synced {run_id} ({run_name}) -> {url}", flush=True)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("logs/train/runs"))
    parser.add_argument("--project", type=str, default="Morocco-trees")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    run_dirs = sorted(d for d in args.runs_dir.iterdir() if d.is_dir())
    synced = 0
    for d in run_dirs:
        if backfill_run(d, project=args.project, dry_run=args.dry_run):
            synced += 1
    print(f"Done: {synced} Morocco runs processed for project={args.project!r}.")


if __name__ == "__main__":
    main()
