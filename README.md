# MOSS: Generative Super-Resolved Semantic Segmentation from Satellite Image Time Series

[![Website](https://img.shields.io/badge/Website-MOSS-56a559?style=flat-square)](https://gatien.chenu.me/moss/)
[![Paper](https://img.shields.io/badge/Paper-arXiv:2612.24898-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.24898)
[![Hugging Face](https://img.shields.io/badge/Models%20%26%20Data-Hugging%20Face-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/collections/gatienc/moss)
[![License](https://img.shields.io/badge/License-DBE%201.0-5296e6?style=flat-square)](LICENSE)
<br>
[![Python](https://img.shields.io/badge/Python-3.12+-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12+-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.6+-792ee5?style=flat-square&logo=lightning&logoColor=white)](https://lightning.ai/)
[![hydra-zen](https://img.shields.io/badge/Config-hydra--zen-89b8cd?style=flat-square)](https://mit-ll-responsible-ai.github.io/hydra-zen/)
[![uv](https://img.shields.io/badge/uv-managed-de5fe9?style=flat-square&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)

Official implementation of **MOSS** for direct super-resolved semantic segmentation from 10 m Sentinel-2 L2A time series to arbitraty finer label grids (without intermediate RGB super-resolution).

<p align="center">
  <img src="docs/assets/moss_overview.png" alt="MOSS overview: 10 m Sentinel-2 time series to 1 m land-cover predictions with MOSS-Lite and MOSS-Flow on ChesapeakeRSC" width="100%" />
</p>

Explore interactive predictions, sampling trajectories, and side-by-side comparisons on the **[project website & interactive viewer](https://gatien.chenu.me/moss/)**, read the [paper on arXiv](https://arxiv.org/abs/2612.24898), or download datasets and trained per-dataset checkpoints from the [MOSS Hugging Face collection](https://huggingface.co/collections/gatienc/moss) (checkpoints: [`gatienc/MOSS`](https://huggingface.co/gatienc/MOSS)).

---

## Installation

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/):

```bash
# Default (CUDA wheel from PyPI)
uv sync

# Optional extras / dependency groups
uv sync --extra cuda --group slurm   # NVIDIA GPU + Hydra Submitit SLURM launcher
uv sync --extra rocm --group slurm   # AMD ROCm GPU + Hydra Submitit SLURM launcher
uv sync --group dev                  # ruff, ty, pytest, pre-commit
```

---

## Quick Start

Every training and evaluation run starts from a registered Hydra `experiment` recipe:

```bash
# Train MOSS-Lite on PASTIS-1m (default experiment; add logger=jsonl to run without W&B)
uv run train logger=jsonl

# CPU smoke run (fast_dev_run, eager, no logger)
uv run train experiment=pastis_moss_lite debug=fdr

# Train MOSS-Flow or MOSS-Joint (+ EMA)
uv run train experiment=geosr_us_buildings_moss_flow
uv run train experiment=pastis_moss_joint
uv run train experiment=flairhub_landcover_moss_joint_ema

# Download a trained MOSS-Flow checkpoint from Hugging Face and evaluate
# (released MOSS-Flow_*.ckpt checkpoints were trained with *_moss_joint;
#  samplings=16 runs 16 independent test draws for mean/std — use samplings=1 for a single run)
uvx --from huggingface-hub hf download gatienc/MOSS MOSS-Flow_PASTIS-1m.ckpt --local-dir checkpoints
uv run eval experiment=pastis_moss_joint ckpt_path=checkpoints/MOSS-Flow_PASTIS-1m.ckpt seed=0 samplings=16 logger=jsonl
```

### Common Hydra overrides

- **Logging**: defaults to `logger=wandb_jsonl` (W&B + local `${paths.output_dir}/run.jsonl`). Use `logger=jsonl` to log locally without W&B, or `WANDB_MODE=offline` for offline W&B runs.
- **Trainer / hardware**: `trainer=gpu`, `trainer=ddp` (defaults to 4 GPUs; set `trainer.devices=<N>`), `trainer=cpu`, `trainer.max_epochs=10`, `trainer.enable_progress_bar=true`, `data.batch_size=16`.
- **Spatial registration ablation**: `model.encoder.registration=projected` (learned Lucas–Kanade) or `model.encoder.registration=gauss_newton` (default: `none`).
- **Flow test sampling overrides** (in `eval`): `+model_overrides.sampling_steps=10 +model_overrides.sampler=corrector +model_overrides.corrector_strength=10.0`.
- **SLURM (Hydra Submitit)**: install `--group slurm` and pass `-m cluster=slurm` with standard `SlurmQueueConf` overrides (`hydra.launcher.*`), plus `--no-requeue` to disable timeout requeueing:
  ```bash
  uv run --group slurm train -m cluster=slurm experiment=pastis_moss_lite \
    hydra.launcher.partition=gpu hydra.launcher.account=myacct \
    hydra.launcher.gpus_per_node=1 hydra.launcher.timeout_min=1200
  ```
  Site-specific cluster presets can be placed in a gitignored `super_resolved_prediction/configs/local_clusters.py` defining `register_local_clusters(store)` (auto-loaded if present).

---

## Experiment Catalog

All 6 Sentinel-2 benchmarks expose the same four recipes: `*_moss_lite`, `*_moss_flow`, `*_moss_joint`, and `*_moss_joint_ema`.

| Dataset | Prefix | MOSS-Lite | MOSS-Flow | MOSS-Joint (+ EMA) |
| --- | --- | --- | --- | --- |
| **PASTIS-1m** | `pastis` | `pastis_moss_lite` | `pastis_moss_flow` | `pastis_moss_joint`, `pastis_moss_joint_ema` |
| **FLAIR-HUB** | `flairhub_landcover` | `flairhub_landcover_moss_lite` | `flairhub_landcover_moss_flow` | `flairhub_landcover_moss_joint`, `flairhub_landcover_moss_joint_ema` |
| **ChesapeakeRSC** | `geosr_chesapeake_rsc` | `geosr_chesapeake_rsc_moss_lite` | `geosr_chesapeake_rsc_moss_flow` | `geosr_chesapeake_rsc_moss_joint`, `geosr_chesapeake_rsc_moss_joint_ema` |
| **RoadDetection** | `geosr_road_detection` | `geosr_road_detection_moss_lite` | `geosr_road_detection_moss_flow` | `geosr_road_detection_moss_joint`, `geosr_road_detection_moss_joint_ema` |
| **USBuildings** | `geosr_us_buildings` | `geosr_us_buildings_moss_lite` | `geosr_us_buildings_moss_flow` | `geosr_us_buildings_moss_joint`, `geosr_us_buildings_moss_joint_ema` |
| **VermontLC** | `geosr_vermont_lc` | `geosr_vermont_lc_moss_lite` | `geosr_vermont_lc_moss_flow` | `geosr_vermont_lc_moss_joint`, `geosr_vermont_lc_moss_joint_ema` |

Default test samplers (`test_sampling` in each flow/joint recipe):
- **GeoSR-Bench-TS**: 3 Euler steps, `argmax_last=True`.
- **PASTIS-1m**: 16 corrector steps (`corrector_strength=10.0`), `argmax_last=True`.
- **FLAIR-HUB**: 10 corrector steps (`corrector_strength=10.0`), `argmax_last=True`.

---

## Datasets

All benchmarks use 10-band Sentinel-2 L2A time series (`B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12`). By default, datasets are read from `data/` (override with `paths.data_dir=/path/to/data`):

| Dataset | Directory under `data/` | Input grid | Target grid | Classes | Protocol |
| --- | --- | --- | --- | --- | --- |
| **PASTIS-1m** | `PASTIS-1m/` | `128×128` (10 m) | `1280×1280` (1 m) | 19 + void (`19`) | Folds 1–3 train, 4 val, 5 test; 16-frame budget |
| **FLAIR-HUB** | `FLAIRHUB/` | `10×10` (10.24 m) | `512×512` (0.2 m) | 15 (COSIA 15–18 ignored as `-100`) | Official `split_1`; 32-frame budget; auto-downloads from Hugging Face with `data.download=true` |
| **ChesapeakeRSC** | `GeoSR-Bench-TS/S2/ChesapeakeRSC/` | `51×51` (~10.04 m) | `512×512` (1.0 m) | 12 (raw 1–12 shifted to 0–11) | Packed Parquet `train`/`val`/`test`; 16-frame budget |
| **RoadDetection** | `GeoSR-Bench-TS/S2/RoadDetection/` | `60×60` (10 m) | `1000×1000` (0.6 m) | 2 (binary) | Packed Parquet `train`/`val`/`test`; 16-frame budget |
| **USBuildings** | `GeoSR-Bench-TS/S2/USBuildings/` | `60×60` (10 m) | `1000×1000` (0.6 m) | 2 (binary) | Packed Parquet `train`/`val`/`test`; 16-frame budget |
| **VermontLC** | `GeoSR-Bench-TS/S2/VermontLC/` | `60×60` (10 m) | `1200×1200` (0.5 m) | 9 | Packed Parquet `train`/`val`/`test`; 16-frame budget |

```bash
# PASTIS-1m (only Sentinel-2, 1 m targets, and metadata are needed)
uvx --from huggingface-hub hf download gatienc/PASTIS-1m --repo-type dataset \
  --include "DATA_S2/*" "TARGET_1M/*" "metadata.geojson" --local-dir data/PASTIS-1m

# GeoSR-Bench-TS (all 4 tasks under S2/)
uvx --from huggingface-hub hf download gatienc/GeoSR-Bench-TS --repo-type dataset \
  --include "S2/*" --local-dir data/GeoSR-Bench-TS
```

*(FLAIR-HUB downloads automatically from Hugging Face when passing `data.download=true`.)*

---

## Development & Testing

```bash
uv run pytest              # CPU-only test suite with synthetic fixtures (no data download required)
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

---

## License

This repository and the released MOSS checkpoints are licensed under the **[Don't Be Evil License (DBE) v1.0](LICENSE)** (based on Ai2's OlmoEarth Artifact License), which permits open use and modification while prohibiting military/defense/surveillance and extractive-industry uses.

Portions derived from third-party open-source projects remain under their original MIT licenses; see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

---

## Citation

```bibtex
@misc{chenu2026moss,
  title     = {{MOSS}: Generative Super-Resolved Semantic Segmentation
               from Satellite Image Time Series},
  author    = {Chenu, Gatien and Perron, Yohann and Fayad, Ibrahim
               and Ciais, Philippe and Landrieu, Loic},
  year      = {2026},
  note      = {arXiv preprint}
}
```
