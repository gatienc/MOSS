# Morocco Tree-Crown MOSS — Default Training Configuration

Recommended default recipes synthesized from our Fold-1 ablation series (see [research_note.md](research_note.md) for full experimental history):

- **`experiment=morocco_moss_joint_3class_binlite_ema`** — Fast `1.5 m` verification / ablation preset (`400×400`, ~22 min on 2× RTX 5000 Ada).
- **`experiment=morocco_moss_joint_3class_binlite_05m_ema`** — Native `0.5 m` production preset (`1200×1200`, ~2.5–3 hrs on 2× RTX 5000 Ada).

---

## Key Design Choices & Justification

| Component | Default Value | Rationale from Ablations |
|---|---|---|
| **Auxiliary `MOSS-Lite` (`joint_lite`)** | **Binary BCE** (`head.head.num_classes=1`, `binary_target=True`, `transition_epochs=50`) | Keeps the shared U-TAE encoder calibrated on canopy density (`y > 0`). Removing `joint_lite` (`uwoq66p0`) collapsed tile canopy `R²` to `-0.117`, while 3-class `joint_lite` (`jvqzfmrg`, `8eqqhh8q`) overfit by epoch 10–25 trying to predict unidentifiable sub-pixel `outer`/`inner` rings from `10 m` S2 and cut `E[p_tree]` in half (`4.7%` vs `9.35%` GT). |
| **Generative `FlowUNet` (`flow_head`)** | **3-class discrete flow** (`0: bg`, `1: outer_tree`, `2: inner_tree`, `1.0 m` inward crown margin) | Separates touching crowns in orchards and forests (`2 px` outer border at `0.5 m`, `63.9%` of Fold-1 crowns have an inner core) while leveraging the binary-supervised encoder conditioning. |
| **Target GSD & Patch Size** | **`0.5 m`**, **`patch_size_s2=60`** (`600×600 m` → `1200×1200` HR) | Preserves full `600 m` landscape context (shrinking to `400 m` in `jn2m35qe` degraded `Lite R²` from `+0.157` to `-0.678`) while giving `3×` wider crowns in pixels than `1.5 m`. |
| **Head Normalization** | **`head.head.norm="batch"`** + `trainer.sync_batchnorm=true` | Matches Open-Canopy's `last_refine` BatchNorm layers so `pretrained_scope=encoder_and_refine` loads all **149 encoder + 14 `last_refine`** pretrained weights (crucial for canopy `R²`: `qljx0cl2` used `encoder_and_refine`, whereas `encoder`-only forced random `last_refine` to warp the encoder at `2e-4` LR). |
| **Shared `last_refine`** | **`false`** | Sharing `last_refine` (`hust2vsf`) slightly hurt `val/flow_loss` (`0.2066` vs `0.2018`) and tile canopy `R²` (`0.307` vs `0.431`). |
| **Effective Batch Size** | **`24`** (`bs=12 × 2` at `1.5 m`; `bs=2 × 2 × accum=6` at `0.5 m`) | Matches our best `1.5 m` baseline (`qljx0cl2`) within `32 GB` GPUs. |
| **Encoder Warm-Start & LR** | **Open-Canopy `epoch_076.ckpt` (`pretrained_scope=encoder_and_refine`)**, `utae_learning_rate=2e-4`, `norm_stats="open_canopy"` | Loads both the `149` UTAE encoder tensors and `14` `last_refine` tensors from Open-Canopy (`qljx0cl2`'s exact transfer scope), preventing early encoder drift while `MOSS-Lite` only fits its 3×3 linear classifier. |
| **Scheduler & EMA** | **`flow_reduce_on_plateau`** (`monitor=val/flow_loss`, `patience=15`) + **EMA `0.999`** | `flow_reduce_on_plateau` delays LR decay until after the 50-epoch `joint_lite` transition (whereas `CosineAnnealingLR` in `a0xzcfhk` decayed LR too early and starved `FlowUNet`). |
| **Sampling Strategy** | **`geosampling=True`**, `area_sampling_power=0.5`, `train_samples_per_epoch=512`, `max_train_temporal_offset_days=90` | Area-weighted random geosampling with full-inclusion shifts for small blocks clearly beat fixed slots on 3-class (`8eqqhh8q` vs `jvqzfmrg`: `val/flow_loss 0.2369` vs `0.2465`, `Lite R² 0.317` vs `0.168`). |
| **Augmentation / Reg / CFG / DOY** | **D4 flips/rotations only** (`wd=0.0`, `spectral_aug=False`, `cond_drop_prob=0.0`, `use_target_doy_film=False`) | Per-band S2 gain jitter + Muon `wd=1e-2` (`nh467ys3`), CFG (`ab16blko`), and unregularized `TargetDoyFiLM` (`6ziud1vt`) all degraded calibrated tile/block canopy `R²` vs `qljx0cl2`. |
| **Inference Sampler & Logging** | **`euler-20`** (`argmax_last=True`), W&B project **`Morocco-trees`** | `euler-20` decisively outperformed `corrector` on both 2-class and 3-class (where `corrector` collapsed recall). |

---

## Launch Commands

### 1. Fast `1.5 m` Verification (`~22 min` on 2× RTX 5000 Ada)
```bash
CUDA_VISIBLE_DEVICES=0,1 uv run train \
  experiment=morocco_moss_joint_3class_binlite_ema \
  data.fold=1 data.num_workers=6 \
  trainer.devices=2 trainer.strategy=ddp trainer.sync_batchnorm=true \
  pretrained_ckpt_path=checkpoints/open_canopy_58306711/epoch_076.ckpt \
  pretrained_scope=encoder_and_refine \
  run_name=morocco-3c-binlite-encref-ema-1p5m-fold1
```

### 2. Native `0.5 m` Training (`1200×1200`, `~2.5–3 hrs` on 2× RTX 5000 Ada)
```bash
CUDA_VISIBLE_DEVICES=0,1 uv run train \
  experiment=morocco_moss_joint_3class_binlite_05m_ema \
  data.fold=1 data.num_workers=6 \
  trainer.devices=2 trainer.strategy=ddp trainer.sync_batchnorm=true \
  pretrained_ckpt_path=checkpoints/open_canopy_58306711/epoch_076.ckpt \
  pretrained_scope=encoder_and_refine \
  run_name=morocco-3c-binlite-encref-ema-0p5m-p60-fold1
```

### 3. Evaluation (`eval_morocco.py`, `euler-20`, `K = 8`)
```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m scripts.eval_morocco \
  --ckpt logs/train/runs/<run_id>/checkpoints/epoch_XXX.ckpt \
  --fold 1 --sampler euler --steps 20 --num-draws 8
```

---

## Verified Reference Benchmarks (Fold 1, `euler-20`, `K = 8`)

| Preset / Run | GSD / Grid | Pixel Tree F1 | Tile Canopy `MAE / fCRPS / R²` | Block Canopy `MAE / fCRPS / R²` | `25 m` `fCRPS / FSS(ens)` | `50 m` `fCRPS / FSS(ens)` | Chamfer-L1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`dnrkn75i`** (`1p5m_ema` + LTAE `rel_bias`, `ep 80`) | `1.5 m` (`400²`) | **`0.1373`** (`0.077 / 0.061`) | **`6.27%`** `/ 5.46%` / **`+0.428`** | **`9.66%`** `/ 8.44%` / **`+0.244`** | `4.32%` / **`0.764`** | **`2.94% / 0.874`** | `4.42 m` *(best 1.5 m overall! `W1=0.048`, `out/in 1.52`, global `9.39%`)* |
| **`25rfptbl`** (`05m_ema` `nb6c64` + DOYFiLM, `ep 93`) | `0.5 m` (`1200²`) | **`0.1541`** (`0.086 / 0.071`) | `9.99% / 8.97% / +0.003` | `12.46% / 10.90% / -0.167` | `6.04% / 0.711` | `5.17% / 0.795` | `4.08 m` *(best 0.5 m F1, `p90 ×0.98`, `out/in 1.34`, overpredicts global `14.5%`)* |
| **`r0tv9ddz`** (`05m_ema` `nb6c64`, `epoch_224.ckpt`) | `0.5 m` (`1200²`) | `0.1300` (`0.077 / 0.057`) | `6.71% / 5.85% / +0.122` | `10.59% / 9.28% / -0.179` | `4.37% / 0.733` (`SSR 0.82`) | `3.12% / 0.844` | `4.23 m` *(cleanest calibrated 0.5 m; global `8.99%`)* |
| **`60zpgg44`** (`05m_ema` `nb6c128`, `epoch_093.ckpt`) | `0.5 m` (`1200²`) | `0.1301` (`0.078 / 0.054`) | `7.02% / 6.33% / +0.155` | `11.51% / 10.41% / -0.133` | `4.34% / 0.752` | `2.85% / 0.872` | `4.23 m` *(best med area `8.5` vs `8.8 m²`)* |
| **`8o976xv2`** (`05m_ema` `nb4`, `epoch_153.ckpt`) | `0.5 m` (`1200²`) | `0.1353` (`0.081 / 0.056`) | **`5.99% / 5.14%`** `/ +0.346` | **`9.45% / 8.12%`** `/ +0.132` | **`4.19% / 0.768`** | **`2.82% / 0.878`** | **`3.98 m`** *(confetti: `×1.69` CCs)* |
| **`k2sxxqxw`** (`1p5m_ema`, `epoch_097.ckpt`) | `1.5 m` (`400²`) | `0.1129` (`0.071 / 0.043`) | `7.29% / 6.56% / +0.255` | `10.90% / 9.80% / +0.008` | `4.60% / 0.686` | `3.57% / 0.792` | `4.43 m` |
| `qljx0cl2` (2-class baseline, `epoch_101.ckpt`) | `1.5 m` (`400²`) | `0.1358` | `6.28% / 5.34%` `/ +0.431` | `9.67% / 8.27%` `/ +0.241` | `4.25% / 0.763` | `2.96% / 0.869` | `4.32 m` |
