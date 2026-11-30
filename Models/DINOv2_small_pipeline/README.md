# DINOv2-small pipeline (Fitzpatrick17k)

This folder holds our earlier DINOv2-small pipeline (DP-LP and DP-LoRA) from the progress report (Section 2, "DP-LoRA study", and Table 2).
It runs separately from `Models/DINOv2/dinov2_fitz.py`. Note these differences from the DP-LP sweep in `results_base/`:
- **Backbone:** timm `vit_small_patch14_dinov2.lvd142m`, CLS token only, 224 px.
- **Split:** one fixed split (seed 0) instead of one split per seed.
- **Prediction:** logit-adjusted (argmax of logits minus the log class prior).
- **Training schedule:** 20 epochs, expected batch 512.

Run every command from this folder (`Models/DINOv2_small_pipeline`). Paths are relative to it.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # torch 2.5.1+cu121, opacus 1.5.2, timm 1.0.20
```

## Pipeline

| Step | Command | Output |
|---|---|---|
| Split + 224 px image cache | `python src/prepare_data.py --csv <fitzpatrick17k.csv> --img_dir <folder of md5hash.jpg>` | `cache/splits.csv`, `cache/images_224.npy` (2.3 GB, not committed) |
| Frozen features (for the fast LP) | `python src/extract_features.py` | `cache/feats_vits14.npy` |
| One DP-LoRA / LP run (GPU) | `python src/train_lora.py --rank 16 --eps 8 --lr 1e-3` | `results/<dir>/<run>.json`, `<run>_test.npz` |
| Fast DP-LP on cached features (CPU) | `python src/lp_features.py --eps 8 --lr 1e-1 --feat_norm` | prints val/test balanced accuracy per group |
| Run a sweep on one GPU | `python src/run_queue.py jobs/fn2.txt 0` | one log per job in `logs/` |
| Aggregate | `python src/analyze.py results/lora results/lora_fn results/lora_fn2` | `results/summary/*.csv` |

`splits_seed0.csv` (md5hash → train/val/test) is the split used for all results here, so the DP-LP sweep can be re-run on the same images.
`prepare_data.py` regenerates exactly this split.

## `train_lora.py` flags

**Model**
- `--rank 0` trains a linear probe; `--rank 4` / `--rank 16` trains LoRA on attn.qkv and attn.proj of all 12 blocks.
- `--feat_norm` L2-normalises the CLS feature before the head.

**Privacy**
- `--eps inf` is non-private.
- `--clip` sets the clipping norm (default 1); `--delta` defaults to 1e-5.
- `--clip_mode per_layer` with `--head_share` splits the clipping budget between the head and LoRA.

**Optimisation**
- `--lr` is the head learning rate; `--lora_lr_mult` scales the LoRA learning rate relative to it.
- `--opt adam|sgd`, `--batch` (expected logical batch), `--phys` (micro-batch).

**Experiments**
- `--train_frac_v6 f` subsamples V–VI to a fraction `f` of the training images (imbalance sweep; not run yet).

**GPU memory**
- `--mem_frac` caps this process's GPU memory share (default 0.16, because our GPUs were shared). Use `--mem_frac 1` on a dedicated GPU.

Each run logs per-sample gradient norms and clip fractions by skin group × class (`clip_stats` in the JSON).

## Results

| Folder | Contents |
|---|---|
| `results/lora` | Pilot runs, raw features |
| `results/lora_fn` | Normalised features with a low head learning rate (the head is under-trained) |
| `results/lora_fn2` | Normalised features with a high head learning rate; per-layer clipping, rank 4, batch 2048; same-pipeline LP (`r0_*`) |
| `results/lp_cpu` | DP-LP on cached features: `lp_seeds.txt` (normalised, lr 0.1, 5 seeds) and `lp_raw_seed0.txt` (raw features) |
| `results/summary` | Output of `analyze.py`: `main_table.csv` (validation-selected), `delta.csv`, `bootstrap_ci.csv`, `grad_diag.csv` |

## DP-LoRA with the shared recipe (`Models/DINOv2/dinov2_fitz.py`)

The team adopted Ashita's DINOv2-base recipe, so DP-LoRA was rerun with that script, unchanged, in `--method lora` mode. That means:
- DINOv2-base (Hugging Face), LoRA r = α = 8 on query/value, head on [CLS ‖ mean patch];
- AdamW at 5e-4, 10 epochs, batch 256, with augmentation;
- a new 70/15/15 split per seed, so the splits match the DP-LP runs in `results_base/`.

`src/run_dinov2_fitz.py` runs that script with a GPU memory cap (it also has `--fixed_split` and `--freeze_lora`). `jobs/dinov2_base_lora_queue.sh` ran ε ∈ {1, 3, 8, ∞} × seeds {0, 1, 2}, about 15 minutes per run on an RTX 4090 using about 2 GB. Results are in `../../results_base_lora/` and are summarised by `python aggregate.py results_base_lora`.
`jobs/dinov2_base_lp_queue.sh` reran DP-LP with the same script for 5 seeds, with a new split per seed (`results/fitz_dinov2_base/linear/`) and on the fixed split (`results/fitz_dinov2_base/linear_fixed/`).

Test balanced accuracy (mean ± std, 3 seeds) and paired LoRA − LP difference:

| ε | DP-LP (`results_base`) | DP-LoRA (`results_base_lora`) | LoRA − LP |
|---|---|---|---|
| ∞ | 0.603 ± 0.024 | 0.731 ± 0.017 | +0.127 |
| 8 | 0.521 ± 0.009 | 0.480 ± 0.012 | −0.041 |
| 3 | 0.500 ± 0.008 | 0.454 ± 0.004 | −0.046 |
| 1 | 0.456 ± 0.002 | 0.399 ± 0.012 | −0.057 |

LoRA wins without privacy but loses at every ε, in all 9 paired seed–ε comparisons. Its cost of privacy is 0.25–0.33, versus 0.08–0.15 for DP-LP. III–IV has the largest cost in 6 of the 9 pairs.
