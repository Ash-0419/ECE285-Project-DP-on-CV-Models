# DP fine-tuning of DINOv2: who pays for privacy?

ECE285 project by Ashita Singh and Abdumannon Yovkochov.

We fine-tune DINOv2 with DP-SGD (Opacus) and measure how much accuracy each group loses to privacy,
Δ_g(ε) = BalAcc_g(ε = ∞) − BalAcc_g(ε), paired by seed:

- **Fitzpatrick17k** (skin lesions, 3 classes: benign / malignant / non-neoplastic): groups are skin types I–II, III–IV and V–VI. We compare a DP linear probe with DP-LoRA, and a tuned DP linear probe on L2-normalised features.
- **CelebA** (blond hair): the group is gender, and we vary the share of men in a fixed-size training set.

All runs use δ = 1e-5, clipping norm C = 1 and Opacus's PRV accountant with Poisson sampling, at ε ∈ {1, 3, 8, ∞}.

## Repository layout

`Models/` has three folders: the main Fitzpatrick experiment, the CelebA sweep, and our earlier DINOv2-small pipeline.

```
Models/
├── DINOv2/                           main Fitzpatrick experiments (DINOv2-base); all headline results
│   ├── dinov2_fitz.py                splits the data, trains a DP linear probe or DP-LoRA, reports
│   │                                 balanced accuracy per skin group
│   ├── tune_linear.py                grid search for the DP linear probe at one ε (picked on validation)
│   └── clip_diagnostic.py            exact per-example gradient norms of the linear head: how much
│                                     clipping cuts from each skin group and each class
│
├── CelebA_LP/                        CelebA sweep: DP linear probe for blond hair, gender as the group
│   ├── src/celeba_features.py        writes meta.csv and DINOv2-small/base features for every image
│   ├── src/celeba_features_base.py   DINOv2-base features extracted the same way as dinov2_fitz.py
│   ├── src/celeba_sweep.py           trains the DP linear probes over male share × ε × seed
│   ├── src/celeba_analyze.py         tables: accuracy per share, cost of privacy per gender, clipping
│   └── results/                      one JSON per run, plus summary/ CSVs
│
└── DINOv2_small_pipeline/            earlier DINOv2-small pipeline (appendix, progress report Table 2)
    ├── src/prepare_data.py           70/15/15 split and 224 px image cache
    ├── src/extract_features.py       caches frozen DINOv2-small features
    ├── src/train_lora.py             DP-LoRA or DP linear probe on DINOv2-small; logs clipping per group
    ├── src/lp_features.py            quick CPU linear probe on cached features (to pick learning rates)
    ├── src/run_queue.py              runs a list of train_lora.py jobs, one worker per GPU
    ├── src/analyze.py                tables, cost of privacy and bootstrap CIs for this pipeline
    ├── src/run_dinov2_fitz.py        runs DINOv2/dinov2_fitz.py with a GPU memory cap (shared GPUs)
    ├── jobs/                         sweep lists for run_queue.py, shell sweeps for dinov2_fitz.py
    ├── splits_seed0.csv              the fixed split this pipeline uses
    ├── requirements.txt              Python dependencies for the whole repo
    └── results/                      run JSONs and summaries (fitz_dinov2_base/ = DINOv2-base LP reruns)

aggregate.py                          summary table (mean ± std, cost of privacy) for dinov2_fitz.py results
results_base/                         Fitzpatrick DP linear probe, DINOv2-base, raw features, 3 seeds;
                                      also the cached features for seeds 0–4 (*.pt, not committed)
                                      and the ε = 8 tuning grid (tuning_eps8.0_l2.csv)
results_l2/                           Fitzpatrick DP linear probe, L2-normalised features + tuned SGD, 5 seeds;
                                      also the clipping diagnostic (clip_diagnostic_eps8.0_seed0.csv)
results_base_lora/                    Fitzpatrick DP-LoRA, DINOv2-base, 3 seeds
results/                              single run used to pick DINOv2-base over -small
```

The two sub-projects have their own READMEs with more detail:
[`Models/CelebA_LP/README.md`](Models/CelebA_LP/README.md) and
[`Models/DINOv2_small_pipeline/README.md`](Models/DINOv2_small_pipeline/README.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r Models/DINOv2_small_pipeline/requirements.txt
# torch 2.5.1+cu121, opacus 1.5.2, transformers 4.46.3, peft 0.13.2, timm 1.0.20
```

The requirements pin CUDA 12.1 wheels. On a machine without CUDA (e.g. a Mac), install `torch` and `torchvision`
from the default index instead. The linear-probe scripts run on CPU once the features are cached.

### Data (not committed)

`Datasets/` is git-ignored: the data is large and not ours to redistribute.

- **Fitzpatrick17k:** `fitzpatrick17k.csv` plus the images, saved as `<md5hash>.jpg` in one folder. Rows with
  `fitzpatrick_scale = -1` (unknown skin type) are dropped, and so are images missing on disk.
- **CelebA:** downloaded from the Hugging Face Hub by the command in `Models/CelebA_LP/README.md` (11.7 GB, non-commercial research licence).

## The models

| Model | Script | Backbone | Trainable part | Defaults |
|---|---|---|---|---|
| DP linear probe (raw features) | `dinov2_fitz.py --method linear` | Hugging Face DINOv2 (frozen), features cached once | linear head on [CLS ‖ mean patch] (1536-d for base) | AdamW 1e-3, 50 epochs, batch 1024 |
| DP linear probe (L2-normalised) | `dinov2_fitz.py --method linear --l2norm --optimizer sgd --lr 3 --epochs 100` | same | same, each feature vector scaled to length 1 | SGD with momentum 0.9, lr 3, 100 epochs, batch 1024 |
| DP-LoRA | `dinov2_fitz.py --method lora` | DINOv2 with LoRA r = α = 8 on query/value | LoRA matrices + linear head | AdamW 5e-4, 10 epochs, batch 256 (micro-batch 32), augmentation |
| DINOv2-small DP-LoRA / LP (appendix) | `DINOv2_small_pipeline/src/train_lora.py` | timm ViT-S/14, CLS only | LoRA on attn.qkv/proj (`--rank > 0`) or head only (`--rank 0`) | Adam 1e-3, 20 epochs, batch 512, logit-adjusted predictions |
| CelebA DP linear probe | `CelebA_LP/src/celeba_sweep.py` | DINOv2-small or -base (frozen) | linear head | `--recipe base` matches the Fitzpatrick LP; `--recipe ours` matches the DINOv2-small pipeline |

`dinov2_fitz.py` makes a new 70/15/15 split for each seed, stratified by skin group × condition, so a seed fixes
the split and every ε for that seed is a paired comparison. Predictions are a plain argmax and the metric is
balanced accuracy, overall and per skin group.

Useful `dinov2_fitz.py` flags:
- `--model` defaults to `facebook/dinov2-small`; all headline results pass `facebook/dinov2-base`.
- `--epsilon inf` is non-private. `--delta`, `--clip`, `--lr`, `--epochs`, `--batch-size` and `--physical-batch` override the per-method defaults.
- `--l2norm` (linear probe only) scales each feature vector to unit length. It uses one example at a time, so it costs no privacy, and it bounds each example's head gradient norm by about √2.
- `--optimizer adamw|sgd` (with `--momentum`, default 0.9).
- `--cache-dir` sets where cached features are read from and written to (default: `--out`), so several result folders can share one feature cache.
- `--class-weighted` adds inverse-frequency class weights to the loss (not used in the reported results).

## Code that runs the experiments

| Experiment | Entry point | Output |
|---|---|---|
| Fitzpatrick DP linear probe, raw features | `Models/DINOv2/dinov2_fitz.py --method linear` | `results_base/` |
| Fitzpatrick DP linear probe, L2-normalised + tuned | `Models/DINOv2/dinov2_fitz.py --method linear --l2norm ...` | `results_l2/` |
| Hyperparameter grid for the linear probe | `Models/DINOv2/tune_linear.py` | `results_base/tuning_eps8.0_l2.csv` |
| Clipping diagnostic | `Models/DINOv2/clip_diagnostic.py` | `results_l2/clip_diagnostic_eps8.0_seed0.csv` |
| Fitzpatrick DP-LoRA | `Models/DINOv2/dinov2_fitz.py --method lora` | `results_base_lora/` |
| CelebA imbalance sweep | `Models/CelebA_LP/src/celeba_sweep.py --recipe base` | `Models/CelebA_LP/results/dinov2_base_n20000/` |
| DINOv2-small pipeline (appendix) | `Models/DINOv2_small_pipeline/src/train_lora.py` | `Models/DINOv2_small_pipeline/results/` |

Each run writes one JSON per (ε, seed) with balanced accuracy overall and per group.

**Fitzpatrick** (run from the repo root):

```bash
# 1. DP linear probe on raw features (3 seeds). The first run per seed caches the features
#    in results_base/feats_dinov2-base_seed<k>.pt; later runs reuse them.
for EPS in inf 8 3 1; do for SEED in 0 1 2; do
  python Models/DINOv2/dinov2_fitz.py --csv fitzpatrick17k.csv --img-dir <image folder> \
      --model facebook/dinov2-base --method linear --epsilon $EPS --seed $SEED --out results_base
done; done

# 2. Tune the L2-normalised linear probe at ε = 8 on seed 0 (96 configurations, ranked on validation)
python Models/DINOv2/tune_linear.py --cache results_base/feats_dinov2-base_seed0.pt --epsilon 8 --l2norm

# 3. DP linear probe with the chosen setting, used unchanged for every ε (5 seeds)
for EPS in inf 8 3 1; do for SEED in 0 1 2 3 4; do
  python Models/DINOv2/dinov2_fitz.py --csv fitzpatrick17k.csv --img-dir <image folder> \
      --model facebook/dinov2-base --method linear --epsilon $EPS --seed $SEED \
      --l2norm --optimizer sgd --lr 3 --clip 1 --epochs 100 --batch-size 1024 --physical-batch 1024 \
      --cache-dir results_base --out results_l2
done; done

# 4. Clipping diagnostic: raw vs L2 setting at ε = 8
python Models/DINOv2/clip_diagnostic.py --cache results_base/feats_dinov2-base_seed0.pt --epsilon 8 --out results_l2

# 5. DP-LoRA: same loop as step 1 with --method lora --out results_base_lora (~15 min per run on an RTX 4090)
```

`tune_linear.py --quick` runs a 24-configuration subset. It writes its CSV next to the feature cache and prints
the flags for the best setting.

Our GPUs were shared, so we ran the GPU jobs through `Models/DINOv2_small_pipeline/src/run_dinov2_fitz.py`. It runs
`dinov2_fitz.py` unchanged with a GPU memory cap. The full sweeps are in `Models/DINOv2_small_pipeline/jobs/dinov2_base_{lp,lora}_queue.sh`.

**CelebA** (run from `Models/CelebA_LP`):

```bash
python -I src/celeba_features.py --gpu 0         # meta.csv (+ DINOv2-small/base features for --recipe ours)
python -I src/celeba_features_base.py --gpu 0    # DINOv2-base features, extracted the same way as dinov2_fitz.py
python -I src/celeba_sweep.py --recipe base --seeds 0,1,2,3,4
```

Each run takes a few seconds on CPU. The DINOv2-small pipeline has its own steps (split, image cache, feature cache, training, job queue); see [`Models/DINOv2_small_pipeline/README.md`](Models/DINOv2_small_pipeline/README.md).

## Code that produces the tables and figures

There are no plotting scripts in this repo. The analysis scripts print tables and save them as CSV, and we drew
the figures in the report and slides from those CSVs. To regenerate any number:

| Result | Data | Command |
|---|---|---|
| Fitzpatrick DP linear probe per skin group (report Table 1 and Figure 1) | `results_base/summary_test.csv` | `python aggregate.py results_base` |
| Fitzpatrick DP linear probe, L2-normalised + tuned, 5 seeds | `results_l2/summary_test.csv` | `python aggregate.py results_l2` |
| Linear-probe tuning grid at ε = 8 | `results_base/tuning_eps8.0_l2.csv` (sorted by validation accuracy) | `python Models/DINOv2/tune_linear.py ...` (step 2 above) |
| Clipping per skin group and class, raw vs L2 | `results_l2/clip_diagnostic_eps8.0_seed0.csv` | `python Models/DINOv2/clip_diagnostic.py ...` (step 4 above) |
| DP-LoRA vs DP linear probe | `results_base_lora/summary_test.csv`, compared with the tables above | `python aggregate.py results_base_lora` |
| CelebA: cost of privacy vs male share | `Models/CelebA_LP/results/dinov2_base_n20000/summary/delta.csv` | `python -I src/celeba_analyze.py results/dinov2_base_n20000` (from `Models/CelebA_LP`) |
| CelebA: clipping per gender × label, blond-men accuracy | `.../summary/clip_stats.csv`, `.../summary/main_table.csv` | same command |
| DINOv2-small pipeline (report Table 2, appendix A1) | DP-LoRA: `Models/DINOv2_small_pipeline/results/summary/main_table.csv`; DP-LP: `results/lp_cpu/lp_seeds.txt` | `python src/analyze.py results/lora results/lora_fn results/lora_fn2`; `python src/lp_features.py` (from that folder) |
| DP linear probe rerun, 5 seeds, new vs fixed split | `Models/DINOv2_small_pipeline/results/fitz_dinov2_base/linear{,_fixed}/summary_test.csv` | `python aggregate.py <folder>` |
| CelebA with the DINOv2-small recipe | `Models/CelebA_LP/results/vits14_cls_fn_n20000/summary/` | `python -I src/celeba_analyze.py results/vits14_cls_fn_n20000` |

`aggregate.py` writes `summary_test.csv` into the folder it is given; use `--split val` for the validation numbers.
The CelebA and DINOv2-small summaries go to a `summary/` subfolder.

## Main results

Fitzpatrick17k, DINOv2-base, test balanced accuracy (mean ± std over seeds):

| ε | DP linear probe, raw (3 seeds) | DP linear probe, L2 + tuned (5 seeds) | DP-LoRA (3 seeds) |
|---|---|---|---|
| ∞ | 0.603 ± 0.024 | 0.600 ± 0.010 | 0.731 ± 0.017 |
| 8 | 0.521 ± 0.009 | 0.585 ± 0.012 | 0.480 ± 0.012 |
| 3 | 0.500 ± 0.008 | 0.557 ± 0.019 | 0.454 ± 0.004 |
| 1 | 0.456 ± 0.002 | 0.498 ± 0.015 | 0.399 ± 0.012 |

Cost of privacy Δ (overall), same runs:

| ε | LP, raw | LP, L2 + tuned | DP-LoRA |
|---|---|---|---|
| 8 | 0.082 | 0.015 | 0.250 |
| 3 | 0.103 | 0.044 | 0.276 |
| 1 | 0.147 | 0.103 | 0.332 |

- **Fitzpatrick, linear probe:** on raw features, privacy costs 8–15 points, and all skin groups lose about the same. V–VI is the worst group at every ε, but its drop is not larger.
- **Fitzpatrick, L2-normalised linear probe:** normalising the features and retuning (SGD, lr 3, 100 epochs, picked at ε = 8 on validation) cuts the cost of privacy at ε = 8 from 8 points to 1.5, with no loss at ε = ∞. V–VI is still the worst group at every ε. Its drop is again no larger than the other groups' (at ε = 1: 0.080 for V–VI vs 0.104 for I–II and 0.108 for III–IV, with wide spread over seeds).
- **Why normalising helps (clipping diagnostic, ε = 8, seed 0):** raw features have length about 58, so at the start of training every per-example gradient is clipped and only about 2% of each survives. By the end, clipping still cuts 99.7% of benign examples but only 17% of non-neoplastic ones (the majority class). In effect it re-weights training toward the majority class. With L2-normalised features, 86–87% of every gradient survives at the start, and at the end clipping cuts 75% of benign examples vs 3% of non-neoplastic ones. In both settings the share kept is close across skin groups (0.66–0.77 raw, 0.94–0.95 L2). So clipping bias here runs along class, not skin type.
- **Fitzpatrick, LoRA:** it is better without privacy and worse at every ε. It has 65× more trainable parameters to add noise to. Against the tuned linear probe the gap at ε = 8 grows to about 10 points.
- **CelebA:** the more men in the training set, the more privacy costs them (Δ at ε = 1 rises from 0.02 at 1% men to 0.10 at 42%). Blond men's gradients are clipped almost every time. At the natural share, their accuracy drops 20 points while overall balanced accuracy drops 5.

Caveats: the L2 setting was tuned on one seed at ε = 8 and reused for every ε. The raw and L2 sweeps have different
numbers of seeds (seeds 0–2 share the same splits in both). The best SGD and AdamW learning rates (3 and 0.03) sit at
the top edge of the tuning grid.
