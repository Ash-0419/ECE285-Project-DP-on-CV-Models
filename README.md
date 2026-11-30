# DP fine-tuning of DINOv2: who pays for privacy?

ECE285 project by Ashita Singh and Abdumannon Yovkochov.

We fine-tune DINOv2 with DP-SGD (Opacus) and measure how much accuracy each group loses to privacy,
Δ_g(ε) = BalAcc_g(ε = ∞) − BalAcc_g(ε), paired by seed:

- **Fitzpatrick17k** (skin lesions, 3 classes): groups are skin types I–II, III–IV and V–VI. We compare a DP linear probe with DP-LoRA.
- **CelebA** (blond hair): the group is gender, and we vary the share of men in a fixed-size training set.

## Repository layout

`Models/` has three folders: the main Fitzpatrick experiment, the CelebA sweep, and our earlier DINOv2-small pipeline.

```
Models/
├── DINOv2/                           main Fitzpatrick experiments (DINOv2-base); all headline results
│   └── dinov2_fitz.py                splits the data, trains a DP linear probe or DP-LoRA, reports
│                                     balanced accuracy per skin group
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
results_base/                         Fitzpatrick DP linear probe, DINOv2-base, 3 seeds
results_base_lora/                    Fitzpatrick DP-LoRA, DINOv2-base, 3 seeds
results/                              single run used to pick DINOv2-base over -small
```


## Code that runs the experiments

| Experiment | Entry point | Output |
|---|---|---|
| Fitzpatrick DP linear probe | `Models/DINOv2/dinov2_fitz.py --method linear` | `results_base/` |
| Fitzpatrick DP-LoRA | `Models/DINOv2/dinov2_fitz.py --method lora` | `results_base_lora/` |
| CelebA imbalance sweep | `Models/CelebA_LP/src/celeba_sweep.py --recipe base` | `Models/CelebA_LP/results/dinov2_base_n20000/` |
| DINOv2-small pipeline (appendix) | `Models/DINOv2_small_pipeline/src/train_lora.py` | `Models/DINOv2_small_pipeline/results/` |

Each run writes one JSON per (ε, seed) with balanced accuracy overall and per group.

**Fitzpatrick** (run from the repo root). Pass `--model facebook/dinov2-base`; the script defaults to dinov2-small.

```bash
for EPS in inf 8 3 1; do for SEED in 0 1 2; do
  python Models/DINOv2/dinov2_fitz.py --csv fitzpatrick17k.csv --img-dir <image folder> \
      --model facebook/dinov2-base --method linear --epsilon $EPS --seed $SEED --out results_base
done; done
# DP-LoRA: same loop with --method lora --out results_base_lora (~15 min per run on an RTX 4090)
```

Our GPUs were shared, so we ran these through `Models/DINOv2_small_pipeline/src/run_dinov2_fitz.py`. It runs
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
| DP-LoRA vs DP linear probe | `results_base_lora/summary_test.csv`, compared with the table above | `python aggregate.py results_base_lora` |
| CelebA: cost of privacy vs male share | `Models/CelebA_LP/results/dinov2_base_n20000/summary/delta.csv` | `python -I src/celeba_analyze.py results/dinov2_base_n20000` (from `Models/CelebA_LP`) |
| CelebA: clipping per gender × label, blond-men accuracy | `.../summary/clip_stats.csv`, `.../summary/main_table.csv` | same command |
| DINOv2-small pipeline (report Table 2, appendix A1) | DP-LoRA: `Models/DINOv2_small_pipeline/results/summary/main_table.csv`; DP-LP: `results/lp_cpu/lp_seeds.txt` | `python src/analyze.py results/lora results/lora_fn results/lora_fn2`; `python src/lp_features.py` (from that folder) |
| DP linear probe rerun, 5 seeds, new vs fixed split | `Models/DINOv2_small_pipeline/results/fitz_dinov2_base/linear{,_fixed}/summary_test.csv` | `python aggregate.py <folder>` |
| CelebA with the DINOv2-small recipe | `Models/CelebA_LP/results/vits14_cls_fn_n20000/summary/` | `python -I src/celeba_analyze.py results/vits14_cls_fn_n20000` |

`aggregate.py` writes `summary_test.csv` into the folder it is given; use `--split val` for the validation numbers.
The CelebA and DINOv2-small summaries go to a `summary/` subfolder.

## Main results

Fitzpatrick17k, DINOv2-base, test balanced accuracy (mean ± std over 3 seeds):

| ε | DP linear probe | DP-LoRA |
|---|---|---|
| ∞ | 0.603 ± 0.024 | 0.731 ± 0.017 |
| 8 | 0.521 ± 0.009 | 0.480 ± 0.012 |
| 3 | 0.500 ± 0.008 | 0.454 ± 0.004 |
| 1 | 0.456 ± 0.002 | 0.399 ± 0.012 |

- **Fitzpatrick, linear probe:** privacy costs 8–15 points, and all skin groups lose about the same. V–VI is the worst group at every ε, but its drop is not larger.
- **Fitzpatrick, LoRA:** it is better without privacy and worse at every ε. It has 65× more trainable parameters to add noise to.
- **CelebA:** the more men in the training set, the more privacy costs them (Δ at ε = 1 rises from 0.02 at 1% men to 0.10 at 42%). Blond men's gradients are clipped almost every time. At the natural share, their accuracy drops 20 points while overall balanced accuracy drops 5.
