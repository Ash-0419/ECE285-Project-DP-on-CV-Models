# CelebA imbalance sweep: DP linear probe for blond hair, with gender as the group

The task is to predict `Blond_Hair` from frozen DINOv2-small features (CLS token, L2-normalised) with a DP linear probe. The training set always has 20,000 images. Only the share of men changes: 1%, 2%, 5%, 10%, 20%, or the natural ~42%. Within each gender, the blond rate stays at its natural value (about 24% for women and 2% for men), so a training set holds 4, 8, 20, 41, 81 or 170 blond men.

Validation and test use the full official CelebA valid and test splits (19,867 and 19,962 images; 180 blond men in test).

The DP setup is the same as our Fitzpatrick DP-LP:
- Opacus with Poisson sampling (expected batch 512), 20 epochs, clipping norm C = 1, δ = 1e-5, PRV accountant.
- Adam with warmup and a cosine schedule.
- Logit-adjusted predictions.

Learning rates were picked on validation at the natural share with seed 0: 0.1 for ε = 1, 3, 8 and 0.3 for ε = ∞. Each (share, ε) combination ran with 5 seeds. A seed fixes the training sample, and the same sample is used at every ε, so each cost of privacy is a paired difference.

## Reproduce (run from this folder)

```bash
# CelebA (11.7 GB, non-commercial research licence; not committed)
python -I -c "from huggingface_hub import snapshot_download; snapshot_download('flwrlabs/celeba', repo_type='dataset', local_dir='celeba_raw', allow_patterns=['img_align+identity+attr/*'])"
python -I src/celeba_features.py --gpu 0      # ~4 min; cache/celeba/{meta.csv, feats_vits14.npy, feats_vitb14.npy}
python -I src/celeba_sweep.py --shares nat --seeds 0 --lrs 0.01,0.03,0.1,0.3          # learning-rate check
python -I src/celeba_sweep.py --seeds 0,1,2,3,4 --lrs 1:0.1,3:0.1,8:0.1,inf:0.3       # sweep, ~5 s per run on CPU
python -I src/celeba_analyze.py results/vits14_cls_fn_n20000
```

The dependencies are in `../DINOv2_small_pipeline/requirements.txt`.

To use DINOv2-base, or CLS + mean-patch features as in the DINOv2-base Fitzpatrick sweep, pass `--backbone vitb14` and/or `--rep cls_mean`.

The per-run test logits (`*_test.npz`) are not committed. They are only needed for bootstrap confidence intervals.

## Results (`results/vits14_cls_fn_n20000/summary/`)

Test balanced accuracy for men, as a mean over 5 seeds:

| Male share | 1% | 2% | 5% | 10% | 20% | 42% (natural) |
|---|---|---|---|---|---|---|
| ε = ∞ | 0.669 | 0.673 | 0.689 | 0.686 | 0.705 | 0.740 |
| ε = 8 | 0.696 | 0.695 | 0.682 | 0.677 | 0.688 | 0.706 |
| ε = 1 | 0.718 | 0.695 | 0.675 | 0.659 | 0.662 | 0.665 |

For women, balanced accuracy is 0.88–0.90 in every setting. The cost of privacy at ε = 1 is about 0.02 for women. For men it rises steadily with their share, from −0.05 at 1% to +0.075 at the natural share.

The other files in the folder:
- `delta.csv`: the paired cost of privacy for each gender.
- `clip_stats.csv`: how often gradients were clipped in each gender × label group. Blond men are clipped 84–95% of the time, blond women 25–35%, and everyone else 0–6%.

## Shared recipe (`--recipe base`, `results/dinov2_base_n20000/`)

This rerun matches `Models/DINOv2/dinov2_fitz.py`:
- features from `src/celeba_features_base.py`: Hugging Face DINOv2-base, Resize 256 + CenterCrop 224, [CLS ‖ mean patch], not normalised;
- default head init, AdamW at a constant 1e-3, 50 epochs, batch 1024;
- predictions by plain argmax; 5 seeds.

```bash
python -I src/celeba_features_base.py --gpu 0     # ~7 min -> cache/celeba/feats_hf_dinov2-base.npy
python -I src/celeba_sweep.py --recipe base --seeds 0,1,2,3,4
python -I src/celeba_analyze.py results/dinov2_base_n20000
```

Cost of privacy at ε = 1, Δ = BalAcc(∞) − BalAcc(ε), mean of 5 seeds:

| Male share | 1% | 2% | 5% | 10% | 20% | 42% |
|---|---|---|---|---|---|---|
| Δ men | 0.019 | 0.026 | 0.043 | 0.058 | 0.077 | 0.099 |
| Δ women | 0.030 | 0.034 | 0.021 | 0.026 | 0.028 | 0.045 |

- Men's balanced accuracy is flat at about 0.66 at ε = ∞ but falls from 0.645 to 0.557 at ε = 1 as their share grows.
- At the natural share, blond-men accuracy drops from 0.317 to 0.114, while overall balanced accuracy drops only from 0.883 to 0.834.
- Blond men's gradients are clipped 95–100% of the time, versus 1–12% for non-blond men.
