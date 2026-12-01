#!/usr/bin/env python3
"""Grid search for the DP linear probe on cached DINOv2 features.

Runs every combination of optimizer x learning rate x clipping norm x epochs x batch size
at one privacy budget (default eps = 8) on one seed's cached features, all in one process.
Configurations are ranked by VALIDATION balanced accuracy (overall). Test numbers are saved
but never used for the choice.

Example:
  python3 Models/DINOv2/tune_linear.py --cache results_base/feats_dinov2-base_seed0.pt --l2norm
Writes tuning_eps8.0.csv next to the cache and prints the best setting plus the sweep command.
"""
import argparse
import itertools
import math
import os
import sys
import time
from types import SimpleNamespace

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinov2_fitz import GROUP_NAMES, run_linear_probe  # noqa: E402

GRID = {
    "adamw": {"lr": [1e-3, 3e-3, 1e-2, 3e-2]},
    "sgd": {"lr": [0.1, 0.3, 1.0, 3.0]},  # with momentum 0.9
}
CLIPS = [0.1, 0.3, 1.0]
EPOCHS = [30, 100]
BATCHES = [1024, 4096]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="feats_<model>_seed<k>.pt written by dinov2_fitz.py")
    ap.add_argument("--epsilon", type=float, default=8.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--l2norm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="smaller grid (24 runs) for a first look")
    args = ap.parse_args()

    feats = torch.load(args.cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips, epochs, batches = (CLIPS, EPOCHS, BATCHES) if not args.quick else ([0.3, 1.0], [30], [1024, 4096])

    configs = [(opt, lr, c, e, b) for opt, g in GRID.items() for lr in g["lr"]
               for c, e, b in itertools.product(clips, epochs, batches)]
    if args.quick:
        configs = [cfg for cfg in configs if cfg[1] in (GRID[cfg[0]]["lr"][1], GRID[cfg[0]]["lr"][2])]
    print(f"{len(configs)} configurations at eps = {args.epsilon}, l2norm = {args.l2norm}")

    rows, t0 = [], time.time()
    for i, (opt, lr, clip, ep, bs) in enumerate(configs, 1):
        run_args = SimpleNamespace(optimizer=opt, lr=lr, momentum=0.9, clip=clip, epochs=ep,
                                   batch_size=bs, physical_batch=bs, epsilon=args.epsilon,
                                   delta=args.delta, l2norm=args.l2norm, seed=args.seed,
                                   class_weighted=False, workers=0)
        try:
            res, sigma = run_linear_probe(feats, run_args, device, verbose=False)
        except Exception as e:  # e.g. a diverging lr; record and move on
            print(f"[{i}/{len(configs)}] {opt} lr={lr} C={clip} ep={ep} bs={bs}: failed ({e})")
            continue
        row = {"optimizer": opt, "lr": lr, "clip": clip, "epochs": ep, "batch_size": bs,
               "sigma": round(sigma, 3), "val_overall": res["val"]["overall"]}
        row.update({f"val_{g}": res["val"][g] for g in GROUP_NAMES})
        row.update({f"test_{g}": res["test"][g] for g in ["overall"] + GROUP_NAMES})
        rows.append(row)
        print(f"[{i}/{len(configs)}] {opt:5s} lr={lr:<6} C={clip:<4} ep={ep:<4} bs={bs:<5} "
              f"sigma={sigma:6.3f}  val balanced acc {row['val_overall']:.3f}   "
              f"({time.time() - t0:.0f}s elapsed)")

    df = pd.DataFrame(rows).sort_values("val_overall", ascending=False)
    out = os.path.join(os.path.dirname(os.path.abspath(args.cache)),
                       f"tuning_eps{args.epsilon}{'_l2' if args.l2norm else ''}.csv")
    df.to_csv(out, index=False)

    cols = ["optimizer", "lr", "clip", "epochs", "batch_size", "sigma", "val_overall"] + \
           [f"val_{g}" for g in GROUP_NAMES]
    print("\nTop 10 by validation balanced accuracy:")
    print(df[cols].head(10).round(3).to_string(index=False))
    best = df.iloc[0]
    print(f"\nsaved {out}")
    print("\nBest setting -> use it for EVERY epsilon:")
    flags = (f"--optimizer {best['optimizer']} --lr {best['lr']} --clip {best['clip']} "
             f"--epochs {int(best['epochs'])} --batch-size {int(best['batch_size'])} "
             f"--physical-batch {int(best['batch_size'])}"
             + (" --l2norm" if args.l2norm else ""))
    print(f"  {flags}")


if __name__ == "__main__":
    main()
