#!/usr/bin/env python3
"""Per-group clipping diagnostic for the DP linear probe.

For a linear head with cross-entropy, each example's gradient has an exact closed form:
    grad_W = (p - y) x^T,  grad_b = (p - y)   =>   ||grad|| = ||p - y|| * sqrt(||x||^2 + 1)
where p is the softmax output and y the one-hot label. So we can compute every training
example's gradient norm directly, without Opacus, and see what DP-SGD's clipping at C does
to each skin-type group and each class.

It compares two settings at the same epsilon on one seed's cached features:
  raw : the progress-report setup (unnormalized features, AdamW lr 1e-3, C 1, 50 epochs, batch 1024)
  l2  : the tuned setup (L2-normalized features, SGD lr 3, C 1, 100 epochs, batch 1024)
and measures each at the start of training (untrained head) and at the end of DP training.

Columns in the output:
  feat_norm  mean length of the feature vector ||x||
  err        mean ||p - y||: how wrong the model is on these examples (0 = perfect)
  grad_norm  median per-example gradient norm
  clipped    share of examples whose gradient norm exceeds C (so it gets cut to length C)
  keep       mean of min(1, C / ||grad||): the share of each gradient that survives clipping.
             If `keep` differs between groups or classes, clipping is re-weighting them.

Example:
  python3 Models/DINOv2/clip_diagnostic.py --cache results_base/feats_dinov2-base_seed0.pt
"""
import argparse
import os
import sys
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinov2_fitz import GROUP_NAMES, LABELS, l2_normalize, train  # noqa: E402

CLASS_NAMES = list(LABELS)  # benign, malignant, non-neoplastic (index order)

SETTINGS = {
    "raw": dict(l2norm=False, optimizer="adamw", lr=1e-3, clip=1.0, epochs=50, batch_size=1024),
    "l2": dict(l2norm=True, optimizer="sgd", lr=3.0, clip=1.0, epochs=100, batch_size=1024),
}


@torch.no_grad()
def grad_norms(head, X, Y, device):
    p = head(X.to(device)).softmax(1).cpu()
    err = (p - F.one_hot(Y, len(CLASS_NAMES)).float()).norm(dim=1)
    xnorm = X.norm(dim=1)
    return err * torch.sqrt(xnorm ** 2 + 1), err, xnorm


def summarize(setting, stage, gnorm, err, xnorm, Y, G, C):
    keep = (C / gnorm).clamp(max=1.0)
    rows = []
    subsets = [("all", "all", torch.ones_like(Y, dtype=torch.bool))]
    subsets += [("group", n, G == k) for k, n in enumerate(GROUP_NAMES)]
    subsets += [("class", n, Y == k) for k, n in enumerate(CLASS_NAMES)]
    for by, name, m in subsets:
        rows.append({"setting": setting, "stage": stage, "by": by, "subset": name, "n": int(m.sum()),
                     "feat_norm": xnorm[m].mean().item(), "err": err[m].mean().item(),
                     "grad_norm": gnorm[m].median().item(),
                     "clipped": (gnorm[m] > C).float().mean().item(), "keep": keep[m].mean().item()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="feats_<model>_seed<k>.pt written by dinov2_fitz.py")
    ap.add_argument("--epsilon", type=float, default=8.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_l2")
    args = ap.parse_args()

    feats = torch.load(args.cache)
    X_raw, Y, G = feats["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name, s in SETTINGS.items():
        cfg = SimpleNamespace(**s, momentum=0.9, physical_batch=s["batch_size"], epsilon=args.epsilon,
                              delta=args.delta, seed=args.seed, class_weighted=False, workers=0)
        X = l2_normalize(X_raw) if cfg.l2norm else X_raw
        torch.manual_seed(args.seed)
        head = nn.Linear(X.shape[1], len(CLASS_NAMES)).to(device)
        rows += summarize(name, "start", *grad_norms(head, X, Y, device), Y, G, cfg.clip)
        print(f"training '{name}' at eps = {args.epsilon} ...")
        trained, _ = train(head, TensorDataset(X, Y), cfg, device, verbose=False)
        rows += summarize(name, "end", *grad_norms(trained, X, Y, device), Y, G, cfg.clip)

    df = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"clip_diagnostic_eps{args.epsilon}_seed{args.seed}.csv")
    df.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    cols = ["n", "feat_norm", "err", "grad_norm", "clipped", "keep"]
    for name in SETTINGS:
        for stage in ["start", "end"]:
            part = df[(df.setting == name) & (df.stage == stage)].set_index(["by", "subset"])[cols]
            print(f"\n=== {name} features, {stage} of training (C = {SETTINGS[name]['clip']}) ===")
            print(part.round(3).to_string())
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
