"""Quick DP linear probe on cached DINOv2 features (CPU), same DP setup as train_lora.py.
We used it to sanity-check results and pick the head lr.

usage: python src/lp_features.py --eps 8 --lr 3e-2 [--feat_norm] [--seed 0]
"""
import argparse
import math
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")
GROUPS = ["I-II", "III-IV", "V-VI"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--feat_norm", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)

    df = pd.read_csv("cache/splits.csv")
    X = torch.from_numpy(np.load("cache/feats_vits14.npy"))
    if a.feat_norm:
        X = F.normalize(X, dim=-1)
    y = torch.from_numpy(df.y.values)
    g = df.group.values
    tr, va, te = [np.where(df.split == s)[0] for s in ["train", "val", "test"]]
    log_prior = np.log(np.bincount(df.y.values[tr], minlength=3) / len(tr))

    model = nn.Linear(X.shape[1], 3)
    nn.init.zeros_(model.weight); nn.init.zeros_(model.bias)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X[tr], y[tr]), batch_size=a.batch,
                                         shuffle=True)
    private = math.isfinite(a.eps)
    if private:
        from opacus import PrivacyEngine
        eng = PrivacyEngine(accountant="prv")
        model, opt, loader = eng.make_private_with_epsilon(module=model, optimizer=opt, data_loader=loader,
                                                           target_epsilon=a.eps, target_delta=1e-5,
                                                           epochs=a.epochs, max_grad_norm=1.0)
    total = math.ceil(len(tr) / a.batch) * a.epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    for _ in range(a.epochs):
        for xb, yb in loader:
            if len(xb) == 0:
                continue
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step(); sched.step()

    with torch.no_grad():
        out = []
        for idx in [va, te]:
            pred = (model(X[idx]).numpy() - log_prior).argmax(1)
            yt = df.y.values[idx]
            out.append([balanced_accuracy_score(yt, pred)] +
                       [balanced_accuracy_score(yt[g[idx] == k], pred[g[idx] == k]) for k in range(3)])
    tag = f"LP eps={a.eps:g} lr={a.lr:g} fn={int(a.feat_norm)} seed={a.seed}"
    print(f"{tag:40s} val {out[0][0]:.4f} | test {out[1][0]:.4f} "
          + " ".join(f"{gn}={v:.4f}" for gn, v in zip(GROUPS, out[1][1:])), flush=True)


if __name__ == "__main__":
    main()
