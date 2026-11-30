"""CelebA imbalance sweep: DP linear probe for blond hair, varying the share of men in a fixed-size train set.

The same (share, seed) sample is used at every epsilon, so the cost of privacy is a paired difference.
--recipe ours uses the DINOv2-small pipeline's LP setup; --recipe base matches Models/DINOv2/dinov2_fitz.py.
Finished runs are skipped, so the sweep can be resumed.

usage: python -I src/celeba_sweep.py --shares 0.01,0.02,0.05,0.1,0.2,nat --eps 1,3,8,inf --seeds 0,1,2 --lrs 0.1
       python -I src/celeba_sweep.py --recipe base --seeds 0,1,2,3,4
"""
import argparse
import itertools
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
GROUPS = ["female", "male"]


def floats(s):
    return [float(x) for x in s.split(",")]


def sample_train(meta_tr, n_train, share, seed):
    # blond rate within each gender stays at its natural value
    male = meta_tr.Male.values == 1
    p = male.mean() if share == "nat" else float(share)
    n_g = {1: int(round(p * n_train))}
    n_g[0] = n_train - n_g[1]
    rng = np.random.RandomState(seed * 100003 + int(round(p * 1e4)))
    idx = []
    for g in (0, 1):
        in_g = np.where(male == (g == 1))[0]
        blond = meta_tr.Blond_Hair.values[in_g] == 1
        n_b = int(round(n_g[g] * blond.mean()))
        for cells, n in ((in_g[blond], n_b), (in_g[~blond], n_g[g] - n_b)):
            assert n <= len(cells), f"not enough images for share={share} (need {n}, have {len(cells)})"
            idx.append(rng.choice(cells, n, replace=False))
    return np.concatenate(idx), p


def metrics(logits, y, g, log_prior):
    out = {}
    for rule, pred in (("adj", (logits - log_prior).argmax(1)), ("raw", logits.argmax(1))):
        ok = pred == y
        out[f"{rule}_acc"] = ok.mean()
        out[f"{rule}_bal_acc"] = np.mean([ok[y == c].mean() for c in (0, 1)])
        cells = {}
        for k, gn in enumerate(GROUPS):
            in_g = g == k
            out[f"{rule}_acc_{gn}"] = ok[in_g].mean()
            out[f"{rule}_bal_acc_{gn}"] = np.mean([ok[in_g & (y == c)].mean() for c in (0, 1)])
            for c, cn in ((0, "notblond"), (1, "blond")):
                cells[f"{gn}_{cn}"] = ok[in_g & (y == c)].mean()
                out[f"{rule}_acc_{gn}_{cn}"] = cells[f"{gn}_{cn}"]
        out[f"{rule}_worst_group_acc"] = min(cells.values())
    return {k: float(v) for k, v in out.items()}


def run(X, y, g, tr, va, te, eps, lr, seed, a):
    torch.manual_seed(seed)
    Xtr, ytr, gtr = X[torch.from_numpy(tr)], torch.from_numpy(y[tr]), torch.from_numpy(g[tr])
    model = nn.Linear(X.shape[1], 2)
    if a.recipe == "ours":
        nn.init.zeros_(model.weight); nn.init.zeros_(model.bias)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:  # same as dinov2_fitz.py
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr, gtr), batch_size=a.batch,
                                         shuffle=True)
    private = math.isfinite(eps)
    sigma, eps_spent, engine = 0.0, float("inf"), None
    if private:
        from opacus import PrivacyEngine
        engine = PrivacyEngine(accountant="prv")
        model, opt, loader = engine.make_private_with_epsilon(
            module=model, optimizer=opt, data_loader=loader, target_epsilon=eps, target_delta=a.delta,
            epochs=a.epochs, max_grad_norm=a.clip)
        sigma = opt.noise_multiplier
    total = math.ceil(len(tr) / a.batch) * a.epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))) \
        if a.recipe == "ours" else None
    # per-sample grad norms by gender x label, before clipping
    norm_sum, clip_cnt, cnt = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))
    for _ in range(a.epochs):
        for xb, yb, gb in loader:
            if len(xb) == 0:
                continue
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            if private:
                lin = model._module
                n = (lin.weight.grad_sample.flatten(1).pow(2).sum(1) + lin.bias.grad_sample.pow(2).sum(1)).sqrt()
                n, gi, yi = n.detach().numpy(), gb.numpy(), yb.numpy()
                np.add.at(norm_sum, (gi, yi), n)
                np.add.at(clip_cnt, (gi, yi), (n > a.clip).astype(float))
                np.add.at(cnt, (gi, yi), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
    if private:
        eps_spent = engine.get_epsilon(a.delta)
    lin = model._module if private else model
    log_prior = np.log(np.bincount(y[tr], minlength=2) / len(tr))
    with torch.no_grad():
        lv, lt = lin(X[torch.from_numpy(va)]).numpy(), lin(X[torch.from_numpy(te)]).numpy()
    clip_stats = {f"{gn}_{cn}": {"n": float(cnt[i, j]),
                                 "mean_norm": float(norm_sum[i, j] / max(cnt[i, j], 1)),
                                 "clip_frac": float(clip_cnt[i, j] / max(cnt[i, j], 1))}
                  for i, gn in enumerate(GROUPS) for j, cn in enumerate(("notblond", "blond"))} if private else None
    return dict(sigma=float(sigma), eps_spent=float(eps_spent), val=metrics(lv, y[va], g[va], log_prior),
                test=metrics(lt, y[te], g[te], log_prior), clip_stats=clip_stats), lt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="ours", choices=["ours", "base"],
                    help="base = Models/DINOv2/dinov2_fitz.py linear-probe recipe (overrides backbone/rep/norm/"
                         "optimiser; default epochs 50, batch 1024, lr 1e-3)")
    ap.add_argument("--data", default="cache/celeba")
    ap.add_argument("--backbone", default="vits14", choices=["vits14", "vitb14"], help="ignored with --recipe base")
    ap.add_argument("--rep", default="cls", choices=["cls", "cls_mean"],
                    help="cls = CLS token (our Fitzpatrick pipeline); cls_mean = CLS + mean patch (as in dinov2_fitz.py)")
    ap.add_argument("--no_feat_norm", action="store_true", help="skip L2 feature normalisation")
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--shares", default="0.01,0.02,0.05,0.1,0.2,nat", help="male share of the training set")
    ap.add_argument("--eps", default="1,3,8,inf")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lrs", default=None,
                    help="one value, or one per --eps entry (eps:lr pairs, e.g. 1:0.03,8:0.1); "
                         "default 0.1 (ours) / 0.001 (base)")
    ap.add_argument("--epochs", type=int, default=None, help="default 20 (ours) / 50 (base)")
    ap.add_argument("--batch", type=int, default=None, help="default 512 (ours) / 1024 (base)")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    base = a.recipe == "base"
    for k, d_ours, d_base in (("lrs", "0.1", "0.001"), ("epochs", 20, 50), ("batch", 512, 1024)):
        if getattr(a, k) is None:
            setattr(a, k, d_base if base else d_ours)
    if base:
        a.backbone, a.rep, a.no_feat_norm = "hf_dinov2-base", "cls_mean", True
    fn = not a.no_feat_norm
    out = a.out or (f"results/dinov2_base_n{a.n_train}" if base else
                    f"results/{a.backbone}_{a.rep}{'_fn' if fn else ''}_n{a.n_train}")
    os.makedirs(out, exist_ok=True)

    meta = pd.read_csv(f"{a.data}/meta.csv")
    F_all = np.load(f"{a.data}/feats_{a.backbone}.npy", mmap_mode="r")
    d = F_all.shape[1] // 2
    X = torch.from_numpy(np.asarray(F_all[:, :d] if a.rep == "cls" else F_all[:], dtype=np.float32))
    if fn:
        X = F.normalize(X, dim=-1)
    y, g = meta.Blond_Hair.values.astype(np.int64), meta.Male.values.astype(np.int64)
    rows = {s: meta.row.values[meta.split.values == s] for s in ("train", "valid", "test")}
    meta_tr = meta.iloc[rows["train"]].reset_index(drop=True)

    eps_list = [float(e) for e in a.eps.split(",")]
    if ":" in a.lrs:
        lr_of = {float(k): [float(v)] for k, v in (p.split(":") for p in a.lrs.split(","))}
    else:
        lr_of = {e: floats(a.lrs) for e in eps_list}
    shares = [s if s == "nat" else float(s) for s in a.shares.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = [(s, e, lr, sd) for s, sd, e in itertools.product(shares, seeds, eps_list) for lr in lr_of[e]]
    print(f"{len(jobs)} runs -> {out}", flush=True)
    for share, eps, lr, seed in jobs:
        name = f"m{share}_eps{eps:g}_lr{lr:g}_s{seed}"
        if os.path.exists(f"{out}/{name}.json"):
            continue
        t0 = time.time()
        tr_local, p = sample_train(meta_tr, a.n_train, share, seed)
        tr = rows["train"][tr_local]
        res, test_logits = run(X, y, g, tr, rows["valid"], rows["test"], eps, lr, seed, a)
        res.update(run=name, share=share, male_frac=float(p), n_male=int(g[tr].sum()),
                   n_blond_male=int(((g[tr] == 1) & (y[tr] == 1)).sum()), eps=eps, lr=lr, seed=seed,
                   args=vars(a), feat_norm=fn, time_s=time.time() - t0)
        json.dump(res, open(f"{out}/{name}.json", "w"), indent=1)
        np.savez_compressed(f"{out}/{name}_test.npz", logits=test_logits.astype(np.float32))
        t, r = res["test"], "raw" if base else "adj"
        print(f"{name:32s} val {res['val'][f'{r}_bal_acc']:.4f} | test {t[f'{r}_bal_acc']:.4f} "
              f"F={t[f'{r}_bal_acc_female']:.4f} M={t[f'{r}_bal_acc_male']:.4f} "
              f"blondM={t[f'{r}_acc_male_blond']:.3f} worst={t[f'{r}_worst_group_acc']:.3f} "
              f"({res['time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
