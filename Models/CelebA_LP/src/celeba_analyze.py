"""Summarise a celeba_sweep.py run: test metrics per share and eps, cost of privacy per gender, clipping stats.

usage: python -I src/celeba_analyze.py results/vits14_cls_fn_n20000
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

KEYS = {"bal": "bal_acc", "bal_F": "bal_acc_female", "bal_M": "bal_acc_male",
        "blond_M": "acc_male_blond", "blond_F": "acc_female_blond", "worst": "worst_group_acc"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--rule", default="auto", choices=["auto", "adj", "raw"],
                    help="adj = logit-adjusted argmax, raw = plain argmax; auto = raw for --recipe base runs")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(f"{a.dir}/*.json")):
        r = json.load(open(f))
        rule = a.rule if a.rule != "auto" else ("raw" if r["args"].get("recipe") == "base" else "adj")
        row = dict(share=str(r["share"]), male_frac=r["male_frac"], eps=r["eps"], lr=r["lr"], seed=r["seed"],
                   n_blond_male=r["n_blond_male"], rule=rule, val_bal=r["val"][f"{rule}_bal_acc"])
        row.update({k: r["test"][f"{rule}_{v}"] for k, v in KEYS.items()})
        for cell, s in (r["clip_stats"] or {}).items():
            row[f"clip_{cell}"] = s["clip_frac"]
            row[f"norm_{cell}"] = s["mean_norm"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no runs in {a.dir}")
    os.makedirs(f"{a.dir}/summary", exist_ok=True)
    pd.set_option("display.width", 200)

    # pick the lr per eps on val (natural share, seed 0)
    sel = df[(df.share == "nat") & (df.seed == 0)]
    if sel.lr.nunique() > 1:
        print("VAL balanced acc (natural share, seed 0):\n", sel.pivot_table(index="eps", columns="lr",
                                                                              values="val_bal").round(4))
    best_lr = sel.loc[sel.groupby("eps").val_bal.idxmax()].set_index("eps").lr.to_dict() if len(sel) else {}
    if best_lr:
        df = df[df.apply(lambda r: r.lr == best_lr.get(r.eps, r.lr), axis=1)]
        print("selected lr per eps:", best_lr)
    df.to_csv(f"{a.dir}/summary/runs.csv", index=False)

    order = sorted(df.share.unique(), key=lambda s: 1.0 if s == "nat" else float(s))
    main = df.groupby(["share", "eps"])[list(KEYS)].agg(["mean", "std"]).reindex(order, level=0)
    print(f"\nTEST (prediction rule: {', '.join(sorted(df.rule.unique()))}), mean/std over seeds:\n",
          main.round(3).to_string())
    main.to_csv(f"{a.dir}/summary/main_table.csv")

    ref = df[np.isinf(df.eps)].set_index(["share", "seed"])
    recs = []
    for (share, eps), sub in df[~np.isinf(df.eps)].groupby(["share", "eps"]):
        sub = sub.set_index(["share", "seed"])
        common = sub.index.intersection(ref.index)
        dF = ref.loc[common, "bal_F"].values - sub.loc[common, "bal_F"].values
        dM = ref.loc[common, "bal_M"].values - sub.loc[common, "bal_M"].values
        dBM = ref.loc[common, "blond_M"].values - sub.loc[common, "blond_M"].values
        recs.append(dict(share=share, eps=eps, n_seeds=len(common), delta_F=dF.mean(), delta_M=dM.mean(),
                         gap_M_minus_F=(dM - dF).mean(), gap_std=(dM - dF).std(ddof=1) if len(common) > 1 else np.nan,
                         delta_blond_M=dBM.mean()))
    delta = pd.DataFrame(recs)
    if not delta.empty:
        delta["share"] = pd.Categorical(delta.share, order, ordered=True)
        delta = delta.sort_values(["eps", "share"])
        print("\nCost of privacy per gender (paired by share and seed):\n", delta.round(3).to_string(index=False))
        delta.to_csv(f"{a.dir}/summary/delta.csv", index=False)

    clip_cols = [c for c in df.columns if c.startswith("clip_")]
    if clip_cols:
        clip = df[~np.isinf(df.eps)].groupby(["share", "eps"])[clip_cols].mean().reindex(order, level=0)
        print("\nFraction of per-sample gradients clipped (gender x label):\n", clip.round(2).to_string())
        clip.to_csv(f"{a.dir}/summary/clip_stats.csv")


if __name__ == "__main__":
    main()
