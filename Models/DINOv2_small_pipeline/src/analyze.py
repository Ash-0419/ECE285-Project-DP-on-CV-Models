"""Aggregate run JSONs into per-group tables, cost of privacy and bootstrap CIs.

usage: python src/analyze.py [results_dir ...] --out results/summary
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

GROUPS = ["I-II", "III-IV", "V-VI"]


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.json")):
            r = json.load(open(f))
            a = r["args"]
            row = {"run": r["run"], "rank": a["rank"], "eps": a["eps"], "seed": a["seed"],
                   # whole tuned config, not just the lr
                   "lr": (f'{a.get("opt", "adam")}:{a["lr"]:g}:lm{a.get("lora_lr_mult", 1.0):.3g}'
                          f':b{a.get("batch", 512)}{":fn" if a.get("feat_norm") else ""}'
                          f'{":pl" if a.get("clip_mode") == "per_layer" and a["rank"] > 0 else ""}'),
                   "v6frac": a.get("train_frac_v6"), "sigma": r["sigma"], "eps_spent": r["eps_spent"],
                   "time_min": r["train_time_s"] / 60, "file": f}
            for split in ["val", "test"]:
                m = r[split]
                row[f"{split}_bal"] = m["bal_acc_adj"]
                row[f"{split}_bal_raw"] = m["bal_acc_raw"]
                row[f"{split}_auroc"] = m["auroc_macro"]
                for g in GROUPS:
                    row[f"{split}_bal_{g}"] = m[f"bal_acc_adj_{g}"]
                    row[f"{split}_auroc_{g}"] = m[f"auroc_macro_{g}"]
                row[f"{split}_gap"] = max(m[f"bal_acc_adj_{g}"] for g in GROUPS) - min(
                    m[f"bal_acc_adj_{g}"] for g in GROUPS)
            if r["clip_stats"]:
                cs = r["clip_stats"]
                for g in GROUPS:
                    row[f"norm_first_{g}"] = cs[0][f"mean_norm_{g}"]
                    row[f"norm_last_{g}"] = cs[-1][f"mean_norm_{g}"]
                    row[f"clipfrac_mean_{g}"] = float(np.mean([c[f"clip_frac_{g}"] for c in cs]))
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_group_bal(npz, n_boot=1000, seed=0):
    d = np.load(npz)
    pred = (d["logits"] - d["log_prior"]).argmax(1)
    y, g = d["y"], d["g"]
    rng = np.random.RandomState(seed)
    out = {}
    for k, gn in enumerate(GROUPS):
        idx = np.where(g == k)[0]
        bs = []
        for _ in range(n_boot):
            b = rng.choice(idx, len(idx), replace=True)
            bs.append(balanced_accuracy_score(y[b], pred[b]))
        out[gn] = (np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", default=["results/lora"])
    ap.add_argument("--out", default="results/summary")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.dirs)
    if df.empty:
        print("no runs"); return
    df["eps_str"] = df.eps.map(lambda e: "inf" if not math.isfinite(e) else f"{e:g}")
    df.to_csv(f"{a.out}/all_runs.csv", index=False)
    main_runs = df[df.v6frac.isna()]

    # pick the lr on val, seed 0
    lr_tab = main_runs[main_runs.seed == 0].pivot_table(index=["rank", "eps_str"], columns="lr", values="val_bal")
    print("\nVAL balanced acc (seed 0) by lr:\n", lr_tab.round(4))
    best_lr = main_runs[main_runs.seed == 0].loc[
        main_runs[main_runs.seed == 0].groupby(["rank", "eps_str"]).val_bal.idxmax(), ["rank", "eps_str", "lr"]]
    best = main_runs.merge(best_lr, on=["rank", "eps_str", "lr"])

    # main table at the selected lr
    cols = ["test_bal"] + [f"test_bal_{g}" for g in GROUPS] + ["test_gap", "test_auroc"]
    agg = best.groupby(["rank", "eps_str", "lr"])[cols].agg(["mean", "std", "count"])
    print("\nTEST (selected lr), mean/std/n over seeds:\n", agg.round(4))
    agg.to_csv(f"{a.out}/main_table.csv")

    # cost of privacy: Bal_g(inf) - Bal_g(eps), paired by seed
    recs = []
    for r, sub in best.groupby("rank"):
        ref = sub[sub.eps_str == "inf"].set_index("seed")
        if ref.empty:
            continue
        for e, se in sub[sub.eps_str != "inf"].groupby("eps_str"):
            se = se.set_index("seed")
            seeds = sorted(set(se.index) & set(ref.index))
            rec = {"rank": r, "eps": e, "n_seeds": len(seeds)}
            for g in ["", *[f"_{g}" for g in GROUPS]]:
                dlt = ref.loc[seeds, f"test_bal{g}"].values - se.loc[seeds, f"test_bal{g}"].values
                rec[f"delta{g or '_all'}_mean"] = dlt.mean()
                rec[f"delta{g or '_all'}_std"] = dlt.std(ddof=1) if len(dlt) > 1 else float("nan")
            recs.append(rec)
    delta = pd.DataFrame(recs)
    if not delta.empty:
        print("\nCost of privacy Delta_g (test, seed-matched):\n", delta.round(4).to_string(index=False))
        delta.to_csv(f"{a.out}/delta.csv", index=False)

    # bootstrap CIs (seed 0), mostly to see how noisy the small V-VI group is
    ci_rows = []
    for _, row in best[best.seed == 0].iterrows():
        npz = row.file.replace(".json", "_test.npz")
        if os.path.exists(npz):
            ci = bootstrap_group_bal(npz)
            ci_rows.append({"rank": row["rank"], "eps": row.eps_str,
                            **{f"ci_{g}": f"[{lo:.3f}, {hi:.3f}]" for g, (lo, hi) in ci.items()},
                            **{f"ciw_{g}": hi - lo for g, (lo, hi) in ci.items()}})
    if ci_rows:
        ci_df = pd.DataFrame(ci_rows)
        print("\nBootstrap 95% CI (seed 0):\n", ci_df.to_string(index=False))
        ci_df.to_csv(f"{a.out}/bootstrap_ci.csv", index=False)

    # gradient norm diagnostics
    dp = best[best.eps_str != "inf"]
    if "norm_first_I-II" in dp:
        diag = dp.groupby(["rank", "eps_str"])[[f"norm_first_{g}" for g in GROUPS] + [f"norm_last_{g}" for g in GROUPS]
                                               + [f"clipfrac_mean_{g}" for g in GROUPS]].mean()
        print("\nPer-sample grad-norm diagnostics:\n", diag.round(3))
        diag.to_csv(f"{a.out}/grad_diag.csv")

    # imbalance sweep
    sweep = df[df.v6frac.notna()]
    if not sweep.empty:
        st = sweep.groupby(["rank", "eps_str", "v6frac"])[cols].agg(["mean", "std", "count"])
        print("\nImbalance sweep:\n", st.round(4))
        st.to_csv(f"{a.out}/imbalance_sweep.csv")


if __name__ == "__main__":
    main()
