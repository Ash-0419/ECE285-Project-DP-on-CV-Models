"""DP-SGD fine-tuning of DINOv2 ViT-S/14 on Fitzpatrick17k, LoRA (--rank > 0) or linear probe (--rank 0).

Writes <out>/<run>.json with per-group metrics and clipping stats, and <out>/<run>_test.npz with test logits.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

GROUPS = ["I-II", "III-IV", "V-VI"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _register_amp_safe_linear_grad_sampler():
    # Opacus' default Linear grad sampler breaks under bf16 autocast, so do it in fp32
    from opacus.grad_sample import register_grad_sampler

    @register_grad_sampler(nn.Linear)
    def _linear_gs(layer, activations, backprops):
        act, bp = activations[0].float(), backprops.float()
        ret = {}
        if layer.weight.requires_grad:
            ret[layer.weight] = torch.einsum("n...i,n...j->nij", bp, act)
        if layer.bias is not None and layer.bias.requires_grad:
            ret[layer.bias] = torch.einsum("n...k->nk", bp)
        return ret


class LoRALinear(nn.Module):
    # frozen base layer + low-rank update; A and B are plain Linears so Opacus can handle them

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * self.lora_B(self.lora_A(x))


class Net(nn.Module):
    def __init__(self, rank: int, alpha: float, n_classes: int = 3, feat_norm: bool = False):
        super().__init__()
        # raw CLS features have norm ~49, so the head gradient eats the whole clip budget
        self.feat_norm = feat_norm
        self.backbone = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                          num_classes=0, img_size=224)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if rank > 0:
            for blk in self.backbone.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, rank, alpha)
                blk.attn.proj = LoRALinear(blk.attn.proj, rank, alpha)
        self.head = nn.Linear(self.backbone.num_features, n_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        f = self.backbone(x)
        if self.feat_norm:
            f = F.normalize(f, dim=-1)
        return self.head(f)


def to_input(imgs_u8, device, flip):
    x = imgs_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    if flip:
        m = torch.rand(x.shape[0], device=device) < 0.5
        x = torch.where(m.view(-1, 1, 1, 1), x.flip(3), x)
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict(model, images, idx, device, amp, bs=128):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x = to_input(images[idx[i:i + bs]], device, flip=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def metrics(logits, y, g, log_prior):
    # "adj" = logit-adjusted argmax (logits - log prior), "raw" = plain argmax
    res = {}
    for name, pred in [("adj", (logits - log_prior).argmax(1)), ("raw", logits.argmax(1))]:
        res[f"bal_acc_{name}"] = balanced_accuracy_score(y, pred)
        res[f"acc_{name}"] = float((pred == y).mean())
        for k, gn in enumerate(GROUPS):
            m = g == k
            res[f"bal_acc_{name}_{gn}"] = balanced_accuracy_score(y[m], pred[m])
            res[f"acc_{name}_{gn}"] = float((pred[m] == y[m]).mean())
    p = torch.softmax(torch.from_numpy(logits), 1).numpy()
    res["auroc_macro"] = roc_auc_score(y, p, multi_class="ovr", average="macro")
    for k, gn in enumerate(GROUPS):
        m = g == k
        res[f"auroc_macro_{gn}"] = roc_auc_score(y[m], p[m], multi_class="ovr", average="macro")
    return {k: float(v) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results/lora")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default = rank)")
    ap.add_argument("--eps", type=float, default=8.0, help="target epsilon; inf = non-private")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512, help="expected logical batch size")
    ap.add_argument("--phys", type=int, default=32, help="physical batch size")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--opt", choices=["adam", "sgd"], default="adam")
    ap.add_argument("--clip_mode", choices=["flat", "per_layer"], default="flat")
    ap.add_argument("--head_share", type=float, default=0.5, help="per_layer: share of clip^2 for the head")
    ap.add_argument("--lora_lr_mult", type=float, default=1.0, help="LoRA lr = lr * this (head uses lr)")
    ap.add_argument("--feat_norm", action="store_true", help="L2-normalise backbone features before the head")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_frac_v6", type=float, default=None,
                    help="imbalance sweep: subsample V-VI so it makes up this fraction of train")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--mem_frac", type=float, default=0.16, help="cap on this process's GPU memory share")
    ap.add_argument("--tag", default="")
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after this many steps")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    amp = not a.no_amp
    private = math.isfinite(a.eps)
    alpha = a.alpha if a.alpha is not None else float(max(a.rank, 1))

    df = pd.read_csv(f"{a.cache}/splits.csv")
    images = torch.from_numpy(np.load(f"{a.cache}/images_224.npy", mmap_mode="r")[:])
    y_all = df.y.values
    g_all = df.group.values
    tr = np.where(df.split == "train")[0]
    va = np.where(df.split == "val")[0]
    te = np.where(df.split == "test")[0]
    if a.train_frac_v6 is not None:  # subsample V-VI only
        rng = np.random.RandomState(1000 + a.seed)
        base = tr[g_all[tr] != 2]
        v6 = tr[g_all[tr] == 2]
        n_keep = int(round(a.train_frac_v6 * len(base) / (1 - a.train_frac_v6)))
        n_keep = min(n_keep, len(v6))
        keep = []
        for c in range(3):
            vc = v6[y_all[v6] == c]
            keep.append(rng.choice(vc, max(1, int(round(n_keep * len(vc) / len(v6)))), replace=False))
        tr = np.sort(np.concatenate([base] + keep))
    n_train = len(tr)
    prior = np.bincount(y_all[tr], minlength=3) / n_train
    log_prior = np.log(prior)

    model = Net(a.rank, alpha, feat_norm=a.feat_norm).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")]
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
    groups = [{"params": head_p, "lr": a.lr}]
    if lora_p:
        groups.append({"params": lora_p, "lr": a.lr * a.lora_lr_mult})
    if a.opt == "adam":
        optimizer = torch.optim.Adam(groups, lr=a.lr)
    else:
        optimizer = torch.optim.SGD(groups, lr=a.lr, momentum=0.9)

    tr_t = torch.from_numpy(tr)
    dataset = torch.utils.data.TensorDataset(tr_t, torch.from_numpy(y_all[tr]))
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch, shuffle=True, drop_last=False,
                                         generator=torch.Generator().manual_seed(a.seed))
    noise = 0.0
    clip_stats = []
    if private:
        from opacus import PrivacyEngine
        from opacus.utils.batch_memory_manager import BatchMemoryManager
        _register_amp_safe_linear_grad_sampler()
        engine = PrivacyEngine(accountant="prv")
        clip_kw = {"max_grad_norm": a.clip}
        if a.clip_mode == "per_layer" and lora_p:
            # split clip^2 between head and LoRA so the total norm is still a.clip
            hs = a.head_share * a.clip ** 2
            c_head = [math.sqrt(hs * 0.8), math.sqrt(hs * 0.2)]  # head weight, head bias
            c_lora = [math.sqrt((a.clip ** 2 - hs) / len(lora_p))] * len(lora_p)
            clip_kw = {"max_grad_norm": c_head + c_lora, "clipping": "per_layer"}
        model, optimizer, loader = engine.make_private_with_epsilon(
            module=model, optimizer=optimizer, data_loader=loader, target_epsilon=a.eps,
            target_delta=a.delta, epochs=a.epochs, poisson_sampling=True, **clip_kw)
        noise = optimizer.noise_multiplier

    steps_per_epoch = math.ceil(n_train / a.batch)
    total_steps = steps_per_epoch * a.epochs
    warmup = max(1, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))

    run = (f"r{a.rank}_eps{'inf' if not private else f'{a.eps:g}'}_{'' if a.opt == 'adam' else 'sgd_'}lr{a.lr:g}_s{a.seed}" + ("_fn" if a.feat_norm else "")
           + (f"_lm{a.lora_lr_mult:g}" if a.lora_lr_mult != 1.0 else "")
           + ("_pl" if a.clip_mode == "per_layer" and a.rank > 0 else "") + (f"_b{a.batch}" if a.batch != 512 else "")
           + (f"_v6frac{a.train_frac_v6:g}" if a.train_frac_v6 is not None else "") + a.tag)
    os.makedirs(a.out, exist_ok=True)
    print(f"[{run}] n_train={n_train} trainable={n_params} sigma={noise:.3f} steps={total_steps}", flush=True)

    t0 = time.time()
    step = 0
    done = False
    for ep in range(a.epochs):
        model.train()
        # grad norm stats, indexed [skin group, class]
        gsum = np.zeros((3, 3)); gclip = np.zeros((3, 3)); gcnt = np.zeros((3, 3))
        if private:
            ctx = BatchMemoryManager(data_loader=loader, max_physical_batch_size=a.phys, optimizer=optimizer)
            it = ctx.__enter__()
        else:
            it = loader
        ep_loss, ep_n = 0.0, 0
        for idx, yb in it:
            if private:
                if len(idx) == 0:
                    optimizer.zero_grad(set_to_none=True)
                    continue
                x = to_input(images[idx], device, flip=True)
                yb = yb.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    logits = model(x)
                loss = F.cross_entropy(logits.float(), yb)
                loss.backward()
                # per-sample norms before clipping
                sq = 0.0
                for p in params:
                    gs = p.grad_sample
                    if gs.dtype != torch.float32:
                        gs = gs.float()
                        p.grad_sample = gs
                    sq = sq + gs.reshape(gs.shape[0], -1).pow(2).sum(1)
                norms = sq.sqrt().detach().cpu().numpy()
                gb, cb = g_all[idx.numpy()], y_all[idx.numpy()]
                np.add.at(gsum, (gb, cb), norms)
                np.add.at(gclip, (gb, cb), (norms > a.clip).astype(np.float64))
                np.add.at(gcnt, (gb, cb), 1.0)
                stepped = not optimizer._check_skip_next_step(pop_next=False)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if stepped:
                    sched.step(); step += 1
            else:
                optimizer.zero_grad(set_to_none=True)
                for j in range(0, len(idx), a.phys):
                    sub = idx[j:j + a.phys]
                    x = to_input(images[sub], device, flip=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                        logits = model(x)
                    loss = F.cross_entropy(logits.float(), yb[j:j + a.phys].to(device), reduction="sum") / len(idx)
                    loss.backward()
                optimizer.step(); sched.step(); step += 1
                loss = loss * len(idx) / max(1, len(sub))
            ep_loss += float(loss) * len(idx); ep_n += len(idx)
            if a.max_steps and step >= a.max_steps:
                done = True
                break
        if private:
            ctx.__exit__(None, None, None)
            clip_stats.append({"epoch": ep,
                               **{f"mean_norm_{GROUPS[k]}": gsum[k].sum() / max(1, gcnt[k].sum()) for k in range(3)},
                               **{f"clip_frac_{GROUPS[k]}": gclip[k].sum() / max(1, gcnt[k].sum()) for k in range(3)},
                               "norm_sum_gc": gsum.tolist(), "clip_cnt_gc": gclip.tolist(), "cnt_gc": gcnt.tolist()})
        msg = f"[{run}] ep {ep} loss {ep_loss / max(1, ep_n):.4f} t={time.time() - t0:.0f}s"
        if private:
            cs = clip_stats[-1]
            msg += " norm " + "/".join(f"{cs[f'mean_norm_{g}']:.2f}" for g in GROUPS)
            msg += " clip " + "/".join(f"{cs[f'clip_frac_{g}']:.2f}" for g in GROUPS)
        print(msg, flush=True)
        if done:
            break

    eps_spent = engine.get_epsilon(a.delta) if private else float("inf")
    va_logits = predict(model, images, va, device, amp)
    te_logits = predict(model, images, te, device, amp)
    res = {
        "run": run, "args": vars(a), "n_train": n_train, "n_trainable": n_params, "sigma": noise,
        "eps_spent": eps_spent, "train_time_s": time.time() - t0, "steps": step,
        "train_group_counts": np.bincount(g_all[tr], minlength=3).tolist(),
        "val": metrics(va_logits, y_all[va], g_all[va], log_prior),
        "test": metrics(te_logits, y_all[te], g_all[te], log_prior),
        "clip_stats": clip_stats,
    }
    with open(f"{a.out}/{run}.json", "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(f"{a.out}/{run}_test.npz", logits=te_logits, y=y_all[te], g=g_all[te], idx=te,
                        log_prior=log_prior)
    t = res["test"]
    print(f"[{run}] DONE eps={eps_spent:.2f} test bal_acc={t['bal_acc_adj']:.4f} "
          + " ".join(f"{gn}={t[f'bal_acc_adj_{gn}']:.4f}" for gn in GROUPS), flush=True)


if __name__ == "__main__":
    main()
