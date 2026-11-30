"""Extract frozen DINOv2 ViT-S and ViT-B features for all of CelebA.

Saves [CLS | mean patch] per image, so the probe can use CLS alone or both.
Writes meta.csv, feats_vits14.npy and feats_vitb14.npy to --out.

usage: python -I src/celeba_features.py --raw celeba_raw/img_align+identity+attr --out cache/celeba [--gpu 0]
"""
import argparse
import glob
import io
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import timm
import torch
from PIL import Image

BACKBONES = {"vits14": "vit_small_patch14_dinov2.lvd142m", "vitb14": "vit_base_patch14_dinov2.lvd142m"}
SPLITS = ["train", "valid", "test"]


def decode(b):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="celeba_raw/img_align+identity+attr")
    ap.add_argument("--out", default="cache/celeba")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mem_frac", type=float, default=0.25, help="cap on this process's GPU memory share")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = [(s, f) for s in SPLITS for f in sorted(glob.glob(f"{a.raw}/{s}-*.parquet"))]
    assert files, f"no parquet files under {a.raw}"
    n_total = sum(pq.ParquetFile(f).metadata.num_rows for _, f in files)
    print(f"{len(files)} files, {n_total} images", flush=True)

    pool = Pool(a.workers)  # fork the decoders before CUDA is initialised
    dev = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_per_process_memory_fraction(a.mem_frac, dev)
    models = {k: timm.create_model(v, pretrained=True, num_classes=0, img_size=224).eval().to(dev)
              for k, v in BACKBONES.items()}
    feats = {k: np.lib.format.open_memmap(f"{a.out}/feats_{k}.npy.tmp", mode="w+", dtype=np.float16,
                                          shape=(n_total, 2 * m.num_features)) for k, m in models.items()}
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    meta, row, t0 = [], 0, time.time()
    with pool:
        for split, f in files:
            pf = pq.ParquetFile(f)
            for rb in pf.iter_batches(batch_size=a.batch, columns=["image", "Blond_Hair", "Male", "celeb_id"]):
                d = rb.to_pydict()
                imgs = np.stack(pool.map(decode, [im["bytes"] for im in d["image"]], chunksize=8))
                x = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for k, m in models.items():
                        tok = m.forward_features(x).float()  # [B, 1 + n_patches, D]
                        z = torch.cat([tok[:, 0], tok[:, m.num_prefix_tokens:].mean(1)], 1)
                        feats[k][row:row + len(imgs)] = z.cpu().numpy().astype(np.float16)
                meta += [(split, row + i, int(b), int(g), int(c))
                         for i, (b, g, c) in enumerate(zip(d["Blond_Hair"], d["Male"], d["celeb_id"]))]
                row += len(imgs)
                if (row // a.batch) % 50 == 0:
                    el = time.time() - t0
                    print(f"{row}/{n_total} images, {el / 60:.1f} min, eta {(n_total - row) * el / row / 60:.1f} min",
                          flush=True)
    assert row == n_total
    for k, mm in feats.items():
        mm.flush()
        del mm
        os.replace(f"{a.out}/feats_{k}.npy.tmp", f"{a.out}/feats_{k}.npy")
    pd.DataFrame(meta, columns=["split", "row", "Blond_Hair", "Male", "celeb_id"]).to_csv(f"{a.out}/meta.csv",
                                                                                       index=False)
    print(f"done: {row} images in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
