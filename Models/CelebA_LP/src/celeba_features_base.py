"""CelebA features extracted the same way as Models/DINOv2/dinov2_fitz.py (HF dinov2-base, [CLS | mean patch]).

Needs cache/celeba/meta.csv from celeba_features.py first; rows follow the same order.

usage: python -I src/celeba_features_base.py --gpu 0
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
import torch
from PIL import Image
from torchvision import transforms

SPLITS = ["train", "valid", "test"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
RESIZE_CROP = transforms.Compose([  # dinov2_fitz.py's eval transform; normalising happens on the GPU
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
])


def decode(b):
    return np.asarray(RESIZE_CROP(Image.open(io.BytesIO(b)).convert("RGB")), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="celeba_raw/img_align+identity+attr")
    ap.add_argument("--out", default="cache/celeba")
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mem_frac", type=float, default=0.15, help="cap on this process's GPU memory share")
    a = ap.parse_args()
    meta = pd.read_csv(f"{a.out}/meta.csv")

    files = [(s, f) for s in SPLITS for f in sorted(glob.glob(f"{a.raw}/{s}-*.parquet"))]
    n_total = sum(pq.ParquetFile(f).metadata.num_rows for _, f in files)
    assert n_total == len(meta), (n_total, len(meta))

    pool = Pool(a.workers)  # fork the decoders before CUDA is initialised
    from transformers import Dinov2Model
    dev = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_per_process_memory_fraction(a.mem_frac, dev)
    backbone = Dinov2Model.from_pretrained(a.model).to(dev).eval()
    dim = backbone.config.hidden_size
    name = f"feats_hf_{a.model.split('/')[-1]}"
    feats = np.lib.format.open_memmap(f"{a.out}/{name}.npy.tmp", mode="w+", dtype=np.float32,
                                      shape=(n_total, 2 * dim))
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    row, t0 = 0, time.time()
    with pool:
        for split, f in files:
            for rb in pq.ParquetFile(f).iter_batches(batch_size=a.batch, columns=["image", "Blond_Hair", "Male"]):
                d = rb.to_pydict()
                n = len(d["Male"])
                ref = meta.iloc[row:row + n]
                assert (ref.split.values == split).all() and (ref.Male.values == d["Male"]).all() \
                    and (ref.Blond_Hair.values == d["Blond_Hair"]).all(), f"row order mismatch at {row}"
                imgs = np.stack(pool.map(decode, [im["bytes"] for im in d["image"]], chunksize=8))
                x = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(pixel_values=x).last_hidden_state
                feats[row:row + n] = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1).float().cpu().numpy()
                row += n
                if (row // a.batch) % 100 == 0:
                    el = time.time() - t0
                    print(f"{row}/{n_total} images, {el / 60:.1f} min, eta {(n_total - row) * el / row / 60:.1f} min",
                          flush=True)
    assert row == n_total
    feats.flush()
    del feats
    os.replace(f"{a.out}/{name}.npy.tmp", f"{a.out}/{name}.npy")
    print(f"done: {row} images in {(time.time() - t0) / 60:.1f} min -> {a.out}/{name}.npy", flush=True)


if __name__ == "__main__":
    main()
