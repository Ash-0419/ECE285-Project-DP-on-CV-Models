"""Make the 70/15/15 Fitzpatrick17k split (cache/splits.csv) and a 224px image cache (cache/images_224.npy).

group: 0 = I-II, 1 = III-IV, 2 = V-VI.  y: 0 = benign, 1 = malignant, 2 = non-neoplastic.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

LABELS = {"benign": 0, "malignant": 1, "non-neoplastic": 2}


def load_img(path, size=224):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="meta/fitzpatrick17k.csv")
    ap.add_argument("--img_dir", default="fitzpatrick17k/data/finalfitz17k")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    df = df[df.fitzpatrick_scale > 0].reset_index(drop=True)  # drop the 565 with unknown skin type
    df["fitz"] = df.fitzpatrick_scale.astype(int)
    df["group"] = ((df.fitz - 1) // 2).astype(int)
    df["y"] = df.three_partition_label.map(LABELS).astype(int)

    # stratify by skin type x condition, falling back to group x 3-way label for tiny strata
    key = df.fitz.astype(str) + "|" + df.label
    small = key.map(key.value_counts()) < 7
    key[small] = "g" + df.group.astype(str) + "|" + df.three_partition_label
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=key, random_state=a.seed)
    key_rest = key.iloc[rest]
    small = key_rest.map(key_rest.value_counts()) < 2
    key_rest[small] = "g" + df.group.iloc[rest][small].astype(str) + "|" + df.three_partition_label.iloc[rest][small]
    va, te = train_test_split(rest, test_size=0.50, stratify=key_rest, random_state=a.seed)
    df["split"] = ""
    df.loc[tr, "split"], df.loc[va, "split"], df.loc[te, "split"] = "train", "val", "test"

    cols = ["md5hash", "fitz", "group", "y", "label", "three_partition_label", "split"]
    df[cols].to_csv(f"{a.out}/splits.csv", index=False)
    print(pd.crosstab([df.split, df.group], df.y, margins=True))

    paths = [f"{a.img_dir}/{h}.jpg" for h in df.md5hash]
    arr = np.lib.format.open_memmap(f"{a.out}/images_224.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(df), 224, 224, 3))
    with ThreadPoolExecutor(16) as ex:
        for i, im in enumerate(ex.map(load_img, paths, chunksize=64)):
            arr[i] = im
    arr.flush()
    print("cached", arr.shape)


if __name__ == "__main__":
    main()
