"""Run Models/DINOv2/dinov2_fitz.py unchanged, with a cap on GPU memory (our GPUs were shared).
Everything after `--` is passed through to dinov2_fitz.py.

--fixed_split CSV   use one fixed split (md5hash,split) instead of a new split per seed
--freeze_lora       ablation: LoRA recipe with the LoRA weights frozen, so only the head trains

usage: python -I src/run_dinov2_fitz.py --gpu 1 --mem_frac 0.2 -- --method lora --model facebook/dinov2-base \
           --epsilon 8 --seed 0 --csv meta/fitzpatrick17k.csv --img-dir fitzpatrick17k/data/finalfitz17k \
           --out results/fitz_dinov2_base/lora
"""
import argparse
import importlib.util
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "..", "DINOv2", "dinov2_fitz.py")

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--mem_frac", type=float, default=0.2)
ap.add_argument("--script", default=SCRIPT)
ap.add_argument("--fixed_split", default=None, help="CSV with md5hash,split; replaces the per-seed split")
ap.add_argument("--freeze_lora", action="store_true", help="ablation: --method lora with the LoRA matrices frozen")
a, rest = ap.parse_known_args()
rest = rest[1:] if rest[:1] == ["--"] else rest

os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
import torch  # noqa: E402  (has to come after CUDA_VISIBLE_DEVICES)

torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
sys.argv = [a.script] + rest
if a.fixed_split is None and not a.freeze_lora:
    runpy.run_path(a.script, run_name="__main__")
else:
    spec = importlib.util.spec_from_file_location("dinov2_fitz", a.script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # import without running main()
    if a.fixed_split:
        import pandas as pd

        fixed = pd.read_csv(a.fixed_split).set_index("md5hash")["split"]

        def fixed_split(df, seed):
            s = df["md5hash"].map(fixed)
            assert s.notna().all(), f"{s.isna().sum()} images missing from {a.fixed_split}"
            return df[s == "train"], df[s == "val"], df[s == "test"]

        mod.split = fixed_split
    if a.freeze_lora:
        class HeadOnly(mod.LoRAClassifier):
            def __init__(self, *args, **kw):
                super().__init__(*args, **kw)
                for p in self.backbone.parameters():
                    p.requires_grad = False

        mod.LoRAClassifier = HeadOnly
    mod.main()
