"""Save frozen DINOv2 ViT-S/14 CLS features to cache/feats_vits14.npy."""
import numpy as np
import timm
import torch

torch.set_num_threads(20)
m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()
imgs = np.load("cache/images_224.npy", mmap_mode="r")
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
out = np.zeros((len(imgs), m.num_features), dtype=np.float32)
with torch.no_grad():
    for i in range(0, len(imgs), 128):
        x = torch.from_numpy(imgs[i:i + 128].copy()).permute(0, 3, 1, 2).float() / 255
        out[i:i + 128] = m((x - mean) / std).numpy()
np.save("cache/feats_vits14.npy", out)
print("saved", out.shape)
