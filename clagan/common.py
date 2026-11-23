"""Shared helpers: device, seeding, data loading, rotations, checkpoint I/O."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def get_device(pref="auto"):
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        return torch.load(path, map_location=map_location)


# ----------------------------------------------------------------------------- rotations
def rotate(x, K=4, mode="rot90"):
    """Stack K transformed copies along the batch: [T0 x; T1 x; ...]; rows k*B..(k+1)*B-1 have label k.
    mode='rot90'   : true 0/90/180/270-degree rotations (used in the proposed study)
    mode='d4'      : dihedral group, 4 rotations x {identity, mirror}  (K must be 8)
    mode='official': the transform used in the public LAP-GAN code (x, x^T, flip180, x^T flipped);
                     note that x^T is a reflection about the diagonal, not a rotation."""
    if K == 1:
        return x
    if mode == "d4":  # dihedral group D4: 4 rotations of x, then 4 rotations of the mirrored x (K = 8)
        xm = x.flip(3)
        return torch.cat([torch.rot90(x, k, dims=(2, 3)) for k in range(4)] +
                         [torch.rot90(xm, k, dims=(2, 3)) for k in range(4)], 0)
    if mode == "official":
        return torch.cat((x, x.transpose(2, 3), x.flip(2, 3), x.transpose(2, 3).flip(2, 3)), 0)
    return torch.cat([torch.rot90(x, k, dims=(2, 3)) for k in range(K)], 0)


# ----------------------------------------------------------------------------- data
class CachedT2I(torch.utils.data.Dataset):
    """In-memory dataset built by prepare_data.py + encode_text.py.
    Returns (image uint8 HWC at full stored size, caption-embedding row index)."""

    def __init__(self, cache_dir, dataset, split, encoder):
        root = Path(cache_dir) / dataset
        if not (root / "meta.json").exists():
            raise FileNotFoundError(f"{root}/meta.json not found - run prepare_data first")
        self.meta = json.load(open(root / "meta.json", encoding="utf-8"))
        self.imgs = np.load(root / f"images_{split}.npy", mmap_mode="r")
        tf = root / f"text_{encoder}_{split}.npz"
        if not tf.exists():
            raise FileNotFoundError(f"{tf} not found - run encode_text first (encoder '{encoder}')")
        t = np.load(tf)
        self.emb = torch.from_numpy(t["emb"].astype(np.float32))      # (M, D) one row per caption
        self.cap_img = t["cap_img"]                                     # (M,) image index of each caption
        self.cap_ptr = t["cap_ptr"]                                     # (N+1,) caption rows of image i
        self.captions = [c for cs in self.meta["splits"][split]["captions"] for c in cs]
        self.attrs = self.meta["splits"][split]["attrs"]
        self.crop = self.meta["crop"]
        self.store = self.meta["store"]

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        a, b = self.cap_ptr[i], self.cap_ptr[i + 1]
        j = np.random.randint(a, b)
        return torch.from_numpy(np.ascontiguousarray(self.imgs[i])), j


def to_model_images(u8, imsize, stages, train, crop):
    """uint8 (B,H,W,3) -> list of float tensors in [-1,1] for each stage resolution (low -> high).
    Train: random 128/152 crop (StackGAN practice) + horizontal flip. Test: centre crop."""
    x = u8.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    if crop:
        S = x.shape[-1]
        c = int(round(S * 64 / 76))
        if train:
            oy, ox = np.random.randint(0, S - c + 1, 2)
        else:
            oy = ox = (S - c) // 2
        x = x[:, :, oy:oy + c, ox:ox + c]
    if train:
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    out = []
    for s in range(stages):
        r = imsize // (2 ** (stages - 1 - s))
        out.append(x if x.shape[-1] == r else resize(x, r))
    return out


def resize(x, r):
    try:
        return F.interpolate(x, size=(r, r), mode="bilinear", align_corners=False, antialias=True)
    except TypeError:  # very old torch
        return F.interpolate(x, size=(r, r), mode="bilinear", align_corners=False)


def to_uint8(x):
    """[-1,1] NCHW tensor -> uint8 NHWC numpy"""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def save_grid(u8, path, nrow=8):
    import cv2
    n, h, w, _ = u8.shape
    rows = (n + nrow - 1) // nrow
    canvas = np.full((rows * (h + 2) + 2, nrow * (w + 2) + 2, 3), 255, np.uint8)
    for i in range(n):
        r, c = divmod(i, nrow)
        canvas[2 + r * (h + 2):2 + r * (h + 2) + h, 2 + c * (w + 2):2 + c * (w + 2) + w] = u8[i]
    cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
