"""Build an in-memory cache for one dataset:  cache/<dataset>/
    images_train.npy, images_test.npy   uint8 (N, S, S, 3), S = 152 (random 128-crop at train time)
                                        or 128 for the synthetic set (no crop)
    meta.json                           captions per image, split info, attributes (synthetic only)

Supported datasets
  synth    : SymFlowers-T2I, generated locally (no download)
  flickr8k : downloaded automatically from a public GitHub release
  flowers  : Oxford-102 + Reed et al. captions (download by hand, see README)
  birds    : CUB-200-2011 + Reed et al. captions (download by hand, see README)

Usage:  python -m clagan.prepare_data --dataset synth
"""
import argparse
import json
import pickle
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

STORE = 152  # StackGAN/LAP-GAN practice: resize to imsize*76/64, then random-crop imsize (128)


def read_rgb(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def square_resize(im, size, box=None):
    """Crop a square (centre crop, or around a bounding box as in LAP-GAN for CUB) and resize."""
    h, w = im.shape[:2]
    if box is not None:  # [x, y, w, h]
        r = int(max(box[2], box[3]) * 0.75)
        cx, cy = int((2 * box[0] + box[2]) / 2), int((2 * box[1] + box[3]) / 2)
        y1, y2 = max(0, cy - r), min(h, cy + r)
        x1, x2 = max(0, cx - r), min(w, cx + r)
        im = im[y1:y2, x1:x2]
        h, w = im.shape[:2]
    m = min(h, w)
    im = im[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def read_captions(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        caps = [c.strip() for c in f.read().replace("\r", "").split("\n")]
    return [c for c in caps if c]


def save(out, split_items, meta_extra):
    """split_items: {split: list of (image_array, [captions], attrs_or_None)}"""
    out.mkdir(parents=True, exist_ok=True)
    meta = {"splits": {}}
    meta.update(meta_extra)
    for split, items in split_items.items():
        imgs = np.stack([it[0] for it in items]).astype(np.uint8)
        np.save(out / f"images_{split}.npy", imgs)
        meta["splits"][split] = {"captions": [it[1] for it in items],
                                 "attrs": [it[2] for it in items] if items[0][2] is not None else None,
                                 "ids": [it[3] for it in items]}
        print(f"  {split}: {imgs.shape[0]} images {imgs.shape[1:]} , "
              f"{sum(len(it[1]) for it in items)} captions")
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"Saved cache to {out}")


# ----------------------------------------------------------------------------- synthetic
def prep_synth(out, n_train, n_test):
    from . import synth_render
    items = {}
    for split, n, seed in [("train", n_train, 1), ("test", n_test, 2)]:
        print(f"Rendering {n} {split} images ...")
        imgs, attrs, caps = synth_render.build(n, seed, out=128, log_every=1000)
        items[split] = [(imgs[i], caps[i], attrs[i], f"{split}_{i:05d}") for i in range(n)]
    save(out, items, {"dataset": "synth", "store": 128, "crop": False})


# ----------------------------------------------------------------------------- Flickr8k
FLICKR_URLS = ["https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip",
               "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip"]


def download(url, dst):
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  already downloaded: {dst.name}")
        return
    print(f"  downloading {url}\n  -> {dst}  (this can take a while)")
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dst)


def prep_flickr(out, raw):
    raw.mkdir(parents=True, exist_ok=True)
    for u in FLICKR_URLS:
        z = raw / u.split("/")[-1]
        download(u, z)
        marker = raw / (z.stem + ".extracted")
        if not marker.exists():
            print(f"  extracting {z.name}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(raw)
            marker.touch()
    img_dir = next(p for p in [raw / "Flicker8k_Dataset", raw / "Flickr8k_Dataset"] if p.exists())
    caps = {}
    for line in open(raw / "Flickr8k.token.txt", encoding="utf-8"):
        if "\t" not in line:
            continue
        k, c = line.rstrip("\n").split("\t", 1)
        caps.setdefault(k.split("#")[0], []).append(c.strip())
    items = {}
    for split, fname in [("train", "Flickr_8k.trainImages.txt"), ("test", "Flickr_8k.testImages.txt")]:
        names = [l.strip() for l in open(raw / fname) if l.strip() in caps]
        print(f"Processing {len(names)} {split} images ...")
        items[split] = [(square_resize(read_rgb(img_dir / n), STORE), caps[n][:5], None, n) for n in names]
    save(out, items, {"dataset": "flickr8k", "store": STORE, "crop": True})


# ----------------------------------------------------------------------------- Oxford-102 / CUB
def find_text_dir(root):
    for name in ["text_c10", "text"]:
        if (root / name).exists():
            return root / name
    raise FileNotFoundError(f"No 'text_c10' or 'text' caption folder found inside {root}")


def class_split(classes, root, n_test, seed=0):
    """Zero-shot split by class, as in the paper. Uses Reed et al.'s trainvalclasses.txt / testclasses.txt
    when present (they ship with the caption archives); otherwise a fixed random split."""
    for d in [root, root / "text_c10", root / "text"]:
        te = d / "testclasses.txt"
        if te.exists():
            test = {l.strip() for l in open(te) if l.strip()}
            print(f"  using class split from {te}")
            return [c for c in classes if c not in test], [c for c in classes if c in test]
    n_test = min(n_test, max(1, len(classes) // 4))
    rng = random.Random(seed)
    cls = sorted(classes)
    rng.shuffle(cls)
    print(f"  WARNING: testclasses.txt not found - using a fixed random {len(cls) - n_test}/{n_test} class split")
    return sorted(cls[n_test:]), sorted(cls[:n_test])


def pickle_split(root):
    """LAP-GAN / SSTIS pre-processed format: <root>/{train,test}/filenames.pickle"""
    p = {s: root / s / "filenames.pickle" for s in ["train", "test"]}
    if all(v.exists() for v in p.values()):
        out = {}
        for s, v in p.items():
            with open(v, "rb") as f:
                out[s] = pickle.load(f)
        return out
    return None


def prep_flowers(out, root):
    text_dir = find_text_dir(root)
    jpg = root / "jpg"
    if not jpg.exists():
        raise FileNotFoundError(f"Expected the Oxford-102 images in {jpg} (from 102flowers.tgz)")
    ps = pickle_split(root)
    if ps is not None:  # keys like 'jpg/image_00001' or 'image_00001'
        print("  using LAP-GAN filenames.pickle split")
        split_names = {s: [Path(k).name for k in v] for s, v in ps.items()}
        txt = {p.stem: p for p in text_dir.rglob("*.txt") if p.stem.startswith("image_")}
    else:
        cls_dirs = sorted([d for d in text_dir.iterdir() if d.is_dir() and d.name.startswith("class_")])
        if not cls_dirs:
            raise FileNotFoundError(f"No class_XXXXX folders in {text_dir}")
        train_c, test_c = class_split([d.name for d in cls_dirs], root, n_test=20)
        txt = {p.stem: p for p in text_dir.rglob("*.txt") if p.stem.startswith("image_")}
        split_names = {"train": [], "test": []}
        for d in cls_dirs:
            names = sorted(p.stem for p in d.glob("image_*.txt"))
            split_names["test" if d.name in test_c else "train"].extend(names)
    items = {}
    for s, names in split_names.items():
        print(f"Processing {len(names)} {s} images ...")
        items[s] = []
        for n in names:
            caps = read_captions(txt[n])
            if caps:
                items[s].append((square_resize(read_rgb(jpg / f"{n}.jpg"), STORE), caps[:10], None, n))
    save(out, items, {"dataset": "flowers", "store": STORE, "crop": True})


def prep_birds(out, root):
    import pandas as pd
    cub = root / "CUB_200_2011"
    if not (cub / "images.txt").exists():
        raise FileNotFoundError(f"Expected CUB_200_2011/images.txt inside {root}")
    text_dir = find_text_dir(root)
    files = pd.read_csv(cub / "images.txt", sep=r"\s+", header=None)[1].tolist()
    boxes = pd.read_csv(cub / "bounding_boxes.txt", sep=r"\s+", header=None).astype(int).values[:, 1:]
    bbox = {f[:-4]: boxes[i].tolist() for i, f in enumerate(files)}
    ps = pickle_split(root)
    if ps is not None:
        print("  using LAP-GAN filenames.pickle split")
        split_keys = ps
    else:
        classes = sorted({f.split("/")[0] for f in files})
        train_c, test_c = class_split(classes, root, n_test=50)
        test_c = set(test_c)
        split_keys = {"train": [f[:-4] for f in files if f.split("/")[0] not in test_c],
                      "test": [f[:-4] for f in files if f.split("/")[0] in test_c]}
    items = {}
    for s, keys in split_keys.items():
        print(f"Processing {len(keys)} {s} images ...")
        items[s] = []
        for k in keys:
            tp = text_dir / f"{k}.txt"
            if not tp.exists():
                continue
            caps = read_captions(tp)
            im = read_rgb(cub / "images" / f"{k}.jpg")
            items[s].append((square_resize(im, STORE, bbox.get(k)), caps[:10], None, k))
    save(out, items, {"dataset": "birds", "store": STORE, "crop": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["synth", "flickr8k", "flowers", "birds"])
    ap.add_argument("--raw-dir", default=None, help="folder with the downloaded data (flowers / birds / flickr8k)")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--n-train", type=int, default=8000, help="synthetic set only")
    ap.add_argument("--n-test", type=int, default=2000, help="synthetic set only")
    a = ap.parse_args()
    out = Path(a.cache_dir) / a.dataset
    raw = Path(a.raw_dir) if a.raw_dir else Path("data") / a.dataset
    if a.dataset == "synth":
        prep_synth(out, a.n_train, a.n_test)
    elif a.dataset == "flickr8k":
        prep_flickr(out, raw)
    elif a.dataset == "flowers":
        prep_flowers(out, raw)
    else:
        prep_birds(out, raw)


if __name__ == "__main__":
    main()
