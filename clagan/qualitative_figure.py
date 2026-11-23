"""Qualitative LA vs CLA figure (64 px, Oxford-102, K=4).

Captions: the first caption of each of the N most rotation-ambiguous real test images (ranked by the cached
ambiguity score used for Leak_sym); no hand selection. Both generators (seed 0 of each objective) use the same noise.
Under every image: the probe's identifiability score, the mean posterior of the correct rotation over the four
rotated copies (0.25 = rotation not predictable, 1 = fully oriented), from the same real-image rotation probe as in
the evaluation. Usage:  python -m clagan.qualitative_figure --out ../paper/figures/qualitative_la_cla.pdf
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .common import CachedT2I, get_device, to_model_images, to_uint8
from .evaluate import ResNetFeats, generate, load_generator


def train_probe(rnet, cache, imsize=64, n_train=2000):
    from sklearn.linear_model import LogisticRegression
    ds = CachedT2I(cache, "flowers", "train", "clip")
    sel = np.sort(np.random.default_rng(0).choice(len(ds), min(n_train, len(ds)), replace=False))
    tr = to_uint8(torch.cat([to_model_images(torch.from_numpy(np.ascontiguousarray(ds.imgs[sel[i:i + 500]])),
                                             imsize, 2, False, ds.crop)[-1] for i in range(0, len(sel), 500)]))
    X = rnet(np.concatenate([np.rot90(tr, k, axes=(1, 2)) for k in range(4)]))
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=0.1).fit((X - mu) / sd, np.repeat(np.arange(4), len(tr)))

    def score(u8):
        return np.mean([clf.predict_proba((rnet(np.rot90(u8, k, axes=(1, 2))) - mu) / sd)[:, k]
                        for k in range(4)], 0)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="../paper/figures/qualitative_la_cla.pdf")
    a = ap.parse_args()
    dev = get_device("auto")
    te = CachedT2I(a.cache, "flowers", "test", "clip")
    amb = np.load(Path(a.cache) / "flowers" / "rotamb_test_64.npy")
    sym = np.where(amb >= np.quantile(amb, 0.7))[0]                 # the 30% most ambiguous (as for Leak_sym)
    imgs = np.sort(np.random.default_rng(0).choice(sym, a.n, replace=False))   # random, not hand-picked
    rows = np.array([te.cap_ptr[i] for i in imgs])                  # their first caption
    rows_all = np.array([te.cap_ptr[i] for i in sym])
    emb = te.emb[torch.from_numpy(rows)]
    real = to_uint8(to_model_images(torch.from_numpy(np.ascontiguousarray(te.imgs[np.sort(imgs)])), 64, 2,
                                    False, te.crop)[-1])
    real = real[np.argsort(np.argsort(imgs))]                       # back to the ranking order
    gens, gens_all = {}, {}
    for v in ["la", "cla"]:
        G, _ = load_generator(Path(a.runs) / f"flowers_{v}_s0", dev)
        gens[v] = generate(G, emb, dev, seed=7)
        gens_all[v] = generate(G, te.emb[torch.from_numpy(rows_all)], dev, seed=7)
    rnet = ResNetFeats(dev)
    score = train_probe(rnet, a.cache)
    sc = {"real": score(real), "la": score(gens["la"]), "cla": score(gens["cla"])}
    for k, v in sc.items():
        print(k, np.round(v, 2), "mean", round(float(v.mean()), 3))
    real_all = to_uint8(torch.cat([to_model_images(torch.from_numpy(np.ascontiguousarray(te.imgs[sym[i:i + 200]])),
                                                   64, 2, False, te.crop)[-1] for i in range(0, len(sym), 200)]))
    full = {"real": score(real_all), "la": score(gens_all["la"]), "cla": score(gens_all["cla"])}
    for k, v in full.items():
        print(f"all {len(sym)} ambiguous captions", k, "mean", round(float(v.mean()), 3), "sd", round(float(v.std()), 3))

    names = {"real": "Real image", "la": "LA (LAP-GAN-style)", "cla": "CLA (ours)"}
    fig, axs = plt.subplots(3, a.n, figsize=(7.2, 2.75))
    for r, key in enumerate(["real", "la", "cla"]):
        data = real if key == "real" else gens[key]
        for c in range(a.n):
            ax = axs[r, c]
            ax.imshow(data[c])
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axs[r, 0].set_ylabel(names[key], fontsize=7, rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(left=.16, right=.995, top=.99, bottom=.01, wspace=.06, hspace=.06)
    fig.savefig(a.out)
    fig.savefig(Path(a.out).with_suffix(".png"), dpi=220)
    caps = [te.captions[i] for i in rows]
    Path(a.out).with_suffix(".txt").write_text("\n".join(f"{c + 1}: {t}" for c, t in enumerate(caps)), encoding="utf8")
    print("saved", a.out)


if __name__ == "__main__":
    main()
