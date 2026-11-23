"""Figures for the manuscript from runs/: per-seed metric scatter + discriminator rotation-posterior curves.
Usage:  python -m clagan.make_figures --runs runs --dataset synth"""
import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .aggregate import LOWER, ORDER, collect

COL = {"nossl": "#9ca3af", "la": "#4b5563", "marg": "#a3a3a3", "cla": "#2563eb", "la_csa": "#f59e0b", "cla_csa": "#7c3aed",
       "disc": "#16a34a", "disc_csa": "#0d9488"}
SHORT = {"nossl": "No SSL", "la": "LAP-GAN", "disc": "Hou et al.", "marg": "LA-Marg", "cla": "CLA (ours)",
         "la_csa": "LA+CSA", "disc_csa": "Hou+CSA", "cla_csa": "OriCal-GAN (ours)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    R = collect(a.runs)
    vs = [v for v in ORDER if (a.dataset, v) in R]
    mets = [m for m in ["FID", "CLIPscore", "Rprec", "SSIM", "TopCoverage", "RotLeak_top", "AttrAcc", "FID_top"]
            if any(m in r for v in vs for r in R[(a.dataset, v)])]
    out = Path(a.runs) / "figures"
    out.mkdir(exist_ok=True)
    cols = min(4, len(mets))
    rows = int(np.ceil(len(mets) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.2 * rows), squeeze=False)
    for axi, m in zip(ax.flat, mets):
        for i, v in enumerate(vs):
            y = [r[m] for r in R[(a.dataset, v)] if m in r]
            if not y:
                continue
            axi.scatter(np.full(len(y), i) + np.linspace(-.12, .12, len(y)), y, color=COL[v], s=26)
            axi.hlines(np.mean(y), i - .25, i + .25, color=COL[v], lw=2.5)
        axi.set_xticks(range(len(vs)))
        axi.set_xticklabels([SHORT[v] for v in vs], fontsize=7, rotation=35, ha="right")
        axi.set_title(m + (" ↓" if m in LOWER else " ↑"), fontsize=10)
        axi.grid(axis="y", alpha=.3)
    for axi in list(ax.flat)[len(mets):]:
        axi.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"{a.dataset}_per_seed.png", dpi=150)
    # rotation posterior of D2 on real images over training
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for f in sorted(glob.glob(str(Path(a.runs) / f"{a.dataset}_*_s*" / "log.csv"))):
        name = Path(f).parent.name
        rows_ = list(csv.DictReader(open(f)))
        if not rows_ or "qent2" not in rows_[0] or "_nossl_" in name:
            continue
        ep = [int(r["epoch"]) for r in rows_]
        v = next((v for v in sorted(ORDER, key=len, reverse=True) if f"_{v}_s" in name), "la")
        ax[0].plot(ep, [float(r["qent2"]) for r in rows_], color=COL[v], alpha=.6)
        ax[1].plot(ep, [float(r["rotacc_real2"]) for r in rows_], color=COL[v], alpha=.6)
    k = 8 if "d4" in a.dataset else 4
    ax[0].axhline(np.log(k), ls=":", color="k", lw=1)
    ax[0].set_title(f"D2 real-rotation posterior entropy (nats); ln{k} = uniform", fontsize=9)
    ax[1].set_title("D2 rotation accuracy on real images", fontsize=9)
    for axi in ax:
        axi.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out / f"{a.dataset}_rotation_posterior.png", dpi=150)
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
