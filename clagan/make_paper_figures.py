"""Manuscript figures from runs/: (a) symmetric-image leakage of LA vs CLA across settings, (b) qualitative grids.
Usage:  python -m clagan.make_paper_figures --runs runs --out ../paper/figures"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .aggregate import collect

SETTINGS = [("flowers", "Oxford-102\n64 px, K=4"), ("flowers-srv", "Oxford-102\n64 px, K=4\n(rerun)"),
            ("flowers-d4", "Oxford-102\n64 px, K=8"), ("flowers-e60", "Oxford-102\n64 px, K=4\n60 ep."),
            ("birds", "CUB-200\n64 px, K=4"), ("birds-d4", "CUB-200\n64 px, K=8"),
            ("flowers-128px", "Oxford-102\n128 px, K=4"), ("flowers-d4-128px", "Oxford-102\n128 px, K=8"),
            ("birds-128px", "CUB-200\n128 px, K=4")]
STYLE = {"la": ("#6b7280", "o", "LA (LAP-GAN-style)"), "cla": ("#2563eb", "s", "CLA (ours)")}


def leakage_figure(R, path):
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for i, (ds, _) in enumerate(SETTINGS):
        for j, v in enumerate(["la", "cla"]):
            y = [r["RotLeak_sym_gap"] for r in R.get((ds, v), [])]
            if not y:
                continue
            c, mk, _ = STYLE[v]
            x = i + (j - .5) * .3
            ax.scatter(np.full(len(y), x) + np.linspace(-.05, .05, len(y)), y, s=14, color=c, marker=mk, alpha=.45,
                       linewidths=0)
            ax.plot([x - .11, x + .11], [np.mean(y)] * 2, color=c, lw=2, solid_capstyle="round")
    ax.axhline(0, color="#9ca3af", lw=.8, ls=":")
    ax.axvline(5.5, color="#d1d5db", lw=.8)
    ax.text(2.75, .58, "64 px", ha="center", fontsize=8, color="#374151")
    ax.text(7, .58, "128 px", ha="center", fontsize=8, color="#374151")
    ax.set_xticks(range(len(SETTINGS)))
    ax.set_xticklabels([s for _, s in SETTINGS], fontsize=6.5)
    ax.set_ylabel("Leak$_\\mathrm{sym}$ (generated $-$ real)", fontsize=8)
    ax.set_ylim(-.1, .62)
    ax.tick_params(axis="y", labelsize=7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25, lw=.6)
    handles = [plt.Line2D([], [], color=c, marker=mk, lw=2, label=lab) for c, mk, lab in STYLE.values()]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1, .93))
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)


PAPER = {"la": ("#6b7280", "o", "LA (LAP-GAN-style)"), "disc": ("#16a34a", "^", "Hou et al. (2021)"),
         "cla": ("#2563eb", "s", "CLA (ours)"), "la_csa": ("#f59e0b", "D", "LA + CSA"),
         "cla_csa": ("#7c3aed", "P", "OriCal-GAN (ours)")}


def _clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25, lw=.6)
    ax.tick_params(labelsize=7)


def per_seed_figure(R, path, ds="flowers"):
    """Every seed of the five compared objectives on one setting, for the metrics of Table 1."""
    mets = [("FID", "FID $\\downarrow$"), ("CLIPscore", "CLIP-S $\\uparrow$"), ("Rprec", "R-prec $\\uparrow$"),
            ("RotLeak_sym_gap", "Leak$_\\mathrm{sym}$ $\\downarrow$")]
    vs = [v for v in PAPER if (ds, v) in R]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, (m, title) in zip(axs, mets):
        for i, v in enumerate(vs):
            c, mk, _ = PAPER[v]
            y = [r[m] for r in R[(ds, v)] if m in r]
            ax.scatter(np.full(len(y), i) + np.linspace(-.12, .12, len(y)), y, s=14, color=c, marker=mk, alpha=.6,
                       linewidths=0)
            ax.plot([i - .25, i + .25], [np.mean(y)] * 2, color=c, lw=2, solid_capstyle="round")
        ax.set_title(title, fontsize=8)
        ax.set_xticks(range(len(vs)))
        ax.set_xticklabels([])
        ax.set_xlim(-.6, len(vs) - .4)
        _clean(ax)
    handles = [plt.Line2D([], [], color=PAPER[v][0], marker=PAPER[v][1], lw=2, label=PAPER[v][2]) for v in vs]
    fig.legend(handles=handles, loc="lower center", ncol=len(vs), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)


def rotation_posterior_figure(runs, path, ds="flowers", k=4):
    """Discriminator (stage 2) rotation posterior on real images during training, one line per seed."""
    import csv
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for v, (c, _, lab) in PAPER.items():
        for n, f in enumerate(sorted(Path(runs).glob(f"{ds}_{v}_s*/log.csv"))):
            rows = list(csv.DictReader(open(f)))
            ep = [int(r["epoch"]) for r in rows]
            kw = dict(color=c, alpha=.7, lw=1, label=lab if n == 0 else None)
            axs[0].plot(ep, [float(r["qent2"]) for r in rows], **kw)
            axs[1].plot(ep, [float(r["rotacc_real2"]) for r in rows], **kw)
    axs[0].axhline(np.log(k), ls=":", color="#374151", lw=.8)
    axs[0].text(1, np.log(k) - .012, f"uniform (ln {k})", fontsize=6.5, color="#374151", va="top")
    axs[0].set_ylabel("entropy of real-rotation\nposterior (nats)", fontsize=7.5)
    axs[1].set_ylabel("rotation accuracy\non real images", fontsize=7.5)
    for ax in axs:
        ax.set_xlabel("epoch", fontsize=7.5)
        _clean(ax)
    axs[1].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)


def concept_figure(cache, path, ori=1141, sym=8, k=2):
    """Hard target vs calibrated target on two real Oxford-102 test images, with the real rotation posterior
    pi(.|T_k x) estimated by the evaluation probe (clagan.rot_posterior_examples)."""
    z = np.load(Path(cache) / "flowers" / "rotpost_test_64.npz")
    P, imgs = z["P"], z["images"]
    rows = [(ori, "(a) Oriented image", "rotation identifiable:\n$\\pi(\\cdot\\mid T_kx)$ is almost one-hot,\n"
                                         "the hard target is attainable\nand the two targets agree"),
            (sym, "(b) Rotation-ambiguous image", "rotation not identifiable:\n$\\pi(\\cdot\\mid T_kx)$ is almost "
                                                  "uniform,\nthe hard target is unattainable;\nCLA asks for $\\hat\\pi$ "
                                                  "instead")]
    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, .25, 1.9, 2.1], wspace=.08, hspace=.55,
                          left=.02, right=.99, top=.88, bottom=.14)
    names = ["0°", "90°", "180°", "270°"]
    for r, (i, title, note) in enumerate(rows):
        for kk in range(4):
            ax = fig.add_subplot(gs[r, kk])
            ax.imshow(np.rot90(imgs[i], kk))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#2563eb" if kk == k else "#d1d5db")
                s.set_linewidth(2 if kk == k else .6)
            ax.set_title(f"$T_{kk + 1}x$ ({names[kk]})", fontsize=6.5, pad=2)
        fig.text(.02, (.905 if r == 0 else .47), title, fontsize=8, weight="bold", ha="left")
        ax = fig.add_subplot(gs[r, 5])
        x = np.arange(4)
        ax.bar(x, np.eye(4)[k], width=.62, color="none", edgecolor="#6b7280", lw=1.2, ls="--",
               label="LA hard target")
        ax.bar(x, P[i, k], width=.42, color="#2563eb", label="CLA target $\\hat\\pi$ (real posterior)")
        for xx, v in zip(x, P[i, k]):
            inside = v > .8
            ax.text(xx, v - .1 if inside else v + .03, f"{v:.2f}", ha="center", fontsize=6,
                    color="white" if inside else "#1f2937")
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6.5)
        ax.set_ylim(0, 1.12); ax.set_yticks([0, .5, 1]); ax.tick_params(labelsize=6.5)
        ax.set_title(f"targets for the rotated copy $T_{k + 1}x$", fontsize=7, pad=2)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        if r == 1:
            fig.legend(*ax.get_legend_handles_labels(), fontsize=6.5, frameon=False, ncol=2, loc="lower center",
                       bbox_to_anchor=(.62, -.01))
        ax = fig.add_subplot(gs[r, 6])
        ax.axis("off")
        ax.text(.05, .5, note, fontsize=7, va="center", ha="left", color="#1f2937", linespacing=1.35)
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)


def _tile(png, r=0, c=0, s=64, pad=2):
    import matplotlib.image as mpimg
    a = mpimg.imread(png)
    return a[pad + r * (s + pad): pad + r * (s + pad) + s, pad + c * (s + pad): pad + c * (s + pad) + s]


def arch_figure(cache, runs, path, real_idx=8):
    """Overview of OriCal-GAN: the LAP-GAN-style backbone (grey) with the two changes of this paper,
    CLA (blue) and CSA (purple)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    z = np.load(Path(cache) / "flowers" / "rotpost_test_64.npz")
    real = z["images"][real_idx]
    fake = _tile(Path(runs) / "flowers_cla_csa_s0" / "samples_ep0020.png", 0, 1)
    GREY, INK, BLUE, PURP, GRN, ORG = "#9ca3af", "#1f2937", "#2563eb", "#7c3aed", "#16a34a", "#ea580c"
    fig = plt.figure(figsize=(7.2, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    def box(x, y, w, h, text, ec=GREY, fc="#f9fafb", fs=6.5, lw=1, bold=False, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", ec=ec, fc=fc, lw=lw,
                                    ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                weight="bold" if bold else "normal", linespacing=1.25)

    def arrow(p, q, color=INK, ls="-", lw=.9, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))

    def img(a, x, y, s, ec=None, rot=0):
        ax.imshow(np.rot90(a, rot), extent=(x, x + s, y, y + s * 1.0 * 7.2 / 4.3 * 60 / 100), zorder=3)
        if ec:
            ax.add_patch(plt.Rectangle((x, y), s, s * 7.2 / 4.3 * 60 / 100, fill=False, ec=ec, lw=1, zorder=4))

    # ---- text branch and generator (top)
    ax.text(1, 56.5, "caption", fontsize=6, color="#6b7280")
    box(1, 46, 12, 9, "“this flower has\npink petals and a\nyellow centre”", fs=5.8)
    box(16, 47.5, 10, 6, "CLIP text\nencoder (frozen)", fs=6)
    box(29, 47.5, 6, 6, "$F_{ca}$", fs=7)
    arrow((13.3, 50.5), (15.8, 50.5), color="#0d9488")
    arrow((26.2, 50.5), (28.8, 50.5), color="#0d9488")
    ax.text(27.5, 51.4, "$t$", fontsize=6.5, ha="center", color="#0d9488")
    box(39, 46, 12, 9, "$G_1$\nFC + up-sampling", fs=6.5)
    ax.text(45, 58.3, "$z\\sim\\mathcal{N}(0,I)$", fontsize=6.5, ha="center")
    arrow((45, 57.6), (45, 55.3))
    arrow((35.2, 50.5), (38.8, 50.5), color="#0d9488")
    ax.text(37, 51.4, "$c$", fontsize=6.5, ha="center", color="#0d9488")
    box(62, 46, 13, 9, "$G_2$\njoint + residual\n+ up-sampling", fs=6.5)
    arrow((51.2, 52.5), (61.8, 52.5))
    ax.text(56.5, 53.3, "features", fontsize=5.5, ha="center", color="#6b7280")
    arrow((32, 47.3), (68.5, 45.8), color="#0d9488", ls="--", rad=.12)
    img(fake, 53, 44.2, 5, ec=ORG)
    ax.text(55.5, 43.2, "$\\bar x_1\\to D_1$", fontsize=6.5, ha="center", va="top")
    arrow((51.2, 48), (52.8, 47))
    img(fake, 78, 45, 7, ec=ORG)
    ax.text(81.5, 43.9, "$\\bar x_2\\to D_2$", fontsize=6.5, ha="center", va="top")
    arrow((75.2, 50.5), (77.8, 50.5))
    box(88, 46, 11, 9, "CLIP image\nencoder: cosine\nsimilarity to $t$", fs=5.8)
    arrow((85.2, 50.5), (87.8, 50.5))

    # ---- rotated real and fake images
    ax.text(1, 39.6, "rotated copies $T_k x$, $k=1,\\dots,K$", fontsize=6.3, color=INK)
    ax.text(1, 37.2, "($K=4$ rotations, or 8 with mirrors)", fontsize=5.8, color="#6b7280")
    ax.text(1, 34.2, "real $x_i$", fontsize=6.3, color=GRN)
    ax.text(1, 27.4, "fake $\\bar x_i$", fontsize=6.3, color=ORG)
    for kk in range(4):
        img(real, 9 + kk * 4.6, 31.5, 4, ec=GRN, rot=kk)
        img(fake, 9 + kk * 4.6, 24.8, 4, ec=ORG, rot=kk)

    # ---- discriminator D_i (one per stage)
    ax.add_patch(FancyBboxPatch((29, 3), 38, 32, boxstyle="round,pad=0.3,rounding_size=1", ec=GREY,
                                fc="#ffffff", lw=1))
    ax.text(48, 33.3, "label-augmented discriminator $D_i$ ($i=1,2$)", fontsize=6.5, ha="center",
            weight="bold", color=INK)
    box(31, 19.5, 9, 10.5, "conv\nencoder\n$\\to h$", fs=6.3)
    arrow((27.6, 34.0), (30.8, 28), color=GRN)
    arrow((27.6, 27.0), (30.8, 25), color=ORG)
    box(44, 25.5, 21, 5.5, "image head: $2K$ logits\n{real, fake} × $\\{T_1,\\dots,T_K\\}$", fs=6)
    box(44, 18.5, 21, 5.5, "image–text head: $2K$ logits\n(joint with text embedding $t$)", fs=6)
    box(44, 6.5, 21, 9.5, "CSA projection heads\n$v=W_v h$,  $u=W_u t$\n(in-batch contrast)", ec=PURP,
        fc="#f5f3ff", fs=6, lw=1.3)
    arrow((40.2, 26.5), (43.8, 28.2))
    arrow((40.2, 23.5), (43.8, 21.2))
    arrow((40.2, 20.5), (43.8, 12.5), color=PURP)

    # ---- losses (right)
    box(70, 21, 29, 15.5, "", ec=BLUE, fc="#eff6ff", lw=1.4)
    ax.text(84.5, 34.6, "generator self-supervised loss (Sec. 4.1)", fontsize=6.2, ha="center", weight="bold",
            color=BLUE)
    ax.text(71.2, 31.6, "LA (LAP-GAN): $-\\log D(\\mathrm{r},k\\mid T_k\\bar x)$", fontsize=6, color="#6b7280")
    ax.text(71.2, 28.4, "CLA (ours): $-\\log\\sum_j D(\\mathrm{r},j\\mid T_k\\bar x)$", fontsize=6, color=INK)
    ax.text(77.5, 25.5, "$+\\,\\mathrm{KL}(\\hat\\pi\\,\\Vert\\,P_D(\\cdot\\mid \\mathrm{r},T_k\\bar x))$",
            fontsize=6, color=INK)
    box(70, 11.5, 29, 8.5, "CSA (ours, Sec. 4.2): symmetric InfoNCE\nbetween $v$ and $u$ over the batch,\n"
        "$\\tau=0.1$, both players", ec=PURP, fc="#f5f3ff", fs=6, lw=1.3)
    box(70, 2, 29, 7.5, "from LAP-GAN, unchanged: feature matching,\nL1, VGG16 perceptual loss on rotated\n"
        "images, CLIP similarity, CA KL term", fs=5.8)
    arrow((65.2, 28.2), (69.8, 29.5), color=BLUE)
    arrow((65.2, 21.2), (69.8, 26.0), color=BLUE)
    arrow((65.2, 11.2), (69.8, 15.2), color=PURP)
    ax.text(84.5, 22.6, "$\\hat\\pi$: detached real-rotation posterior of the same head\non the rotated real image "
            "with the same caption", fontsize=5.1, ha="center", color=BLUE, style="italic", linespacing=1.2)
    # legend for arrow colours
    for j, (c, lab) in enumerate([(GRN, "real image flow"), (ORG, "generated image flow"), ("#0d9488", "text flow")]):
        ax.plot([2, 5], [21 - j * 3.2] * 2, color=c, lw=1.2, ls="--" if c == "#0d9488" else "-")
        ax.text(6, 21 - j * 3.2, lab, fontsize=5.8, va="center", color=INK)
    for j, (c, lab) in enumerate([(BLUE, "CLA (this paper)"), (PURP, "CSA (this paper)"), (GREY, "LAP-GAN backbone")]):
        ax.add_patch(plt.Rectangle((2, 10.4 - j * 3.2 - .9), 3, 1.8, fc="none", ec=c, lw=1.3))
        ax.text(6, 10.4 - j * 3.2, lab, fontsize=5.8, va="center", color=INK)
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=220)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="../paper/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = collect(a.runs)
    leakage_figure(R, out / "leakage_summary.pdf")
    per_seed_figure(R, out / "per_seed_flowers.pdf")
    concept_figure("cache", out / "concept_targets.pdf")  # needs: python -m clagan.rot_posterior_examples
    arch_figure("cache", a.runs, out / "architecture.pdf")
    rotation_posterior_figure(a.runs, out / "rotation_posterior_flowers.pdf")
    runs = Path(a.runs)
    for src, dst in [("flowers-128px_cla_csa_s0/samples_ep0060.png", "samples_flowers128.png"),
                     ("birds-128px_cla_csa_s0/samples_ep0060.png", "samples_birds128.png")]:
        shutil.copy(runs / src, out / dst)
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
