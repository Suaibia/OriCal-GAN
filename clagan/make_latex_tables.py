"""LaTeX tables for the manuscript from runs/*/eval.json (mean ± sd over seeds; Welch t-test against the LA baseline,
Holm-corrected within each dataset x metric family).
Usage:  python -m clagan.make_latex_tables --runs runs --out ../paper/tables"""
import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from .aggregate import LOWER, collect

NAME = {"nossl": "No self-supervision", "la": "LA (LAP-GAN-style)", "disc": "Hou et al. (2021)", "cla": "CLA (ours)",
        "la_csa": "LA + CSA", "cla_csa": "OriCal-GAN (ours)"}
HEAD = {"FID": "FID", "KIDx1e3": r"KID$\times10^3$", "CLIPscore": "CLIP-S", "Rprec": "R-prec",
        "RotLeak_sym_gap": r"Leak$_\mathrm{sym}$", "RotLeak_gap": "Leak", "AttrAcc_mentioned": "AttrAcc",
        "TopCoverage": "TopCov", "RotLeak_top": r"Leak$_\mathrm{top}$", "Div": "Div"}
DEC = {"FID": 1, "KIDx1e3": 1, "CLIPscore": 2, "Rprec": 3, "RotLeak_sym_gap": 3, "RotLeak_gap": 3,
       "AttrAcc_mentioned": 3, "TopCoverage": 3, "RotLeak_top": 3, "Div": 3}


def holm(ps):
    """Holm step-down adjusted p-values (same order as the input)."""
    ps = np.asarray(ps, float)
    idx = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def block(R, ds, variants, mets, title):
    """Rows for one dataset: mean ± sd, best mean in bold, * p<.05 (Welch, uncorrected), † Holm-significant."""
    vs = [v for v in variants if (ds, v) in R]
    base = {m: [r[m] for r in R.get((ds, "la"), []) if m in r] for m in mets}
    cell = {}
    for m in mets:
        vals = {v: [r[m] for r in R[(ds, v)] if m in r] for v in vs}
        others = [v for v in vs if v != "la" and len(vals[v]) > 1 and len(base[m]) > 1]
        p = {v: stats.ttest_ind(vals[v], base[m], equal_var=False).pvalue for v in others}
        padj = dict(zip(others, holm([p[v] for v in others]))) if others else {}
        means = {v: np.mean(vals[v]) for v in vs if vals[v]}
        best = (min if m in LOWER else max)(means, key=means.get) if means else None
        for v in vs:
            if not vals[v]:
                cell[(v, m)] = "--"
                continue
            s = f"{np.mean(vals[v]):.{DEC[m]}f}"
            s = rf"\textbf{{{s}}}" if v == best else s
            s += rf"{{\scriptsize$\pm${np.std(vals[v], ddof=1):.{DEC[m]}f}}}" if len(vals[v]) > 1 else ""
            mark = ("$^{\\dagger}$" if padj.get(v, 1) < .05 else "$^{*}$") if p.get(v, 1) < .05 else ""
            cell[(v, m)] = s + mark
    n = {v: len(R[(ds, v)]) for v in vs}
    rows = [rf"\multicolumn{{{len(mets) + 2}}}{{l}}{{\textit{{{title}}}}} \\"]
    rows += [f"{NAME[v]} & {n[v]} & " + " & ".join(cell[(v, m)] for m in mets) + r" \\" for v in vs]
    return rows


def table(R, blocks, mets, caption, label, path):
    cols = "l c " + " ".join("r" for _ in mets)
    hdr = "Model & $n$ & " + " & ".join(HEAD[m] + (r"$\downarrow$" if m in LOWER else r"$\uparrow$") for m in mets)
    hdr = hdr.replace("$$", "")  # merge adjacent math, e.g. Leak$_\mathrm{sym}\downarrow$
    body = []
    for i, (ds, title) in enumerate(blocks):
        if i:
            body.append(r"\midrule")
        body += block(R, ds, list(NAME), mets, title)
    tex = "\n".join([r"\begin{table*}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                     r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{%",
                     rf"\begin{{tabular}}{{{cols}}}", r"\toprule", hdr + r" \\",
                     r"\midrule", *body, r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])
    Path(path).write_text(tex, encoding="utf8")


def levene_table(R, path):
    """Brown-Forsythe test of FID spread, pooled over the 64 px real-data settings after per-setting centring."""
    sets = ["flowers", "flowers-d4", "flowers-srv", "birds", "birds-d4"]
    rows = []
    for v in ["cla", "disc", "cla_csa", "la_csa"]:
        b, y = [], []
        for ds in sets:
            if (ds, v) in R and (ds, "la") in R:
                fb = np.array([r["FID"] for r in R[(ds, "la")]])
                fy = np.array([r["FID"] for r in R[(ds, v)]])
                b += list(fb - fb.mean())
                y += list(fy - fy.mean())
        if len(y) > 2:
            p = stats.levene(b, y, center="median").pvalue
            ps = "$<$0.001" if p < 1e-3 else f"{p:.3f}"
            rows.append(f"{NAME[v]} & {len(b)} / {len(y)} & {np.std(b, ddof=1):.2f} & {np.std(y, ddof=1):.2f} & {ps} \\\\")
    tex = "\n".join([r"\begin{table}[t]", r"\centering", r"\small",
                     r"\caption{Seed-to-seed spread of FID at 64\,px, pooled over the five real-data settings "
                     r"(Oxford-102 rot90, D4 and the second-machine rerun; CUB rot90 and D4) after centring each setting "
                     r"on its own mean. Brown--Forsythe (median-centred Levene) test against the LA baseline. "
                     r"The pooling was chosen after inspecting the per-setting results, so the test is exploratory.}",
                     r"\label{tab:levene}", r"\begin{tabular}{l c r r r}", r"\toprule",
                     r"Model & $n$ (LA / model) & SD LA & SD model & $p$ \\", r"\midrule", *rows,
                     r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    Path(path).write_text(tex, encoding="utf8")


def ablation_table(R, path):
    """Oxford-102, 64 px, K=4: what each part of CLA does, and CSA on top of each objective."""
    global NAME
    saved = NAME
    NAME = {"la": "LA (hard target, Eq.~(\\ref{eq:hard}))", "marg": "LA-Marg (implemented CLA without KL)",
            "cla": "CLA (as trained, Eq.~(\\ref{eq:clabce}))",
            "clan": "CLA (normalised loss, Eq.~(\\ref{eq:cla}))", "disc": "Hou et al.\\ (2021)",
            "la_csa": "LA + CSA", "disc_csa": "Hou et al.\\ + CSA", "cla_csa": "OriCal-GAN (CLA + CSA)"}
    mets = ["FID", "KIDx1e3", "CLIPscore", "Rprec", "RotLeak_gap", "RotLeak_sym_gap"]
    note = (r" Mean {\scriptsize$\pm$sd} over $n$ seeds; best mean in bold. $^{*}$: $p<0.05$ against LA (Welch $t$-test, "
            r"uncorrected); $^{\dagger}$: still significant after Holm correction over the models in that block.")
    table(R, [("flowers", "Oxford-102, 64\\,px, four rotations (K=4)")], mets,
          r"Ablation on Oxford-102 at 64\,px with four rotations. LA-Marg is implemented CLA without the KL "
          r"term; the lower block adds CSA to each objective." + note,
          "tab:ablation", path)
    # split into the two blocks (without and with CSA)
    t = Path(path).read_text(encoding="utf8").split("\n")
    k = next(i for i, l in enumerate(t) if l.startswith("LA + CSA"))
    t.insert(k, r"\midrule")
    Path(path).write_text("\n".join(t), encoding="utf8")
    NAME = saved


def cost_table(runs, path):
    """Median wall-clock time per training epoch on machine B (RTX 2080 Ti), same code and settings."""
    import csv
    import glob
    cols = [("flowers-srv", "Oxford-102, 64\\,px"), ("flowers-128px", "Oxford-102, 128\\,px"),
            ("birds-128px", "CUB-200, 128\\,px")]
    names = {"nossl": "No self-supervision ($K=1$)", "la": "LA (LAP-GAN-style)", "disc": "Hou et al.\\ (2021)",
             "cla": "CLA (ours)", "la_csa": "LA + CSA", "cla_csa": "OriCal-GAN (ours)"}
    rows = []
    for v, nm in names.items():
        cells = []
        for ds, _ in cols:
            t = []
            for f in glob.glob(str(Path(runs) / f"{ds}_{v}_s*" / "log.csv")):
                ep = [float(x["time_s"]) for x in csv.DictReader(open(f))]
                t.append(np.median(np.diff([0] + ep)))
            cells.append(f"{np.mean(t):.0f}" if t else "--")
        rows.append(f"{nm} & " + " & ".join(cells) + r" \\")
    tex = "\n".join([r"\begin{table}[t]", r"\centering", r"\small",
                     r"\caption{Training time per epoch in seconds (median over epochs, mean over seeds) on machine B "
                     r"(NVIDIA RTX 2080 Ti) with identical code, data and batch size. CLA costs nothing over LA, because "
                     r"its target $\hat\pi$ comes from the discriminator pass that LA already computes; CSA adds 1--3\,\%. "
                     r"--: not run on this machine.}",
                     r"\label{tab:cost}", r"\begin{tabular}{l r r r}", r"\toprule",
                     "Model & " + " & ".join(c for _, c in cols) + r" \\", r"\midrule", *rows,
                     r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    Path(path).write_text(tex, encoding="utf8")


def implementation_table(path):
    rows = [
        ("Text encoder", "CLIP ViT-B/32 (frozen), 512-d sentence embedding"),
        ("Conditioning augmentation", "$\\tilde c\\in\\mathbb{R}^{256}$, KL weight 1"),
        ("Noise", "$z\\sim\\mathcal N(0,I)$, 100-d"),
        ("Generator", "two stages: $4\\times4$ FC + up-sampling to $r/2$, then joint, 2 residual blocks, up-sampling to $r$"),
        ("Base channels ($n_{gf}=n_{df}$)", "32 at 64\\,px ($r/2=32$), 64 at 128\\,px ($r/2=64$)"),
        ("Discriminators", "one per stage; encoder to $4\\times4$; image head and image--text head, $2K$ sigmoid outputs each"),
        ("Transformations", "$K=4$ rotations ($0^\\circ$--$270^\\circ$) or $K=8$ (with mirror); $K=1$ for the control"),
        ("CSA", "linear projections to 256-d, $\\tau=0.1$, $\\lambda_{\\mathrm{CSA}}=1$ for both players"),
        ("Other generator losses", "L1 and feature matching weight 1, VGG16 relu2\\_2 perceptual weight 0.01, CLIP similarity weight 1"),
        ("Optimiser", "Adam, learning rate $2\\times10^{-4}$, $\\beta=(0.5,0.999)$, batch size 16"),
        ("Generator average", "exponential moving average, decay 0.999 (used for evaluation)"),
        ("Training length", "20 epochs at 64\\,px (60 in the control), 60 epochs at 128\\,px"),
        ("Data augmentation", "random crop (CUB-200: bounding-box crop first) and horizontal flip"),
        ("Evaluation", "FID/KID: Inception-v3; CLIP-S, R-precision: CLIP ViT-B/16; 2{,}000 images at 64\\,px, one per test caption at 128\\,px"),
        ("Seeds", "3 to 5 per model and setting; $n$ in each results table"),
    ]
    body = [f"{a} & {b} \\\\" for a, b in rows]
    tex = "\n".join([r"\begin{table*}[t]", r"\centering", r"\small",
                     r"\caption{Implementation details. Identical for every compared objective; only the generator's "
                     r"self-supervised loss and the CSA term differ between models.}",
                     r"\label{tab:impl}", r"\begin{tabular}{l p{0.68\textwidth}}", r"\toprule",
                     r"Component & Setting \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    Path(path).write_text(tex, encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="../paper/tables")
    a = ap.parse_args()
    R = collect(a.runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real = ["FID", "KIDx1e3", "CLIPscore", "Rprec", "RotLeak_gap", "RotLeak_sym_gap"]
    note = (r" Mean {\scriptsize$\pm$sd} over $n$ seeds; best mean in bold. $^{*}$: $p<0.05$ against LA (Welch $t$-test, "
            r"uncorrected); $^{\dagger}$: still significant after Holm correction over the models in that block.")
    table(R, [("flowers", "Oxford-102, four rotations (K=4)"), ("flowers-d4", "Oxford-102, dihedral group (K=8)"),
              ("birds", "CUB-200, four rotations (K=4)"), ("birds-d4", "CUB-200, dihedral group (K=8)")], real,
          r"Results at 64\,px (20 epochs)." + note, "tab:main64", out / "main64.tex")
    table(R, [("flowers-128px", "Oxford-102, K=4"), ("flowers-d4-128px", "Oxford-102, K=8"),
              ("birds-128px", "CUB-200, K=4")], real,
          r"Results at 128\,px (60 epochs)." + note, "tab:res128", out / "res128.tex")
    table(R, [("flowers-e60", "Oxford-102, 64\\,px, 60 epochs"),
              ("flowers-srv", "Oxford-102, 64\\,px, 20 epochs, rerun on a second machine")], real,
          r"Control experiments: longer training, an independent rerun on different hardware and, on the second machine, a model without self-supervision (plain real/fake discriminator, $K=1$)." + note,
          "tab:controls", out / "controls.tex")
    syn = ["FID", "CLIPscore", "Rprec", "AttrAcc_mentioned", "TopCoverage", "RotLeak_top"]
    table(R, [("synth", "SymFlowers-T2I, machine A"), ("synth-srv", "SymFlowers-T2I, machine B")], syn,
          r"Controlled SymFlowers-T2I benchmark (64\,px, 20 epochs). AttrAcc: accuracy of attribute probes trained on real "
          r"images, on the attributes that the caption mentions; TopCov: share of top views among generated images whose caption asks for one; "
          r"Leak$_\mathrm{top}$: rotation-probe accuracy on generated top views (real images: about 0.25)." + note,
          "tab:synth", out / "synth.tex")
    levene_table(R, out / "levene.tex")
    ablation_table(R, out / "ablation.tex")
    cost_table(a.runs, out / "cost.tex")
    implementation_table(out / "implementation.tex")
    print(f"Saved LaTeX tables to {out}")


if __name__ == "__main__":
    main()
