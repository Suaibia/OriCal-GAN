"""Collect runs/*/eval.json -> results_tables.md (mean ± sd over seeds, Welch t-test vs LAP-GAN 'la')
and results_long.csv (one row per run).   Usage: python -m clagan.aggregate runs"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ORDER = ["nossl", "la", "disc", "marg", "cla", "clan", "la_csa", "disc_csa", "cla_csa"]
LABEL = {"nossl": "No rotation SSL (ablation)", "la": "LAP-GAN (replication)",
         "disc": "SSGAN-LA discrepancy loss (Hou et al.)", "marg": "LA-Marg (ablation)",
         "cla": "CLA (ours, i)", "clan": "CLA, normalised outputs (ablation)", "la_csa": "LA + CSA (ablation)", "disc_csa": "Discrepancy + CSA (baseline)",
         "cla_csa": "OriCal-GAN (ours, i+ii)"}
LOWER = {"FID", "KIDx1e3", "FID_top", "FID_side", "RotLeak_top", "RotLeak_gap", "RotLeak_sym_gap"}
METRICS = ["FID", "KIDx1e3", "CLIPscore", "Rprec", "SSIM", "Div",
           "AttrAcc", "AttrAcc_mentioned", "ViewAcc", "TopCoverage", "FID_top", "RotLeak_top", "RotLeak_gap", "RotLeak_sym_gap"]


def collect(root):
    R = {}
    for f in glob.glob(str(Path(root) / "*" / "eval.json")):
        m = re.match(r"(.+)_(nossl|la|disc|marg|cla|clan|la_csa|disc_csa|cla_csa)_s(\d+)$", Path(f).parent.name)
        if m:
            R.setdefault((m.group(1), m.group(2)), []).append(json.load(open(f)))
    return R


def write_tables(root):
    from scipy import stats
    R = collect(root)
    out, csv = [], ["dataset,variant,seed_run,metric,value"]
    for data in sorted({d for d, _ in R}):
        mets = [m for m in METRICS if any(m in r for (d, _), rs in R.items() if d == data for r in rs)]
        out.append(f"### {data}\n")
        out.append("| Model | seeds | " + " | ".join(m + (" ↓" if m in LOWER else " ↑") for m in mets) + " |")
        out.append("|" + "---|" * (len(mets) + 2))
        base = R.get((data, "la"), [])
        for v in ORDER:
            rs = R.get((data, v), [])
            if not rs:
                continue
            cells = []
            for m in mets:
                x = np.array([r[m] for r in rs if m in r], float)
                if not len(x):
                    cells.append("–")
                    continue
                sd = x.std(ddof=1) if len(x) > 1 else 0.0
                c = f"{x.mean():.2f} ± {sd:.2f}" if abs(x.mean()) >= 10 else f"{x.mean():.3f} ± {sd:.3f}"
                b = np.array([r[m] for r in base if m in r], float)
                if v != "la" and len(x) > 1 and len(b) > 1:
                    if stats.ttest_ind(x, b, equal_var=False).pvalue < 0.05:
                        c += " *"
                cells.append(c)
                for r in rs:
                    if m in r:
                        csv.append(f"{data},{v},{Path(r['run']).name},{m},{r[m]}")
            out.append(f"| {LABEL[v]} | {len(rs)} | " + " | ".join(cells) + " |")
        out.append("")
    out.append("`*` Welch t-test against LAP-GAN (replication), p < 0.05.")
    Path(root, "results_tables.md").write_text("\n".join(out), encoding="utf-8")
    Path(root, "results_long.csv").write_text("\n".join(csv), encoding="utf-8")
    try:
        print("\n".join(out))
    except UnicodeEncodeError:  # some Windows consoles
        print("\n".join(out).encode("ascii", "replace").decode())


if __name__ == "__main__":
    write_tables(sys.argv[1] if len(sys.argv) > 1 else "runs")
