"""Evaluate every trained run with one fixed protocol, in one environment (resumable).

64 px runs: 2,000 fixed test captions, metrics averaged over 3 noise draws. 128 px runs: every test caption, 1 draw.
Results go to <out>/<run>/eval.json together with args.json and log.csv; the run folders are only read.
Usage:  python -m clagan.reevaluate --runs runs --out runs_v2 [--only flowers_]
"""
import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

from .evaluate import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs_v2")
    ap.add_argument("--only", default="", help="only runs whose name starts with this")
    ap.add_argument("--draws64", type=int, default=3)
    a = ap.parse_args()
    runs = []
    for f in Path(a.runs).glob("*/G_final.pt"):
        cfg = json.load(open(f.parent / "args.json"))
        runs.append((cfg["imsize"], cfg["dataset"], f.parent.name, f.parent))
    failed = []
    for imsize, _, name, run in sorted(runs):
        dst = Path(a.out) / name
        if not name.startswith(a.only) or (dst / "eval.json").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("args.json", "log.csv"):
            shutil.copy(run / f, dst / f)
        t = time.time()
        try:
            evaluate(run, 2000 if imsize == 64 else 0, draws=a.draws64 if imsize == 64 else 1, out_dir=dst)
            print(f"  {time.time() - t:.0f} s", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
    done = len(list(Path(a.out).glob("*/eval.json")))
    print(f"REEVAL_DONE: {done} of {len(runs)} runs evaluated; failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
