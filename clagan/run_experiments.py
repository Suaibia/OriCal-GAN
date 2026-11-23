"""Run a grid of variants x seeds (train -> evaluate), skipping anything already finished,
then write results tables. Safe to stop and restart: it resumes where it left off.

Example (the main comparison):
  python -m clagan.run_experiments --dataset synth --variants la cla cla_csa --seeds 0 1 2 --epochs 60
"""
import argparse
import json
from pathlib import Path

from . import evaluate, train
from .aggregate import write_tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variants", nargs="+", default=["la", "cla", "cla_csa"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--max-iters", type=int, default=0)
    ap.add_argument("--imsize", type=int, default=128)
    ap.add_argument("--ngf", type=int, default=64)
    ap.add_argument("--ndf", type=int, default=64)
    ap.add_argument("--encoder", default="clip")
    ap.add_argument("--sim-w", type=float, default=1.0)
    ap.add_argument("--ca-coef", type=float, default=1.0)
    ap.add_argument("--max-gen", type=int, default=0)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rotation", default="rot90", choices=["rot90", "d4", "official"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for seed in a.seeds:          # seed-major order: every variant gets seed 0 before any gets seed 1
        for v in a.variants:
            run = Path(a.out_dir) / train.run_name(a.dataset, v, seed, a.rotation, a.imsize, a.tag)
            if not (run / "DONE").exists():
                train.main(["--dataset", a.dataset, "--variant", v, "--seed", str(seed), "--epochs", str(a.epochs),
                            "--max-iters", str(a.max_iters), "--imsize", str(a.imsize), "--ngf", str(a.ngf),
                            "--ndf", str(a.ndf), "--encoder", a.encoder, "--sim-w", str(a.sim_w),
                            "--ca-coef", str(a.ca_coef), "--out-dir", a.out_dir, "--cache-dir", a.cache_dir,
                            "--device", a.device, "--rotation", a.rotation, "--batch-size", str(a.batch_size),
                            "--tag", a.tag])
            if not (run / "eval.json").exists():
                evaluate.evaluate(run, a.max_gen, a.device, a.cache_dir, no_clip=(a.encoder != "clip"))
            write_tables(a.out_dir)
    print(json.dumps({"finished": True, "tables": str(Path(a.out_dir) / "results_tables.md")}))


if __name__ == "__main__":
    main()
