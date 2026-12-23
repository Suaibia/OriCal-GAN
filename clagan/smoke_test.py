"""5-10 minute end-to-end check that everything is installed and runs (CPU is fine).
It builds a tiny synthetic set, encodes captions with the offline TF-IDF encoder, trains every variant
for a few iterations at 64 px, and evaluates one of them.  The numbers are meaningless - this only
checks that the code runs.  Usage:  python -m clagan.smoke_test
"""
import shutil
import subprocess
import sys
from pathlib import Path


def run(args):
    print("\n>>> python -m " + " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m"] + args)
    if r.returncode != 0:
        print("\nSMOKE TEST FAILED at the step above. Copy the error message and send it to me.")
        sys.exit(1)


def main():
    cache, out = Path("smoke_cache"), Path("smoke_runs")
    shutil.rmtree(out, ignore_errors=True)
    if not (cache / "synth" / "meta.json").exists():
        run(["clagan.prepare_data", "--dataset", "synth", "--n-train", "200", "--n-test", "60",
             "--cache-dir", str(cache)])
    run(["clagan.encode_text", "--dataset", "synth", "--encoder", "tfidf", "--cache-dir", str(cache)])
    common = ["--dataset", "synth", "--encoder", "tfidf", "--cache-dir", str(cache), "--out-dir", str(out),
              "--imsize", "64", "--ngf", "16", "--ndf", "16", "--batch-size", "8", "--epochs", "1",
              "--max-iters", "3", "--sim-w", "0"]
    for v in ["la", "cla", "cla_csa", "marg", "clan", "nossl", "la_csa", "disc", "disc_csa"]:
        run(["clagan.train", "--variant", v] + common)
    for v in ["la", "cla_csa"]:                      # dihedral group D4 (K = 8)
        run(["clagan.train", "--variant", v, "--rotation", "d4"] + common)
    run(["clagan.evaluate", str(out / "synth_cla_csa_s0"), "--max-gen", "60", "--no-clip", "--cache-dir", str(cache)])
    run(["clagan.evaluate", str(out / "synth-d4_cla_csa_s0"), "--max-gen", "60", "--no-clip", "--cache-dir", str(cache)])
    run(["clagan.evaluate", str(out / "synth_disc_s0"), "--max-gen", "60", "--no-clip", "--cache-dir", str(cache)])
    run(["clagan.aggregate", str(out)])
    print("\nSMOKE TEST PASSED - the code runs end to end on this machine.")


if __name__ == "__main__":
    main()
