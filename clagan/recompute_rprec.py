"""Replace R-precision in finished evaluations by its exact expectation (evaluate.r_precision).

The same images are generated again from the stored seeds; CLIP-S is recomputed as a check that they are the same.
Resumable: a finished run has "Rprec_rule" in eval.json, and the former value is kept as "Rprec_sampled".
Usage:  python -m clagan.recompute_rprec --runs runs --out runs_v2 [--only flowers_]
"""
import argparse
import json
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import CachedT2I, _nets, clip_embed, generate, get_device, load_generator, r_precision


@lru_cache(maxsize=1)
def _text(cache_dir, dataset, encoder, dev):
    ds = CachedT2I(cache_dir, dataset, "test", encoder)
    return ds, F.normalize(_nets(dev, False)[2].text(ds.captions), dim=1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs_v2")
    ap.add_argument("--only", default="")
    x = ap.parse_args()
    dev = get_device("auto")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75)
    clip, failed, todo = _nets(dev, False)[2], [], []
    for f in Path(x.out).glob("*/eval.json"):
        a = json.load(open(f.parent / "args.json"))
        todo.append((a["imsize"], a["dataset"], f.parent.name, f))
    for _, _, name, f in sorted(todo):
        e = json.load(open(f))
        if not name.startswith(x.only) or "Rprec_rule" in e:
            continue
        t = time.time()
        try:
            G, a = load_generator(Path(x.runs) / name, dev)
            ds, ti = _text(a["cache_dir"], a["dataset"], a["encoder"], dev)
            rows = np.arange(len(ds.emb))
            if e["n_gen"] < len(rows):
                rows = np.sort(np.random.default_rng(0).choice(rows, e["n_gen"], replace=False))
            for d, old in enumerate(e["draws"]):
                ie = clip_embed(generate(G, ds.emb[torch.from_numpy(rows)], dev, seed=1234 + d), clip, dev)
                cs = float(100 * np.clip((ie * ti[rows]).sum(1), 0, None).mean())
                if abs(cs - old["CLIPscore"]) > 2e-3:
                    raise RuntimeError(f"CLIP-S {cs} differs from the stored {old['CLIPscore']}")
                old["Rprec_sampled"], old["Rprec"] = old["Rprec"], r_precision(ie, ti, rows, ds.cap_img, ds.captions)
            e["Rprec_sampled"], e["Rprec"] = e["Rprec"], float(np.mean([d["Rprec"] for d in e["draws"]]))
            e["Rprec_rule"] = "exact expectation over 99 distractors with a different text"
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(e, indent=1))
            tmp.replace(f)
            print(f"{name} Rprec {e['Rprec_sampled']:.4f} -> {e['Rprec']:.4f}  {time.time() - t:.0f} s", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
    n = sum("Rprec_rule" in json.load(open(f)) for *_, f in todo)
    print(f"RPREC_DONE: {n} of {len(todo)} runs; failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
