"""SymFlowers-T2I: attribute accuracy on the attributes that each caption mentions (AttrAcc_mentioned in eval.json).

The captions omit about a third of the attributes, so AttrAcc over all attributes also scores content the text never
asked for. The images are generated again from the stored seeds; AttrAcc is recomputed as a check that they are the same.
Usage:  python -m clagan.recompute_attracc --runs runs --out runs_v2
"""
import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch

from .evaluate import CachedT2I, ResNetFeats, generate, get_device, load_generator
from .synth_render import NPET


def mentioned(cap, a):
    """Which attributes of the image does this caption state?"""
    w = set(re.findall(r"[a-z]+", cap))
    out = {"color": a["color"] in w, "size": a["size"] in w}
    if a["view"] == "top":
        out.update(n=NPET[a["n"]] in w, shape=bool(w & ({"pointed", "sharp"} if a["shape"] == "pointed"
                                                         else {"rounded", "round"})),
                   center=bool(w & {"center", "middle"}), bg="background" in w)
    else:
        out.update(leaves=bool(w & {"leaf", "leaves"}), sky="sky" in w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs_v2")
    x = ap.parse_args()
    dev = get_device("auto")
    rnet, ds = ResNetFeats(dev), None
    for f in sorted(Path(x.out).glob("synth*/eval.json")):
        e = json.load(open(f))
        if "AttrAcc_mentioned" in e:
            continue
        G, a = load_generator(Path(x.runs) / f.parent.name, dev)
        if ds is None:
            ds = CachedT2I(a["cache_dir"], "synth", "test", a["encoder"])
            sc, probes = pickle.load(open(Path(a["cache_dir"]) / "synth" / f"probes_{a['imsize']}.pkl", "rb"))
        rows = np.sort(np.random.default_rng(0).choice(len(ds.emb), e["n_gen"], replace=False))
        at = [ds.attrs[i] for i in ds.cap_img[rows]]
        ment = [mentioned(ds.captions[r], t) for r, t in zip(rows, at)]
        for d, old in enumerate(e["draws"]):
            F = sc.transform(rnet(generate(G, ds.emb[torch.from_numpy(rows)], dev, seed=1234 + d)))
            every, only = [], []
            for k, clf in probes.items():
                if k == "view":
                    continue
                has = np.array([k in t for t in at])
                ok = clf.predict(F[has]) == np.array([str(t[k]) for t in at if k in t])
                every.append(ok.mean())
                only.append(ok[np.array([m[k] for m, t in zip(ment, at) if k in t])].mean())
            if abs(np.mean(every) - old["AttrAcc"]) > 2e-3:
                raise RuntimeError(f"{f.parent.name}: AttrAcc {np.mean(every)} differs from stored {old['AttrAcc']}")
            old["AttrAcc_mentioned"] = float(np.mean(only))
        e["AttrAcc_mentioned"] = float(np.mean([q["AttrAcc_mentioned"] for q in e["draws"]]))
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(e, indent=1))
        tmp.replace(f)
        print(f"{f.parent.name} AttrAcc {e['AttrAcc']:.3f} mentioned {e['AttrAcc_mentioned']:.3f}", flush=True)
    print("ATTR_DONE", flush=True)


if __name__ == "__main__":
    main()
