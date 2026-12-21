"""Evaluate a trained run (uses the EMA generator, as the official code does).

Metrics
  FID, KID x1e3     standard pytorch-fid Inception-v3 (2048-d pool), generated vs real test images
  CLIP-score        100 * cos(CLIP-ViT-B/16 image, text)   (evaluation CLIP != training CLIP)
  R-precision       1 true caption vs 99 random captions, CLIP-ViT-B/16
  SSIM              paper's metric: generated vs the paired ground-truth test image
  Diversity         1 - mean cosine similarity of Inception features across 4 noise draws per caption
  all datasets      orientation leakage: RotLeak, RotLeak_gap (generated - real), RotLeak_sym(_gap) on the
                    30% most rotation-ambiguous real test images (see leakage_metrics)
  synthetic only    attribute / view accuracy (logistic probes on ResNet-18 features of real images),
                    top-view coverage, per-view FID, orientation leakage (4-way rotation probe on
                    generated top-view images; real images give ~0.25 = chance)

Usage:  python -m clagan.evaluate runs/synth_cla_csa_s0
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import models as M
from .common import CachedT2I, get_device, to_model_images, to_uint8, torch_load


# ----------------------------------------------------------------------------- feature extractors
class Inception:
    def __init__(self, dev):
        from pytorch_fid.inception import InceptionV3
        self.m = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, u8, bs=32):
        out = []
        for i in range(0, len(u8), bs):
            x = torch.from_numpy(np.ascontiguousarray(u8[i:i + bs])).to(self.dev).permute(0, 3, 1, 2).float() / 255
            out.append(self.m(x)[0].flatten(1).cpu())
        return torch.cat(out).numpy().astype(np.float64)


class ResNetFeats:
    def __init__(self, dev):
        import torchvision
        try:
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        except AttributeError:
            m = torchvision.models.resnet18(pretrained=True)
        m.fc = torch.nn.Identity()
        self.m = m.to(dev).eval()
        self.dev = dev
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, u8, bs=32):
        out = []
        for i in range(0, len(u8), bs):
            x = torch.from_numpy(np.ascontiguousarray(u8[i:i + bs])).to(self.dev).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            out.append(self.m((x - self.mean) / self.std).cpu())
        return torch.cat(out).numpy()


def fid(f1, f2):
    """Frechet distance; tr(sqrt(S1 S2)) computed via eigenvalues of sqrt(S1) S2 sqrt(S1) (stable even for
    small samples, where scipy.linalg.sqrtm can return complex values). Same value as pytorch-fid otherwise."""
    m1, m2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    w, V = np.linalg.eigh(s1)
    r1 = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    tr_sqrt = np.sqrt(np.clip(np.linalg.eigvalsh(r1 @ s2 @ r1), 0, None)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def kid(f1, f2, n_sub=50, sub=1000, seed=0):
    rng = np.random.default_rng(seed)
    d, m = f1.shape[1], min(sub, len(f1), len(f2))
    vals = []
    for _ in range(n_sub):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


# ----------------------------------------------------------------------------- generation
def load_generator(run, dev):
    ck = torch_load(Path(run) / "G_final.pt", dev)
    a = ck["args"]
    t_dim = 512
    G = M.Generator(a["imsize"], a["ngf"], 100, t_dim).to(dev)
    G.load_state_dict(ck["G_ema"])
    return G.eval(), a


@torch.no_grad()
def generate(G, emb, dev, seed=1234, bs=50):
    """Deterministic for a given seed: both noise sources (z and the conditioning augmentation) come from one
    seeded CPU generator, so repeated evaluations give the same images."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(emb), bs):
        t = emb[i:i + bs].to(dev)
        z = torch.randn(len(t), 100, generator=g).to(dev)
        eps = torch.randn(len(t), G.c_dim, generator=g).to(dev)  # conditioning-augmentation noise
        out.append(to_uint8(G(z, t, eps)[0][-1]))
    return np.concatenate(out)


# ----------------------------------------------------------------------------- orientation leakage (any dataset)
def rot_predictability(u8, rnet, n=400, seed=0):
    """How well a 4-way rotation can be predicted *within* a set of images: rotate each image 4x, ResNet-18
    features, 5-fold GroupKFold logistic regression (all 4 copies of an image in the same fold).
    0.25 = rotation not identifiable (symmetric content); 1.0 = perfectly oriented content."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    if len(u8) > n:
        u8 = u8[np.sort(np.random.default_rng(seed).choice(len(u8), n, replace=False))]
    if len(u8) < 10:
        return float("nan")
    rots = np.concatenate([np.rot90(u8, k, axes=(1, 2)) for k in range(4)])
    y = np.repeat(np.arange(4), len(u8))
    grp = np.tile(np.arange(len(u8)), 4)
    Fr = rnet(rots)
    Fr = (Fr - Fr.mean(0)) / (Fr.std(0) + 1e-6)
    accs = []
    for tr, te in GroupKFold(5).split(Fr, y, grp):
        accs.append((LogisticRegression(max_iter=1000, C=0.1).fit(Fr[tr], y[tr]).predict(Fr[te]) == y[te]).mean())
    return float(np.mean(accs))


def real_ambiguity(ds_tr, ds_te, imsize, rnet, cache_root, n_train=2000):
    """Per-image rotation ambiguity of the REAL test images: a 4-way rotation probe is trained on rotated real
    TRAIN images; ambiguity(i) = 1 - mean_k p(k | R_k x_i).  Cached in cache/<dataset>/rotprobe_<imsize>.npy."""
    f = Path(cache_root) / f"rotamb_test_{imsize}.npy"
    if f.exists():
        return np.load(f)
    from sklearn.linear_model import LogisticRegression
    print("  training the real-data rotation probe (once per dataset) ...")
    sel = np.sort(np.random.default_rng(0).choice(len(ds_tr), min(n_train, len(ds_tr)), replace=False))
    tr = to_uint8(torch.cat([to_model_images(torch.from_numpy(np.ascontiguousarray(ds_tr.imgs[sel[i:i + 500]])),
                                             imsize, 2, False, ds_tr.crop)[-1] for i in range(0, len(sel), 500)]))
    te = to_uint8(torch.cat([to_model_images(torch.from_numpy(np.ascontiguousarray(ds_te.imgs[i:i + 500])),
                                             imsize, 2, False, ds_te.crop)[-1] for i in range(0, len(ds_te), 500)]))
    Xtr = rnet(np.concatenate([np.rot90(tr, k, axes=(1, 2)) for k in range(4)]))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=0.1).fit((Xtr - mu) / sd, np.repeat(np.arange(4), len(tr)))
    P = np.zeros(len(te))
    for k in range(4):
        P += clf.predict_proba((rnet(np.rot90(te, k, axes=(1, 2))) - mu) / sd)[:, k]
    amb = 1 - P / 4
    np.save(f, amb)
    return amb


_REAL = {}


def _real_predictability(u8, rnet, tag):
    """rot_predictability of a set of real images, computed once per process (it does not depend on the run)."""
    key = (tag, u8.shape, hash(u8.tobytes()))
    if key not in _REAL:
        _REAL[key] = rot_predictability(u8, rnet)
    return _REAL[key]


def leakage_metrics(gen, img_of, real, ds_tr, ds_te, imsize, rnet, cache_root, sym_frac=0.3):
    """RotLeak      rotation predictability of generated images (all)
       RotLeak_gap  RotLeak(generated) - RotLeak(real test)            > 0 : invented orientation cues
       RotLeak_sym  the same on the captions whose real image is among the 30% most rotation-ambiguous
                    real test images (top-view flowers etc.) - where label augmentation is biased
       RotLeak_sym_gap"""
    out = {}
    out["RotLeak"] = rot_predictability(gen, rnet)
    out["RotLeak_real"] = _real_predictability(real, rnet, "all")
    out["RotLeak_gap"] = out["RotLeak"] - out["RotLeak_real"]
    amb = real_ambiguity(ds_tr, ds_te, imsize, rnet, cache_root)
    sym_imgs = np.where(amb >= np.quantile(amb, 1 - sym_frac))[0]
    gsel = np.isin(img_of, sym_imgs)
    out["RotLeak_sym"] = rot_predictability(gen[gsel], rnet)
    out["RotLeak_sym_real"] = _real_predictability(real[sym_imgs], rnet, "sym")
    out["RotLeak_sym_gap"] = out["RotLeak_sym"] - out["RotLeak_sym_real"]
    return out


# ----------------------------------------------------------------------------- synthetic-set probes
def synth_metrics(gen, gen_attrs, ds_tr, ds_te, real_te_u8, imsize, rnet, inc_gen, inc_real, cache_root):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    import pickle
    pfile = cache_root / f"probes_{imsize}.pkl"
    keys = ["view", "color", "size", "n", "shape", "center", "bg", "leaves", "sky"]
    if pfile.exists():
        sc, probes = pickle.load(open(pfile, "rb"))
    else:
        print("  training attribute probes on real images (once) ...")
        tr_u8 = to_uint8(torch.cat([to_model_images(torch.from_numpy(np.ascontiguousarray(ds_tr.imgs[i:i + 500])),
                                                    imsize, 2, False, ds_tr.crop)[-1]
                                    for i in range(0, len(ds_tr), 500)]))
        Xtr = rnet(tr_u8)
        sc = StandardScaler().fit(Xtr)
        probes = {}
        for k in keys:
            y = np.array([str(a.get(k, "NA")) for a in ds_tr.attrs])
            m = y != "NA"
            probes[k] = LogisticRegression(max_iter=2000, C=0.5).fit(sc.transform(Xtr[m]), y[m])
        pickle.dump((sc, probes), open(pfile, "wb"))
    Fg = sc.transform(rnet(gen))
    res, accs = {}, {}
    for k, clf in probes.items():
        m = np.array([k in a for a in gen_attrs])
        if m.any():
            y = np.array([str(a[k]) for a in gen_attrs if k in a])
            accs[k] = float((clf.predict(Fg[m]) == y).mean())
    res["attr_acc"] = accs
    res["AttrAcc"] = float(np.mean([v for k, v in accs.items() if k != "view"]))
    res["ViewAcc"] = accs["view"]
    top = np.array([a["view"] == "top" for a in gen_attrs])
    rtop = np.array([a["view"] == "top" for a in ds_te.attrs])
    pv = probes["view"].predict(Fg)
    res["TopCoverage"] = float((pv[top] == "top").mean())
    res["FID_top"] = fid(inc_gen[top], inc_real[rtop])
    res["FID_side"] = fid(inc_gen[~top], inc_real[~rtop])

    def leak(u8):
        u8 = u8[:400]
        rots = np.concatenate([np.rot90(u8, k, axes=(1, 2)) for k in range(4)])
        y = np.repeat(np.arange(4), len(u8))
        grp = np.tile(np.arange(len(u8)), 4)
        Fr = rnet(rots)
        Fr = (Fr - Fr.mean(0)) / (Fr.std(0) + 1e-6)
        accs_ = []
        for tr, te in GroupKFold(5).split(Fr, y, grp):
            accs_.append((LogisticRegression(max_iter=1000, C=0.1).fit(Fr[tr], y[tr]).predict(Fr[te]) == y[te]).mean())
        return float(np.mean(accs_))
    res["RotLeak_top"] = leak(gen[top])
    res["RotLeak_top_real"] = leak(real_te_u8[rtop])
    return res


# ----------------------------------------------------------------------------- main
@lru_cache(maxsize=None)
def _nets(dev, no_clip=False):
    """Feature extractors, loaded once per process."""
    from .encode_text import CLIP_EVAL, CLIPWrap
    return Inception(dev), ResNetFeats(dev), None if no_clip else CLIPWrap(CLIP_EVAL, dev)


@lru_cache(maxsize=1)
def _reference(cache_dir, dataset, encoder, imsize, dev, no_clip=False):
    """Everything that depends on the dataset only: test/train sets, real test images, their Inception features
    and the CLIP embeddings of all test captions."""
    inc, _, clip = _nets(dev, no_clip)
    ds_te = CachedT2I(cache_dir, dataset, "test", encoder)
    ds_tr = CachedT2I(cache_dir, dataset, "train", encoder)
    real = to_uint8(torch.cat([to_model_images(torch.from_numpy(np.ascontiguousarray(ds_te.imgs[i:i + 500])),
                                               imsize, 2, False, ds_te.crop)[-1] for i in range(0, len(ds_te), 500)]))
    ti = None if no_clip else F.normalize(clip.text(ds_te.captions), dim=1).numpy()
    return ds_te, ds_tr, real, inc(real), ti


def clip_embed(gen, clip, dev):
    """Normalised CLIP image embeddings of uint8 images."""
    with torch.no_grad():
        return torch.cat([F.normalize(clip.image(torch.from_numpy(gen[i:i + 32]).to(dev).permute(0, 3, 1, 2).float()
                                                 / 127.5 - 1).float(), dim=1).cpu()
                          for i in range(0, len(gen), 32)]).numpy()


def r_precision(ie, ti, rows, cap_img, captions, n_neg=99):
    """Probability that the own caption scores higher than 99 captions drawn at random, without replacement, from the
    test captions of other images whose text differs from the own caption. The probability over all possible draws is
    computed in closed form (hypergeometric), so the result does not depend on one random set of distractors."""
    from scipy.special import gammaln
    cap_img, p = np.asarray(cap_img), []
    text = np.unique(np.asarray(captions), return_inverse=True)[1].reshape(-1)
    log_c = lambda n, k: gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    for s in range(0, len(rows), 1000):
        r = rows[s:s + 1000]
        S = ie[s:s + 1000] @ ti.T
        ok = (cap_img[None] != cap_img[r][:, None]) & (text[None] != text[r][:, None])
        n, better = ok.sum(1), ((S >= S[np.arange(len(r)), r][:, None]) & ok).sum(1)
        assert n.min() >= n_neg
        good = n - better
        p.append(np.where(good >= n_neg, np.exp(log_c(np.maximum(good, n_neg), n_neg) - log_c(n, n_neg)), 0.0))
    return float(np.concatenate(p).mean())


def evaluate_draw(G, a, rows, seed, cache_dir, dev, no_clip=False):
    """All metrics for one noise draw."""
    from skimage.metrics import structural_similarity as ssim
    inc, rnet, clip = _nets(dev, no_clip)
    ds_te, ds_tr, real, fr, ti = _reference(cache_dir, a["dataset"], a["encoder"], a["imsize"], dev, no_clip)
    root = Path(cache_dir) / a["dataset"]
    emb, img_of = ds_te.emb[torch.from_numpy(rows)], ds_te.cap_img[rows]
    gen = generate(G, emb, dev, seed=seed)
    fg = inc(gen)
    out = {"FID": fid(fg, fr), "KIDx1e3": kid(fg, fr) * 1e3}
    out.update(leakage_metrics(gen, img_of, real, ds_tr, ds_te, a["imsize"], rnet, root))
    sub = np.random.default_rng(1).choice(len(gen), min(1000, len(gen)), replace=False)
    out["SSIM"] = float(np.mean([ssim(gen[i], real[img_of[i]], channel_axis=2, data_range=255) for i in sub]))
    sel = np.random.default_rng(2).choice(len(emb), min(200, len(emb)), replace=False)
    f4 = inc(generate(G, emb[torch.from_numpy(sel)].repeat_interleave(4, 0), dev, seed=seed + 500000))
    f4 = f4.reshape(len(sel), 4, -1)
    f4 = f4 / np.linalg.norm(f4, axis=2, keepdims=True)
    out["Div"] = float(1 - np.mean([(x @ x.T)[np.triu_indices(4, 1)].mean() for x in f4]))
    if not no_clip:
        ie, tt = clip_embed(gen, clip, dev), ti[rows]
        out["CLIPscore"] = float(100 * np.clip((ie * tt).sum(1), 0, None).mean())
        out["Rprec"] = r_precision(ie, ti, rows, ds_te.cap_img, ds_te.captions)
    if a["dataset"] == "synth":
        out.update(synth_metrics(gen, [ds_te.attrs[i] for i in img_of], ds_tr, ds_te, real, a["imsize"], rnet, fg, fr,
                                 root))
    return out


def evaluate(run, max_gen=0, device="auto", cache_dir=None, draws=1, out_dir=None, no_clip=False):
    """Evaluate one run and write eval.json (to out_dir if given). Metrics are averaged over `draws` noise seeds and
    the single draws are stored too. A missing metric raises an error; nothing is skipped silently."""
    dev = get_device(device)
    if dev.type == "cuda":  # keep the allocator inside the GPU: spilling into shared memory is very slow
        torch.cuda.set_per_process_memory_fraction(0.75)
    G, a = load_generator(run, dev)
    cache_dir = cache_dir or a["cache_dir"]
    n_cap = len(CachedT2I(cache_dir, a["dataset"], "test", a["encoder"]).emb)
    # caption set: every test caption (paper protocol), optionally a fixed random subset
    rows = np.arange(n_cap)
    if max_gen and max_gen < n_cap:
        rows = np.sort(np.random.default_rng(0).choice(rows, max_gen, replace=False))
    per = [evaluate_draw(G, a, rows, 1234 + d, cache_dir, dev, no_clip) for d in range(draws)]
    out = {"run": str(run), "n_gen": int(len(rows)), "imsize": a["imsize"], "n_draws": draws}
    for k, v in per[0].items():
        out[k] = {q: float(np.mean([p[k][q] for p in per])) for q in v} if isinstance(v, dict) else \
            float(np.mean([p[k] for p in per]))
    out["draws"] = per
    need = ["FID", "KIDx1e3", "RotLeak_gap", "RotLeak_sym_gap"] + ([] if no_clip else ["CLIPscore", "Rprec"])
    bad = [k for k in need if not np.isfinite(out[k])]
    if bad:
        raise RuntimeError(f"{run}: metrics {bad} are not finite")
    dst = Path(out_dir or run)
    dst.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst / "eval.json", "w"), indent=1)
    print(dst.name, json.dumps({k: round(out[k], 4) for k in need}), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--max-gen", type=int, default=0, help="0 = all test captions (paper protocol)")
    ap.add_argument("--draws", type=int, default=1, help="noise draws to average over")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-clip", action="store_true", help="skip CLIP-S and R-precision (offline smoke test)")
    ap.add_argument("--out-dir", default=None, help="write eval.json here instead of into the run folder")
    x = ap.parse_args()
    evaluate(x.run, x.max_gen, x.device, x.cache_dir, x.draws, x.out_dir, x.no_clip)
