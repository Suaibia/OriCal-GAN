"""Train LAP-GAN (replication) or the proposed CLA-GAN variants.

variants
  la       LAP-GAN: label-augmented discriminators, hard (real,k) generator targets     [baseline]
  cla      + calibrated label augmentation (proposed component i)
  cla_csa  + contrastive semantic alignment = full CLA-GAN (proposed)
  la_csa   LAP-GAN + CSA only (ablation)
  marg     rotation-marginalised generator realism, no rotation target (ablation)
  clan     CLA with the outputs normalised over all 2K classes, as in the analysis (ablation)
  disc     Hou et al. (NeurIPS 2021) SSGAN-LA discrepancy generator loss (unbiased baseline)
  disc_csa disc + CSA (baseline)
  nossl    no rotation self-supervision, K=1 (ablation)

Example:  python -m clagan.train --dataset synth --variant cla_csa --seed 0 --epochs 60
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import models as M
from .common import CachedT2I, get_device, rotate, save_grid, seed_all, to_model_images, to_uint8, torch_load

VARIANTS = {"la": ("hard", False), "cla": ("cla", False), "cla_csa": ("cla", True),
            "la_csa": ("hard", True), "marg": ("marg", False), "nossl": ("hard", False),
            "disc": ("disc", False), "disc_csa": ("disc", True), "clan": ("clan", False)}


def run_name(dataset, variant, seed, rotation="rot90", imsize=None, tag=""):
    """runs/<dataset>[-d4][-128px][-tag]_<variant>_s<seed>; the default (rot90, 64 px) keeps the old names."""
    d = dataset + ("" if rotation == "rot90" else f"-{rotation}")
    if imsize and imsize != 64:
        d += f"-{imsize}px"
    if tag:
        d += f"-{tag}"
    return f"{d}_{variant}_s{seed}"


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--variant", default="cla_csa", choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoder", default="clip", choices=["clip", "tfidf"])
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--imsize", type=int, default=128, help="final resolution: 64 (stages 32/64) or 128 (64/128)")
    p.add_argument("--ngf", type=int, default=64)
    p.add_argument("--ndf", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max-iters", type=int, default=0, help="stop after this many iterations (0 = use epochs)")
    p.add_argument("--lr", type=float, default=2e-4)
    # loss weights (defaults = LAP-GAN paper / official code)
    p.add_argument("--img-coef", type=float, default=1.0, help="alpha: image-realism weight in D")
    p.add_argument("--img-coef-gen", type=float, default=1.0, help="beta: image-realism weight in G")
    p.add_argument("--fm", type=float, default=1.0, help="gamma: feature matching")
    p.add_argument("--l1", type=float, default=1.0, help="delta: L1 distance")
    p.add_argument("--ca-coef", type=float, default=1.0, help="epsilon: CA KL (paper: 5.0 for COCO)")
    p.add_argument("--pl", type=float, default=0.01, help="perceptual loss weight")
    p.add_argument("--sim-w", type=float, default=1.0, help="CLIP text-image similarity weight (0 = off)")
    p.add_argument("--official-sim-sign", action="store_true",
                   help="ADD the similarity to the G loss as the public code does (paper Eq. 17 subtracts it)")
    p.add_argument("--rotation", default="rot90", choices=["rot90", "d4", "official"],
                   help="transformation group: rot90 (K=4), d4 = rotations x mirror (K=8), official LAP-GAN")
    p.add_argument("--tag", default="", help="extra suffix for the run directory")
    p.add_argument("--lam-csa", type=float, default=1.0)
    p.add_argument("--tau-csa", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--sample-every", type=int, default=5, help="epochs between sample grids")
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    a = get_args(argv)
    seed_all(a.seed)
    dev = get_device(a.device)
    mode, use_csa = VARIANTS[a.variant]
    K = 1 if a.variant == "nossl" else (8 if a.rotation == "d4" else 4)
    if dev.type == "cuda":  # safe speed-ups (do not change the maths)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    run = Path(a.out_dir) / run_name(a.dataset, a.variant, a.seed, a.rotation, a.imsize, a.tag)
    run.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(run / "args.json", "w"), indent=1)
    print(f"Run dir: {run}  | device: {dev}  | variant: {a.variant} (G-mode={mode}, CSA={use_csa}, K={K})")

    ds = CachedT2I(a.cache_dir, a.dataset, "train", a.encoder)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True,
                                     num_workers=a.num_workers)
    t_dim = ds.emb.shape[1]
    emb_all = ds.emb.to(dev)
    res = [a.imsize // 2, a.imsize]

    G = M.Generator(a.imsize, a.ngf, 100, t_dim).to(dev)
    Ds = [M.Discriminator(r, a.ndf, t_dim, K).to(dev) for r in res]
    for m in [G] + Ds:
        m.apply(M.weights_init)
    G_ema = M.Generator(a.imsize, a.ngf, 100, t_dim).to(dev)
    G_ema.load_state_dict(G.state_dict())
    for p in G_ema.parameters():
        p.requires_grad_(False)
    optG = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.5, 0.999))
    optD = [torch.optim.Adam(d.parameters(), lr=a.lr, betas=(0.5, 0.999)) for d in Ds]
    vgg = M.VGGRelu22().to(dev) if a.pl > 0 else None
    clip = None
    if a.sim_w > 0:
        if a.encoder != "clip":
            print("  note: --sim-w needs the CLIP encoder; disabling the similarity loss")
            a.sim_w = 0
        else:
            from .encode_text import CLIP_TRAIN, CLIPWrap
            clip = CLIPWrap(CLIP_TRAIN, dev)

    start_epoch, it = 0, 0
    ck = run / "checkpoint.pt"
    if ck.exists():
        st = torch_load(ck, dev)
        G.load_state_dict(st["G"]); G_ema.load_state_dict(st["G_ema"]); optG.load_state_dict(st["optG"])
        for d, o, sd, so in zip(Ds, optD, st["D"], st["optD"]):
            d.load_state_dict(sd); o.load_state_dict(so)
        start_epoch, it = st["epoch"] + 1, st["it"]
        print(f"  resumed from epoch {start_epoch}")

    # fixed batch for sample grids
    g = torch.Generator().manual_seed(1234)
    fix_rows = torch.randint(0, len(ds.emb), (32,), generator=g)
    fix_t = emb_all[fix_rows.to(dev)]
    fix_z = torch.randn(32, 100, generator=g).to(dev)

    logf = open(run / "log.csv", "a", newline="")
    logw = None
    t0 = time.time()
    done = False
    for epoch in range(start_epoch, a.epochs):
        G.train()
        for d in Ds:
            d.train()
        agg = {}
        for u8, j in dl:
            B = u8.size(0)
            reals = to_model_images(u8.to(dev), a.imsize, 2, True, ds.crop)
            t = emb_all[j.to(dev)]
            z = torch.randn(B, 100, device=dev)
            fakes, mu, logvar = G(z, t)
            te = t.repeat(K, 1)
            tme = torch.cat((te[1:], te[:1]), 0)  # mismatched captions (official construction)
            n = K * B
            T_real = M.la_targets(n, B, K, True, dev)
            T_fake = M.la_targets(n, B, K, False, dev)
            st = {}
            # ------------------------------------------------ discriminators
            saved = []
            for i, D in enumerate(Ds):
                optD[i].zero_grad(set_to_none=True)
                xr = rotate(reals[i], K, a.rotation)
                xf = rotate(fakes[i].detach(), K, a.rotation)
                hr, cr, ur = D(xr, te)
                _, cw, _ = D(xr, tme)
                _, cf, uf = D(xf, te)
                d_r = (M.bce_sum(ur, T_real) + M.bce_sum(uf, T_fake)) * a.img_coef
                d_f = M.bce_sum(cr, T_real) + 0.5 * (M.bce_sum(cf, T_fake) + M.bce_sum(cw, T_fake))
                d_loss = d_r + d_f
                if use_csa:
                    l_c, acc = M.info_nce(D.csa_img(hr[:B].flatten(1)), D.csa_txt(t), a.tau_csa)
                    d_loss = d_loss + a.lam_csa * n * l_c  # scaled to the per-row sum used by the BCE terms
                    st[f"csaD{i+1}"] = l_c.item()
                d_loss.backward()
                optD[i].step()
                with torch.no_grad():  # calibration targets for CLA (pre-update D, detached)
                    q_unc = M.real_posterior(ur, K)
                    q_cond = M.real_posterior(cr, K)
                    k_true = torch.arange(n, device=dev) // B
                    st[f"D{i+1}"] = d_loss.item()
                    st[f"rotacc_real{i+1}"] = (ur[:, 0::2].argmax(1) == k_true).float().mean().item()
                    st[f"qent{i+1}"] = -(q_unc * q_unc.clamp_min(1e-8).log()).sum(1).mean().item()
                saved.append((q_unc, q_cond))
            # ------------------------------------------------ generator
            optG.zero_grad(set_to_none=True)
            g_loss = 0.0
            pl = 0.0
            for i, D in enumerate(Ds):
                xr = rotate(reals[i], K, a.rotation)
                xf = rotate(fakes[i], K, a.rotation)
                hf, cf, uf = D(xf, te)
                with torch.no_grad():
                    hr = D(xr, te)[0]
                q_unc, q_cond = saved[i]
                g_b = M.gen_realism(cf, B, K, mode, q_cond) + a.img_coef_gen * M.gen_realism(uf, B, K, mode, q_unc)
                g_l1 = F.l1_loss(xf, xr)
                g_fm = F.mse_loss(hf.mean(0), hr.mean(0))
                g_loss = g_loss + g_b + a.l1 * g_l1 + a.fm * g_fm
                if use_csa:
                    l_c, _ = M.info_nce(D.csa_img(hf[:B].flatten(1)), D.csa_txt(t), a.tau_csa)
                    g_loss = g_loss + a.lam_csa * n * l_c
                    st[f"csaG{i+1}"] = l_c.item()
                if vgg is not None:
                    pl = pl + F.mse_loss(vgg(xf), vgg(xr))
                st[f"Gb{i+1}"] = g_b.item()
                st[f"l1_{i+1}"] = g_l1.item()
            if vgg is not None:
                g_loss = g_loss + a.pl * pl / len(Ds)
                st["pl"] = float(pl) / len(Ds)
            l_kl = M.kl_loss(mu, logvar)
            g_loss = g_loss + a.ca_coef * l_kl
            if clip is not None:
                sim = F.cosine_similarity(clip.image(fakes[-1]), t).mean()
                g_loss = g_loss + (a.sim_w * sim if a.official_sim_sign else -a.sim_w * sim)
                st["clip_sim"] = sim.item()
            g_loss.backward()
            optG.step()
            with torch.no_grad():
                for pe, pg in zip(G_ema.parameters(), G.parameters()):
                    pe.mul_(a.ema).add_(pg.detach(), alpha=1 - a.ema)
                for be, bg in zip(G_ema.buffers(), G.buffers()):
                    be.copy_(bg)
            st["G"] = float(g_loss)
            st["kl"] = l_kl.item()
            for k_, v_ in st.items():
                agg.setdefault(k_, []).append(v_)
            it += 1
            if it % 50 == 0:
                print(f"  ep {epoch+1} it {it}  D2 {st['D2']:.1f}  G {st['G']:.1f}  "
                      f"rot-acc(real) {st['rotacc_real2']:.2f}  [{time.time()-t0:.0f}s]", flush=True)
            if a.max_iters and it >= a.max_iters:
                done = True
                break
        # ------------------------------------------------ end of epoch
        row = {"epoch": epoch + 1, "it": it, "time_s": round(time.time() - t0)}
        row.update({k_: round(float(np.mean(v_)), 5) for k_, v_ in agg.items()})
        if logw is None:
            logw = csv.DictWriter(logf, fieldnames=list(row.keys()), extrasaction="ignore")
            if logf.tell() == 0:
                logw.writeheader()
        logw.writerow(row)
        logf.flush()
        print(f"Epoch {epoch+1}/{a.epochs} done: " + ", ".join(f"{k_}={v_}" for k_, v_ in list(row.items())[3:9]))
        state = {"G": G.state_dict(), "G_ema": G_ema.state_dict(), "optG": optG.state_dict(),
                 "D": [d.state_dict() for d in Ds], "optD": [o.state_dict() for o in optD],
                 "epoch": epoch, "it": it}
        torch.save(state, ck)
        torch.save({"G_ema": G_ema.state_dict(), "args": vars(a), "epoch": epoch + 1}, run / "G_final.pt")
        if (epoch + 1) % a.sample_every == 0 or done or epoch + 1 == a.epochs:
            G_ema.eval()
            with torch.no_grad():
                x = G_ema(fix_z, fix_t)[0][-1]
            save_grid(to_uint8(x), run / f"samples_ep{epoch+1:04d}.png")
        if done:
            break
    open(run / "DONE", "w").write(str(it))
    print(f"Finished: {it} iterations in {time.time()-t0:.0f}s. Model: {run / 'G_final.pt'}")
    return run


if __name__ == "__main__":
    main()
