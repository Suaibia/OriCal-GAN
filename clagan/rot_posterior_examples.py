"""Real-image rotation posteriors for the concept figure (Fig. 3 of the manuscript).

Trains the same 4-way rotation probe as evaluate.real_ambiguity (ResNet-18 features, logistic regression, 2,000
rotated real Oxford-102 training images at 64 px) and stores, for every real test image x and every rotation k,
the probe's posterior over the four rotations of T_k x. Saved to cache/flowers/rotpost_test_64.npz.
Usage:  python -m clagan.rot_posterior_examples
"""
from pathlib import Path

import numpy as np
import torch

from .common import CachedT2I, get_device, to_model_images, to_uint8
from .evaluate import ResNetFeats


def main(cache="cache", imsize=64, n_train=2000):
    dev = get_device("auto")
    tr_ds = CachedT2I(cache, "flowers", "train", "clip")
    te_ds = CachedT2I(cache, "flowers", "test", "clip")

    def u8(ds, idx):
        return to_uint8(torch.cat([to_model_images(torch.from_numpy(np.ascontiguousarray(ds.imgs[idx[i:i + 500]])),
                                                   imsize, 2, False, ds.crop)[-1] for i in range(0, len(idx), 500)]))

    sel = np.sort(np.random.default_rng(0).choice(len(tr_ds), min(n_train, len(tr_ds)), replace=False))
    tr, te = u8(tr_ds, sel), u8(te_ds, np.arange(len(te_ds)))
    rnet = ResNetFeats(dev)
    from sklearn.linear_model import LogisticRegression
    Xtr = rnet(np.concatenate([np.rot90(tr, k, axes=(1, 2)) for k in range(4)]))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=0.1).fit((Xtr - mu) / sd, np.repeat(np.arange(4), len(tr)))
    P = np.stack([clf.predict_proba((rnet(np.rot90(te, k, axes=(1, 2))) - mu) / sd) for k in range(4)], 1)
    out = Path(cache) / "flowers" / f"rotpost_test_{imsize}.npz"
    np.savez_compressed(out, P=P, images=te)  # P[i, k, j] = p(j | T_k x_i)
    print("saved", out, P.shape)


if __name__ == "__main__":
    main()
