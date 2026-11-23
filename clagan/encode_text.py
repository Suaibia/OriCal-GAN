"""Encode all captions once and cache the sentence embeddings.

  --encoder clip   : CLIP ViT-B/32 text encoder (the paper's choice; ~600 MB download on first use)
  --encoder tfidf  : offline fallback (TF-IDF + SVD to 512-d), no download; used by the smoke test
The evaluation CLIP (ViT-B/16, a *different* model than the one used for training, as in LAP-GAN's
clip4evl) is loaded by evaluate.py, not here.

Usage:  python -m clagan.encode_text --dataset synth --encoder clip
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from .common import get_device

CLIP_TRAIN = "openai/clip-vit-base-patch32"
CLIP_EVAL = "openai/clip-vit-base-patch16"


class CLIPWrap(torch.nn.Module):
    """Thin wrapper around HuggingFace CLIP that works across transformers versions:
    text  -> text_model pooled output -> text_projection (512-d, un-normalised, as in LAP-GAN)
    image -> differentiable resize/normalise -> vision_model -> visual_projection."""
    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, name, device):
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.tok = CLIPTokenizer.from_pretrained(name)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.register_buffer("mean", torch.tensor(self.MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self.STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def text(self, captions, bs=256):
        out = []
        for i in range(0, len(captions), bs):
            t = self.tok(captions[i:i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt")
            t = {k: v.to(self.device) for k, v in t.items()}
            h = self.model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
            out.append(self.model.text_projection(h).float().cpu())
        return torch.cat(out)

    def image(self, x):
        """x in [-1,1], NCHW, any size; differentiable (used for the CLIP similarity loss)."""
        x = torch.nn.functional.interpolate((x + 1) / 2, size=(224, 224), mode="bicubic", align_corners=False)
        x = (x - self.mean) / self.std
        h = self.model.vision_model(pixel_values=x).pooler_output
        return self.model.visual_projection(h)


def tfidf_encoder(train_caps):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(train_caps)
    X = vec.transform(train_caps)
    k = min(512, X.shape[1] - 1, X.shape[0] - 1)
    svd = TruncatedSVD(k, random_state=0).fit(X)

    def enc(caps):
        e = svd.transform(vec.transform(caps))
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8) * np.sqrt(e.shape[1])
        if e.shape[1] < 512:
            e = np.pad(e, ((0, 0), (0, 512 - e.shape[1])))
        return torch.from_numpy(e.astype(np.float32))
    return enc, (vec, svd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--encoder", default="clip", choices=["clip", "tfidf"])
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    root = Path(a.cache_dir) / a.dataset
    meta = json.load(open(root / "meta.json", encoding="utf-8"))
    dev = get_device(a.device)
    caps = {s: meta["splits"][s]["captions"] for s in meta["splits"]}
    if a.encoder == "clip":
        print(f"Loading {CLIP_TRAIN} on {dev} (downloads once) ...")
        clip = CLIPWrap(CLIP_TRAIN, dev)
        enc = clip.text
    else:
        enc, state = tfidf_encoder([c for cs in caps["train"] for c in cs])
        pickle.dump(state, open(root / "tfidf_state.pkl", "wb"))
    for s, cs in caps.items():
        flat = [c for x in cs for c in x]
        ptr = np.concatenate([[0], np.cumsum([len(x) for x in cs])]).astype(np.int64)
        cap_img = np.repeat(np.arange(len(cs)), [len(x) for x in cs]).astype(np.int64)
        print(f"Encoding {len(flat)} {s} captions ...")
        e = enc(flat).numpy().astype(np.float32)
        np.savez(root / f"text_{a.encoder}_{s}.npz", emb=e, cap_img=cap_img, cap_ptr=ptr)
        print(f"  saved text_{a.encoder}_{s}.npz  {e.shape}")


if __name__ == "__main__":
    main()
