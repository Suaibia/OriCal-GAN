# OriCal-GAN

Code for the paper **"OriCal-GAN: Orientation-calibrated label augmentation against rotation leakage in
text-to-image GANs"**.

OriCal-GAN builds on LAP-GAN (Tan et al., *Expert Systems with Applications* 296, 2026) and adds two components:

1. **Calibrated label augmentation (CLA).** LAP-GAN trains the generator towards the hard target
   "(real, rotation *k*)". For rotation-symmetric content (e.g. a flower seen from above), that target cannot be
   reached and the generator learns to leak orientation cues. CLA replaces it with a rotation-marginalised
   realism term plus a KL term towards the discriminator's detached real-image rotation posterior π̂.
   On clearly oriented images, the CLA target agrees with LAP-GAN's hard target. The loss used in the main
   experiments (`cla`) works on sigmoid outputs and only approximates the normalised loss analysed in the paper;
   it is not exactly unbiased and slightly favours rotation-ambiguous images. `clan` is the normalised loss.
2. **Contrastive semantic alignment (CSA).** A symmetric InfoNCE loss (τ = 0.1) between projected
   discriminator image features and caption embeddings, used by both players.

The repository re-implements the LAP-GAN architecture and losses as the baseline (`la`). It also includes data
preparation, the SymFlowers-T2I synthetic dataset generator, evaluation (including the orientation-leakage
metrics), and the scripts that produce the paper's tables and figures.

## Repository layout

```
clagan/
  prepare_data.py           builds cache/<dataset>/ for synth (SymFlowers-T2I), flowers (Oxford-102), birds (CUB-200), flickr8k
  synth_render.py           SymFlowers-T2I renderer (symmetric top views and oriented side views)
  encode_text.py            CLIP text embeddings, cached once per dataset
  models.py                 generator, label-augmented discriminators, VGG16 perceptual loss, LA / CLA / CSA losses
  train.py                  trains one variant and seed
  evaluate.py               FID, KID, CLIP score, R-precision, SSIM, diversity, RotLeak / RotLeak_sym (fixed seeds)
  reevaluate.py             evaluates every trained run with the paper's protocol into a separate folder (resumable)
  recompute_rprec.py        exact R-precision for runs evaluated before it was added
  recompute_attracc.py      SymFlowers-T2I: attribute accuracy on the attributes each caption mentions
  run_experiments.py        a grid of variants x seeds (resumable)
  aggregate.py              results_tables.md: mean +- sd and t-tests
  make_figures.py, make_paper_figures.py, make_latex_tables.py, qualitative_figure.py, rot_posterior_examples.py
  smoke_test.py             5-10 minute end-to-end check
run_publication.ps1         the experiment grid used in the paper (stages 0-5)
results/                    per-run metrics (results_long.csv) and aggregated tables (results_tables.md)
```

## Variants (`--variant`)

| name | description |
|---|---|
| `la` | LAP-GAN baseline: label-augmented discriminators with hard (real, *k*) generator targets |
| `cla` | + calibrated label augmentation |
| `clan` | CLA with the outputs normalised over all 2K classes, the exact loss of the analysis (ablation) |
| `cla_csa` | + contrastive semantic alignment = **OriCal-GAN** |
| `la_csa` | LAP-GAN + CSA (ablation) |
| `marg` | rotation-marginalised realism without the KL term (ablation) |
| `disc`, `disc_csa` | SSGAN-LA discrepancy generator loss (Hou et al., NeurIPS 2021), without / with CSA |
| `nossl` | no rotation self-supervision, K = 1 (ablation) |

Add `--rotation d4` to use the dihedral group (4 rotations x mirror, K = 8) instead of the 4 rotations.

## Installation

Python 3.10 or 3.11. Install PyTorch for your platform first (see https://pytorch.org/get-started/locally/), then:

```bash
pip install -r requirements.txt
python -m clagan.smoke_test      # must end with "SMOKE TEST PASSED"
```

The first run downloads pretrained VGG16, Inception and CLIP weights.

## Data

* **SymFlowers-T2I** (synthetic, no download): `python -m clagan.prepare_data --dataset synth`
* **Oxford-102 Flowers**: images from https://www.robots.ox.ac.uk/~vgg/data/flowers/102/ and the captions of
  Reed et al. (2016) (`text_c10/`), arranged as
  ```
  data/flowers/jpg/image_00001.jpg ...
  data/flowers/text_c10/class_00001/image_06734.txt ...
  data/flowers/testclasses.txt            (standard 82/20 class split)
  ```
* **CUB-200-2011**: `CUB_200_2011/` (https://data.caltech.edu/records/65de6-vzc31) and the birds `text_c10/`
  captions in `data/birds/`.

Then encode the captions once per dataset:

```bash
python -m clagan.prepare_data --dataset flowers
python -m clagan.encode_text  --dataset flowers --encoder clip
```

## Training and evaluation

One run:

```bash
python -m clagan.train --dataset flowers --variant cla_csa --seed 0 --imsize 64 --ngf 32 --ndf 32 --epochs 20
```

A grid (resumable: re-run the same command after an interruption):

```bash
python -m clagan.run_experiments --dataset flowers --variants la cla cla_csa disc --seeds 0 1 2 \
    --imsize 64 --ngf 32 --ndf 32 --epochs 20 --max-gen 2000
python -m clagan.aggregate runs           # writes runs/results_tables.md
```

The full grid from the paper is in `run_publication.ps1` (Windows PowerShell, `.\run_publication.ps1 -Stage N`).
Its comments give the settings for each stage: 64 px main tables, the D4 group, CUB-200, and 128 px.

### Useful options

| option | meaning |
|---|---|
| `--imsize 128 / 64` | final resolution (two stages: 64/128 or 32/64) |
| `--ngf / --ndf` | network width (64 as in LAP-GAN; 32 for the 64 px experiments) |
| `--batch-size` | default 16 |
| `--rotation d4` | dihedral group, K = 8 |
| `--rotation official` | reproduce the transforms of the public LAP-GAN code (transposes for 90/270 degrees) |
| `--sim-w` | weight of the CLIP text-image similarity loss (0 disables it) |
| `--max-gen N` | evaluate on a fixed subset of N test captions (0 = all) |

## Results

`results/results_long.csv` contains every metric of all 154 runs of the paper (dataset, variant, seed), and `results/eval/`
the full `eval.json` of each run, including the single noise draws.

Evaluation protocol: fixed seeds for the noise *z* and the conditioning augmentation, so a run always gets the same
scores. At 64 px, 2,000 fixed test captions and the mean over three noise draws; at 128 px, every test caption once.
R-precision is the exact probability, over all draws of 99 distractors from the test captions of other images with a
different text, that the true caption scores highest. To evaluate finished runs this way:

```
python -m clagan.reevaluate --runs runs --out runs_v2
python -m clagan.recompute_attracc --runs runs --out runs_v2   # SymFlowers-T2I only
python -m clagan.make_latex_tables --runs runs_v2 --out tables
```

The paper reports `AttrAcc_mentioned`; `AttrAcc` also scores attributes that the caption leaves out. The normalised-loss
runs of the ablation (`clan`, seeds 0-4) were added after the main experiments:

```
python -m clagan.train --dataset flowers --variant clan --seed 0 --imsize 64 --ngf 32 --ndf 32 --batch-size 16 --epochs 20
```

`results/results_tables.md`
contains the aggregated tables (mean +- sd over seeds, * = significant difference from LAP-GAN). The paper's tables
are produced from these with `python -m clagan.make_latex_tables`.

## Citation

If you use this code, please cite the paper (citation details will be added after publication).

## License

MIT, see [LICENSE](LICENSE).
