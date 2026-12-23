"""LAP-GAN architecture (re-implemented from the public code, github.com/Jityan/lapgan) generalised to
2-stage 32/64 or 64/128 px, plus the proposed CLA-GAN losses.

Generator : CA_NET -> INIT_STAGE_G -> img1 ; NEXT_STAGE_G -> img2         (StackGAN++ / LAP-GAN)
Discrim.  : encoder to 4x4 -> uncond head (2K logits) + joint text head (2K logits)
            column 2k = (real, rotation k), column 2k+1 = (fake, rotation k)   (as in the official code)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- blocks
class GLU(nn.Module):
    def forward(self, x):
        nc = x.size(1) // 2
        return x[:, :nc] * torch.sigmoid(x[:, nc:])


def conv3x3(i, o):
    return nn.Conv2d(i, o, 3, 1, 1, bias=False)


def up_block(i, o):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), conv3x3(i, o * 2), nn.BatchNorm2d(o * 2), GLU())


def block3x3_relu(i, o):
    return nn.Sequential(conv3x3(i, o * 2), nn.BatchNorm2d(o * 2), GLU())


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(conv3x3(c, c * 2), nn.BatchNorm2d(c * 2), GLU(), conv3x3(c, c), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.block(x)


def block3x3_lrelu(i, o):
    return nn.Sequential(conv3x3(i, o), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, inplace=True))


def down_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, inplace=True))


def weights_init(m):  # as in the official code
    name = m.__class__.__name__
    if name.find("Conv") != -1:
        nn.init.orthogonal_(m.weight.data, 1.0)
    elif name.find("BatchNorm") != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)
    elif name.find("Linear") != -1:
        nn.init.orthogonal_(m.weight.data, 1.0)
        if m.bias is not None:
            m.bias.data.fill_(0.0)


# ----------------------------------------------------------------------------- generator
class CA_NET(nn.Module):
    def __init__(self, t_dim=512, c_dim=256):
        super().__init__()
        self.c_dim = c_dim
        self.fc = nn.Linear(t_dim, c_dim * 4, bias=True)
        self.glu = GLU()

    def forward(self, t, eps=None):
        """eps: conditioning noise (B, c_dim); drawn from the global generator when not given (training)."""
        x = self.glu(self.fc(t))
        mu, logvar = x[:, :self.c_dim], x[:, self.c_dim:]
        eps = torch.randn_like(mu) if eps is None else eps
        c = mu + eps * torch.exp(0.5 * logvar)
        return c, mu, logvar


def kl_loss(mu, logvar):
    return torch.mean(-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()))


class Generator(nn.Module):
    def __init__(self, imsize=128, ngf=64, z_dim=100, t_dim=512, c_dim=256, n_res=2):
        super().__init__()
        r1 = imsize // 2
        n_up = int(math.log2(r1 // 4))
        c0 = ngf * (2 ** n_up)  # ngf*16 for 64 px first stage (official)
        self.ca = CA_NET(t_dim, c_dim)
        self.c_dim = c_dim
        self.fc = nn.Sequential(nn.Linear(z_dim + c_dim, c0 * 16 * 2, bias=False), nn.BatchNorm1d(c0 * 16 * 2), GLU())
        self.c0 = c0
        ups, c = [], c0
        for _ in range(n_up):
            ups.append(up_block(c, c // 2))
            c //= 2
        self.up1 = nn.Sequential(*ups)  # -> ngf channels at r1
        self.img1 = nn.Sequential(conv3x3(ngf, 3), nn.Tanh())
        self.joint = block3x3_relu(ngf + c_dim, ngf)
        self.res = nn.Sequential(*[ResBlock(ngf) for _ in range(n_res)])
        self.up2 = up_block(ngf, ngf // 2)
        self.img2 = nn.Sequential(conv3x3(ngf // 2, 3), nn.Tanh())

    def forward(self, z, t, eps=None):
        c, mu, logvar = self.ca(t, eps)
        h = self.fc(torch.cat((c, z), 1)).view(-1, self.c0, 4, 4)
        h1 = self.up1(h)
        x1 = self.img1(h1)
        s = h1.size(2)
        hc = torch.cat((c.view(-1, self.c_dim, 1, 1).expand(-1, -1, s, s), h1), 1)
        h2 = self.up2(self.res(self.joint(hc)))
        x2 = self.img2(h2)
        return [x1, x2], mu, logvar


# ----------------------------------------------------------------------------- discriminator
class Discriminator(nn.Module):
    def __init__(self, res, ndf=64, t_dim=512, K=4, csa_dim=256):
        super().__init__()
        L = [nn.Conv2d(3, ndf, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, inplace=True),
             down_block(ndf, ndf * 2), down_block(ndf * 2, ndf * 4)]           # res/8
        if res == 32:
            L += [block3x3_lrelu(ndf * 4, ndf * 8)]                              # 4x4
        elif res == 64:
            L += [down_block(ndf * 4, ndf * 8)]                                  # 4x4 (encode_image_by_16times)
        elif res == 128:
            L += [down_block(ndf * 4, ndf * 8), down_block(ndf * 8, ndf * 16),
                  block3x3_lrelu(ndf * 16, ndf * 8)]                             # 4x4 (D_NET128)
        else:
            raise ValueError("stage resolution must be 32, 64 or 128")
        self.encode = nn.Sequential(*L)
        self.t_dim, self.K = t_dim, K
        C = ndf * 8
        self.joint = block3x3_lrelu(C + t_dim, C)
        self.cond_logits = nn.Conv2d(C, 2 * K, 4, 4)
        self.uncond_logits = nn.Conv2d(C, 2 * K, 4, 4)
        # contrastive semantic alignment heads (used only by the *_csa variants)
        self.csa_img = nn.Linear(C * 16, csa_dim)
        self.csa_txt = nn.Linear(t_dim, csa_dim)

    def forward(self, x, t):
        h = self.encode(x)
        tc = t.view(-1, self.t_dim, 1, 1).expand(-1, -1, 4, 4)
        cond = self.cond_logits(self.joint(torch.cat((tc, h), 1))).view(-1, 2 * self.K)
        unc = self.uncond_logits(h).view(-1, 2 * self.K)
        return h, cond, unc


# ----------------------------------------------------------------------------- VGG perceptual (frozen)
class VGGRelu22(nn.Module):
    """VGG16 features up to relu2_2 (layer index 8), ImageNet weights - as in the official vgg_model.py
    (which feeds images in [-1,1] without ImageNet normalisation; we keep that for fidelity)."""

    def __init__(self):
        super().__init__()
        import torchvision
        try:
            vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1)
        except AttributeError:  # torchvision < 0.13
            vgg = torchvision.models.vgg16(pretrained=True)
        self.f = vgg.features[:9].eval()
        for p in self.f.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.f(x)


# ----------------------------------------------------------------------------- losses
def la_targets(n, B, K, real, device):
    """One-hot targets over 2K columns: row r has rotation k = r // B; column 2k (real) or 2k+1 (fake)."""
    k = torch.arange(n, device=device) // B
    return F.one_hot(2 * k + (0 if real else 1), 2 * K).float()


def bce_sum(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target, reduction="sum")


def real_posterior(logits, K):
    """Normalised real-rotation posterior from the 2K sigmoid outputs: q_j ~ sigma(z_(real,j))."""
    p = torch.sigmoid(logits[:, 0::2][:, :K])
    return p / p.sum(1, keepdim=True).clamp_min(1e-8)


def gen_realism(logits, B, K, mode, q=None):
    """Generator realism loss for one head on rotated fakes (rows ordered by rotation).
    hard : LAP-GAN  -> BCE to one-hot (real, k)                                     [official]
    disc : Hou et al. SSGAN-LA discrepancy  log s(z_fake,k) - log s(z_real,k)         [baseline]
    marg : -log sum_j sigma(z_(real,j))  + BCE(fake columns -> 0)                    [ablation]
    cla  : marg + KL( q || normalised real posterior of the fake )                   [proposed]
    clan : -log of the real mass of the outputs normalised over all 2K classes + the same KL  [exact normalised CLA]
           With one-hot q the first two terms reduce to -log sigma(z_(real,k)), i.e. LAP-GAN's
           target term; CLA only drops LAP-GAN's push of the *other* real-rotation columns to zero,
           which is exactly the push that is wrong for rotation-symmetric images."""
    n = logits.size(0)
    if mode == "hard" or K == 1:
        return bce_sum(logits, la_targets(n, B, K, True, logits.device))
    if mode == "disc":
        # Hou et al. (NeurIPS 2021, SSGAN-LA) generator: minimise the log-ratio between the (fake,k) and
        # (real,k) outputs of the label-augmented discriminator (sigmoid-head analogue of their softmax form).
        k = torch.arange(n, device=logits.device) // B
        r = torch.arange(n, device=logits.device)
        zr, zf = logits[r, 2 * k], logits[r, 2 * k + 1]
        return (-F.logsigmoid(zr) + F.logsigmoid(zf)).sum()
    pr = torch.sigmoid(logits[:, 0::2][:, :K])
    if mode == "clan":
        pf = torch.sigmoid(logits[:, 1::2][:, :K])
        s = pr.sum(1).clamp_min(1e-8)
        pn = (pr / s[:, None]).clamp_min(1e-8)
        qc = q.clamp_min(1e-8)
        return (-torch.log(s / (s + pf.sum(1))) + (q * (torch.log(qc) - torch.log(pn))).sum(1)).sum()
    p_real = pr.sum(1).clamp(1e-6, 1.0)
    loss = -torch.log(p_real)
    loss = loss + F.binary_cross_entropy_with_logits(logits[:, 1::2][:, :K], torch.zeros_like(pr),
                                                     reduction="none").sum(1)
    if mode == "cla":
        pn = (pr / pr.sum(1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
        qc = q.clamp_min(1e-8)
        loss = loss + (q * (torch.log(qc) - torch.log(pn))).sum(1)
    return loss.sum()


def info_nce(a, b, tau=0.1):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    s = a @ b.t() / tau
    lab = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(s, lab) + F.cross_entropy(s.t(), lab)), (s.argmax(1) == lab).float().mean()
