"""RepDS-S model: "Fast Randomized Smoothing via Representation Space Denoising" (Shin & Jeong, ICLR 2027).

Section and equation numbers refer to the paper. UNSTATED marks a detail the paper does not give.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZE = 224  # Sec. 4: 32x32 -> bicubic 224x224 -> P = 256 patch tokens


def load_encoder(name):
    """`name` is a Hugging Face id; "random" builds an untrained ViT-S/14 for offline code tests only."""
    if name == "random":
        torch.manual_seed(0)
        return Dinov2Model(Dinov2Config(hidden_size=384, num_attention_heads=6, image_size=518, patch_size=14))
    return Dinov2Model.from_pretrained(name)


def preprocess(x, size=SIZE):
    """Pixels in [0,1], noised at 32x32 and NOT clipped -> resized and ImageNet-normalised (Sec. 4)."""
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
    return (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)


class SigmaEmbed(nn.Module):
    """c(sigma) = MLP(PE(log(1 + sigma))), PE a fixed 256-dim sinusoidal encoding (Eq. 12).

    UNSTATED: PE frequencies (standard 1..1e-4 used) and MLP shape (two layers, SiLU, width D).
    """

    def __init__(self, dim, freq=256):
        super().__init__()
        self.register_buffer("w", torch.exp(-math.log(10000) * torch.arange(freq // 2) / (freq // 2)), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, sigma):
        a = torch.log1p(sigma.float())[:, None] * self.w
        return self.mlp(torch.cat([a.cos(), a.sin()], -1))


class Block(nn.Module):
    """Pre-norm transformer block of the refinement module, MLP ratio 2, no dropout (App. E.1)."""

    def __init__(self, dim, heads, ratio=2):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.heads = heads
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, ratio * dim), nn.GELU(), nn.Linear(ratio * dim, dim))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Refine(nn.Module):
    """Residual correction Delta_phi (Sec. 3.2): project, + position + sigma embedding, L blocks, norm, project.

    The paper zero-initialises the output projection only for SigLIP2, so it is left at its default here.
    """

    def __init__(self, dim, heads, tokens, depth=2):
        super().__init__()
        self.inp, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.sigma = SigmaEmbed(dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, u, sigma):
        h = self.inp(u) + self.pos + self.sigma(sigma)[:, None]
        for b in self.blocks:
            h = b(h)
        return u + self.out(self.norm(h))


class Teacher(nn.Module):
    """Frozen encoder on the clean image: final normalised tokens, class token first."""

    def __init__(self, name):
        super().__init__()
        self.enc = load_encoder(name).eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        return self.enc(pixel_values=x).last_hidden_state


class Student(nn.Module):
    """Teacher copy + AdaLN(sigma) on attention and MLP inputs (Eq. 13) + refinement module (Eq. 3)."""

    def __init__(self, name, size=SIZE, depth=2):
        super().__init__()
        self.enc = load_encoder(name)
        c = self.enc.config
        d = c.hidden_size
        # Sec. 4: patch embedding frozen. UNSTATED: class/position embeddings; frozen with it here.
        self.enc.embeddings.requires_grad_(False)
        self.sigma = SigmaEmbed(d)
        self.mod = nn.ModuleList(nn.Linear(d, 4 * d) for _ in range(c.num_hidden_layers))
        for m in self.mod:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.refine = Refine(d, c.num_attention_heads, (size // c.patch_size) ** 2 + 1, depth)

    def encode(self, x, sigma):
        c = self.sigma(sigma)
        h = self.enc.embeddings(x)
        for blk, mod in zip(self.layers(), self.mod):
            ga, ba, gm, bm = mod(c)[:, None].chunk(4, -1)
            a = blk.attention(blk.norm1(h) * (1 + ga) + ba)
            h = h + blk.layer_scale1(a[0] if isinstance(a, tuple) else a)
            h = h + blk.layer_scale2(blk.mlp(blk.norm2(h) * (1 + gm) + bm))
        return self.enc.layernorm(h)

    def layers(self):
        return self.enc.encoder.layer if hasattr(self.enc, "encoder") else self.enc.layers

    def forward(self, x, sigma):
        return self.refine(self.encode(x, sigma), sigma)

    def groups(self, refine, noise, backbone):
        """The three learning-rate groups of App. E.2; the shared noise embedder goes with the AdaLN heads."""
        return [
            dict(params=list(self.refine.parameters()), lr=refine),
            dict(params=[*self.sigma.parameters(), *self.mod.parameters()], lr=noise),
            dict(params=[p for p in self.enc.parameters() if p.requires_grad], lr=backbone),
        ]


class Probes(nn.Module):
    """Two separate one-hidden-layer (512, GELU) MLPs: mean patch token and class token (Eq. 5)."""

    def __init__(self, d, classes=10, hidden=512):
        super().__init__()
        self.patch, self.cls = (nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, classes)) for _ in range(2))

    def forward(self, pooled):
        patch, cls = pooled.chunk(2, -1)
        return self.patch(patch), self.cls(cls)


def make_head(d, classes=10, hidden=512):
    """Deployed head: MLP with two hidden layers (Sec. 4). UNSTATED: widths and activation (512, GELU)."""
    return nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, classes))


def pool(z):
    """[mean patch token ; class token]"""
    return torch.cat([z[:, 1:].mean(1), z[:, 0]], -1)


def recovery_loss(z, target, lam_cls=0.03):
    """Eq. 4."""
    return F.mse_loss(z[:, 1:], target[:, 1:]) + lam_cls * F.mse_loss(z[:, 0], target[:, 0])


def sym_kl(a, b):
    la, lb = a.float().log_softmax(-1), b.float().log_softmax(-1)
    return 0.5 * ((la.exp() - lb.exp()) * (la - lb)).sum(-1).mean()


def stage2_loss(z, target, logits, y, lam_ce=1.0, lam_cons=5.0):
    """Eqs. 6-7 for m = 2; z and logits hold view 1 then view 2. 2/m = 1, so each view's recovery has weight 1."""
    z1, z2 = z.chunk(2)
    rec = recovery_loss(z1, target) + recovery_loss(z2, target)
    ce = kl = 0
    for l in logits:
        l1, l2 = l.float().chunk(2)
        ce = ce + F.cross_entropy((l1 + l2) / 2, y)
        kl = kl + sym_kl(l1, l2)
    return rec + lam_ce * ce + lam_cons * kl, dict(rec=rec / 2, ce=ce / 2, kl=kl / 2)
