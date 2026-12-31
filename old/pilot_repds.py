"""RepDS model: a noise-conditioned DINOv2 student that recovers a frozen teacher's clean features.

Sources: "Fast Randomized Smoothing via Representation Space Denoising" (Shin & Jeong, ICLR 2027).
Anything marked ASSUMED is not stated in the public reviews and must be checked against the PDF.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_encoder(name):
    """`name` is a Hugging Face id; "random" builds an untrained ViT-S/14 for offline code tests only."""
    if name == "random":
        torch.manual_seed(0)
        return Dinov2Model(Dinov2Config(hidden_size=384, num_attention_heads=6, image_size=518, patch_size=14))
    return Dinov2Model.from_pretrained(name)


def preprocess(x, size):
    """x in [0,1] pixels, already noised if needed -> resized, ImageNet-normalised.

    Noise is always added BEFORE this step, at the dataset's native resolution, because that is
    the space in which the certified L2 radius is measured.
    """
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
    return (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)


class SigmaEmbed(nn.Module):
    """Sinusoidal embedding of the noise level (ASSUMED form), then a small MLP."""

    def __init__(self, dim, freq=256):
        super().__init__()
        self.freq = freq
        self.mlp = nn.Sequential(nn.Linear(freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, sigma):
        half = self.freq // 2
        w = torch.exp(-math.log(10000) * torch.arange(half, device=sigma.device) / half)
        a = 1000 * sigma[:, None].float() * w[None]
        return self.mlp(torch.cat([a.cos(), a.sin()], -1))


class AdaLN(nn.Module):
    """Wraps a pretrained LayerNorm with a sigma-dependent shift/scale; zero-init = unchanged model."""

    def __init__(self, norm, dim):
        super().__init__()
        self.norm = norm
        self.mod = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.cond = None  # set by the student before each forward

    def forward(self, x):
        shift, scale = self.mod(F.silu(self.cond)).chunk(2, -1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class RefineBlock(nn.Module):
    """Residual transformer block whose output starts at zero (ASSUMED internal layout)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.heads = heads
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        for m in (self.proj, self.mlp[2]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Teacher(nn.Module):
    """Frozen encoder on the clean image; returns all final tokens (CLS first, then patches)."""

    def __init__(self, name):
        super().__init__()
        self.enc = load_encoder(name).eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        return self.enc(pixel_values=x).last_hidden_state


class Student(nn.Module):
    """Same encoder, all blocks trainable, AdaLN(sigma) on every block norm, plus refinement blocks."""

    def __init__(self, name, n_refine=2):
        super().__init__()
        self.enc = load_encoder(name)
        d, h = self.enc.config.hidden_size, self.enc.config.num_attention_heads
        self.sigma = SigmaEmbed(d)
        self.ada = []
        for mod in list(self.enc.modules()):
            if hasattr(mod, "norm1") and hasattr(mod, "norm2"):
                mod.norm1, mod.norm2 = AdaLN(mod.norm1, d), AdaLN(mod.norm2, d)
                self.ada += [mod.norm1, mod.norm2]
        assert len(self.ada) == 2 * self.enc.config.num_hidden_layers
        self.refine = nn.ModuleList(RefineBlock(d, h) for _ in range(n_refine))

    def forward(self, x, sigma):
        c = self.sigma(sigma)
        for a in self.ada:
            a.cond = c
        z = self.enc(pixel_values=x).last_hidden_state
        for b in self.refine:
            z = b(z)
        return z


def pool(z):
    """CLS concatenated with mean patch token (ASSUMED classifier input)."""
    return torch.cat([z[:, 0], z[:, 1:].mean(1)], -1)


class Head(nn.Module):
    """hidden=0 gives the linear probe; hidden>0 the final MLP classifier."""

    def __init__(self, d, classes, hidden=0):
        super().__init__()
        self.net = nn.Linear(2 * d, classes) if not hidden else nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, classes))

    def forward(self, z):
        return self.net(pool(z))


def recovery_loss(z, target):
    """MSE to the teacher's clean features, CLS and patches weighted equally (ASSUMED weights)."""
    return F.mse_loss(z[:, 0], target[:, 0]) + F.mse_loss(z[:, 1:], target[:, 1:])


def sym_kl(a, b):
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    return 0.5 * ((la.exp() - lb.exp()) * (la - lb)).sum(-1).mean()
