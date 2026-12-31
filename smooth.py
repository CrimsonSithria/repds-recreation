"""Randomized-smoothing certificate, as in Cohen et al. 2019 (the paper uses it unmodified)."""
import numpy as np
import torch
from scipy.stats import beta, norm

ABSTAIN = -1


def lower_bound(k, n, alpha):
    """One-sided Clopper-Pearson lower confidence bound on a probability."""
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


@torch.no_grad()
def counts(f, x, sigma, n, classes, bs, gen):
    c = np.zeros(classes, dtype=np.int64)
    while n > 0:
        b = min(bs, n)
        n -= b
        noise = torch.randn((b, *x.shape), device=x.device, generator=gen) * sigma
        c += np.bincount(f(x[None] + noise).argmax(-1).cpu().numpy(), minlength=classes)
    return c


def certify(f, x, sigma, classes, n0=100, n=10_000, alpha=0.001, bs=500, gen=None):
    """Returns (class, L2 radius). Selection and estimation use separate noise draws."""
    top = int(counts(f, x, sigma, n0, classes, bs, gen).argmax())
    p = lower_bound(int(counts(f, x, sigma, n, classes, bs, gen)[top]), n, alpha)
    return (ABSTAIN, 0.0) if p <= 0.5 else (top, float(sigma * norm.ppf(p)))


def summarise(rows, radii=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """rows: (label, prediction, radius). Certified accuracy (%) per radius, and ACR."""
    y, p, r = (np.array(v) for v in zip(*rows))
    ok = y == p
    out = {f"CA@{e:g}": 100 * float((ok & (r >= e)).mean()) for e in radii}
    out["ACR"] = float((ok * r).mean())
    return out
