"""Checks that do not depend on training: python test_repds.py"""
import sys

import torch

from repds import Student, Teacher, preprocess, recovery_loss, stage2_loss, sym_kl
from smooth import ABSTAIN, certify, lower_bound, summarise

NAME = sys.argv[1] if len(sys.argv) > 1 else "facebook/dinov2-small"

# Certificate: known values. All n draws agree -> bound is alpha^(1/n).
assert abs(lower_bound(10_000, 10_000, 0.001) - 0.001 ** (1 / 10_000)) < 1e-12
assert lower_bound(0, 100, 0.001) == 0

# Certificate against an exact answer: for a linear 2-class rule the true radius is the
# distance to the boundary, so the certified radius must be close to it and not above it.
x = torch.zeros(3, 8, 8)
w = torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(0)); w /= w.norm()
f = lambda b: torch.stack([(b * w).sum((1, 2, 3)) + 0.3, torch.zeros(len(b))], -1)
c, r = certify(f, x, 0.25, 2, n=100_000, bs=10_000, gen=torch.Generator().manual_seed(1))
assert c == 0 and 0.28 < r <= 0.3, r
f0 = lambda b: torch.stack([(b * w).sum((1, 2, 3)), torch.zeros(len(b))], -1)
assert certify(f0, x, 0.25, 2, n=1000, gen=torch.Generator().manual_seed(1))[0] == ABSTAIN

s = summarise([(1, 1, 0.6), (1, 0, 0.9), (2, ABSTAIN, 0.0), (3, 3, 0.2)])
assert s["CA@0"] == 50 and s["CA@0.5"] == 25 and abs(s["ACR"] - 0.2) < 1e-9

t, st = Teacher(NAME), Student(NAME).eval()
img, sig = preprocess(torch.rand(2, 3, 32, 32)), torch.full((2,), 0.25)
target = t(img)

# Zero-initialised AdaLN: the student encoder starts out identical to the teacher (Sec. 3.2).
assert torch.allclose(target, st.encode(img, sig), atol=1e-4)
assert target.shape[1] == 257  # P = 256 patches + class token

# Every trainable parameter is in exactly one learning-rate group; embeddings are frozen.
groups = [p for g in st.groups(1, 1, 1) for p in g["params"]]
assert {id(p) for p in groups} == {id(p) for p in st.parameters() if p.requires_grad} and len(groups) == len(set(map(id, groups)))
assert not any(p.requires_grad for p in st.enc.embeddings.parameters())

# After a few updates every trainable parameter gets a gradient, and sigma changes the output.
opt = torch.optim.SGD(groups, 1e-2)
for _ in range(3):
    opt.zero_grad(); recovery_loss(st(img, sig), target * 0).backward(); opt.step()
assert not [n for n, p in st.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
assert not torch.allclose(st.encode(img, sig), st.encode(img, sig * 4)), "encoder ignores sigma"

# Losses against direct evaluation of Eqs. 4, 6, 7, written out term by term.
g = torch.Generator().manual_seed(0)
z, tt = torch.randn(4, 5, 3, generator=g), torch.randn(2, 5, 3, generator=g)
lp, lc, y = torch.randn(4, 10, generator=g), torch.randn(4, 10, generator=g), torch.tensor([3, 7])
rec = lambda a, b: ((a[1:] - b[1:]) ** 2).sum() / 12 + 0.03 * ((a[0] - b[0]) ** 2).sum() / 3
want = 0
for i in range(2):
    e = rec(z[i], tt[i]) + rec(z[i + 2], tt[i])
    for l in (lp, lc):
        p, q = l[i].softmax(-1), l[i + 2].softmax(-1)
        e = e - ((l[i] + l[i + 2]) / 2).log_softmax(-1)[y[i]] + 5 * 0.5 * ((p * (p / q).log()).sum() + (q * (q / p).log()).sum())
    want = want + e / 2
assert torch.allclose(stage2_loss(z, tt, (lp, lc), y)[0], want, atol=1e-4)
assert sym_kl(lp, lp) == 0
print("all checks passed")
