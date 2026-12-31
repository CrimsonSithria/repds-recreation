"""RepDS on CIFAR-10. Stages: probe -> stage1 (recover) -> stage2 (recover + CE + sym-KL) -> head -> certify.

Step counts, learning rates and loss weights are ASSUMED placeholders until checked against the PDF.
Each stage saves a checkpoint, so a stopped run continues with the next unfinished stage.
"""
import argparse
import io
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

from repds import Head, Student, Teacher, preprocess, recovery_loss, sym_kl
from smooth import certify, summarise


def load(path, limit=None):
    t = pq.read_table(path).slice(0, limit)
    x = np.stack([np.asarray(Image.open(io.BytesIO(r["bytes"])).convert("RGB")) for r in t["img"].to_pylist()])
    return torch.from_numpy(x).permute(0, 3, 1, 2), torch.tensor(t["label"].to_pylist())


def main():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--data", default="data"); a("--out", default="runs/s025")
    a("--model", default="facebook/dinov2-small")
    a("--sigma", type=float, default=0.25)
    a("--size", type=int, default=224)
    a("--bs", type=int, default=64); a("--accum", type=int, default=1)
    a("--probe-steps", type=int, default=2000)
    a("--s1", type=int, default=100_000); a("--s2", type=int, default=50_000)
    a("--head-steps", type=int, default=5000)
    a("--lr", type=float, default=5e-5); a("--head-lr", type=float, default=1e-3)
    a("--w-ce", type=float, default=1.0); a("--w-kl", type=float, default=1.0)
    a("--head-hidden", type=int, default=1024)
    a("--n", type=int, default=10_000); a("--n0", type=int, default=100)
    a("--n-test", type=int, default=500); a("--cert-bs", type=int, default=500)
    a("--limit-train", type=int); a("--seed", type=int, default=0)
    a("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)
    torch.manual_seed(args.seed)
    dev = args.device
    amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda")
    X, Y = load(f"{args.data}/train.parquet", args.limit_train)
    X, Y = X.to(dev), Y.to(dev)
    teacher = Teacher(args.model).to(dev)
    student = Student(args.model).to(dev)
    d = teacher.enc.config.hidden_size
    probe = Head(d, 10).to(dev)
    head = Head(d, 10, args.head_hidden).to(dev)
    log = open(f"{args.out}/log.jsonl", "a")

    def batch(augment=True):
        i = torch.randint(len(X), (args.bs,), device=dev)
        x = X[i].float() / 255
        if augment:
            flip = torch.rand(len(x), device=dev) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x, Y[i]

    def noisy(x):
        s = torch.full((len(x),), args.sigma, device=dev)
        return student(preprocess(x + torch.randn_like(x) * args.sigma, args.size), s)

    def run(name, module, steps, lr, loss_fn):
        ck = f"{args.out}/{name}.pt"
        if os.path.exists(ck):
            module.load_state_dict(torch.load(ck, map_location=dev, weights_only=True))
            print(f"{name}: loaded", flush=True)
            return
        params = [q for q in module.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
        warm = max(1, min(1000, steps // 10))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t + 1) / warm, 0.5 * (1 + np.cos(np.pi * t / steps))))
        t0 = time.time()
        for t in range(steps):
            for _ in range(args.accum):
                with amp:
                    loss, parts = loss_fn()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{name}: loss is {loss.item()} at step {t}")
                (loss / args.accum).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); sched.step()
            if t % max(1, min(200, steps // 5)) == 0 or t == steps - 1:
                row = dict(stage=name, step=t, loss=loss.item(), sec=round(time.time() - t0, 1), **{k: float(v.detach()) for k, v in parts.items()})
                print(row, flush=True); log.write(json.dumps(row) + "\n"); log.flush()
        torch.save(module.state_dict(), ck + ".tmp"); os.replace(ck + ".tmp", ck)

    def probe_loss():
        x, y = batch()
        o = probe(teacher(preprocess(x, args.size)))
        return F.cross_entropy(o, y), dict(acc=(o.argmax(-1) == y).float().mean())

    def stage1_loss():
        x, _ = batch()
        rec = recovery_loss(noisy(x), teacher(preprocess(x, args.size)))
        return rec, dict(rec=rec)

    def stage2_loss():
        x, y = batch()
        target = teacher(preprocess(x, args.size))
        z = noisy(torch.cat([x, x]))
        rec = recovery_loss(z, torch.cat([target, target]))
        o = probe(z)
        ce, kl = F.cross_entropy(o, torch.cat([y, y])), sym_kl(*o.chunk(2))
        return rec + args.w_ce * ce + args.w_kl * kl, dict(rec=rec, ce=ce, kl=kl, acc=(o.argmax(-1) == torch.cat([y, y])).float().mean())

    def head_loss():
        x, y = batch()
        with torch.no_grad():
            z = noisy(x)
        o = head(z)
        return F.cross_entropy(o, y), dict(acc=(o.argmax(-1) == y).float().mean())

    run("probe", probe, args.probe_steps, args.head_lr, probe_loss)
    probe.requires_grad_(False)
    run("stage1", student, args.s1, args.lr, stage1_loss)
    run("stage2", student, args.s2, args.lr, stage2_loss)
    student.requires_grad_(False).eval()
    run("head", head, args.head_steps, args.head_lr, head_loss)
    head.eval()

    # Certify evenly spaced test images; finished images are kept if the run is interrupted.
    Xt, Yt = load(f"{args.data}/test.parquet")
    idx = list(range(0, len(Xt), len(Xt) // args.n_test))[: args.n_test]
    path = f"{args.out}/certify.jsonl"
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []

    def f(x):
        with amp:
            s = torch.full((len(x),), args.sigma, device=dev)
            return head(student(preprocess(x, args.size), s)).float()

    out = open(path, "a")
    for j in idx[len(rows):]:
        t0 = time.time()
        gen = torch.Generator(dev).manual_seed(args.seed * 100_000 + j)
        c, r = certify(f, Xt[j].float().to(dev) / 255, args.sigma, 10, args.n0, args.n, bs=args.cert_bs, gen=gen)
        rows.append([int(Yt[j]), c, r, time.time() - t0])
        out.write(json.dumps(rows[-1]) + "\n"); out.flush()
    res = summarise([q[:3] for q in rows])
    res.update(images=len(rows), sec_per_1000_draws=float(np.mean([q[3] for q in rows])) / (args.n + args.n0) * 1000)
    json.dump(res, open(f"{args.out}/result.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
