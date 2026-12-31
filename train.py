"""RepDS-S on CIFAR-10 with the settings of App. E.2. One model covers every noise level.

    python train.py --phase train            probes -> stage 1 -> stage 2 -> deployed head
    python train.py --phase certify --sigma 0.5

Training resumes mid-stage from the last checkpoint. UNSTATED in the paper for this model, chosen here:
no image augmentation, BF16 autocast, gradient clipping at 1.0 (both are stated for SigLIP2 only).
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

from repds import Probes, Student, Teacher, make_head, pool, preprocess, recovery_loss, stage2_loss, sym_kl
from smooth import certify, summarise


def load(path, limit=None):
    t = pq.read_table(path).slice(0, limit)
    x = np.stack([np.asarray(Image.open(io.BytesIO(r["bytes"])).convert("RGB")) for r in t["img"].to_pylist()])
    return torch.from_numpy(x).permute(0, 3, 1, 2), torch.tensor(t["label"].to_pylist())


def save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def parse():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--phase", choices=["train", "certify"], default="train")
    a("--data", default="data")
    a("--out", default="runs/main")
    a("--model", default="facebook/dinov2-small")
    a("--size", type=int, default=224)
    a("--sigma-max", type=float, default=1.25)
    a("--s1", type=int, default=150_000)
    a("--s1-bs", type=int, default=256)
    a("--s2", type=int, default=50_000)
    a("--s2-bs", type=int, default=128)
    a("--head-steps", type=int, default=600)
    a("--head-bs", type=int, default=2048)
    a("--probe-n", type=int, default=10_000)
    a("--probe-epochs", type=int, default=10)
    a("--limit-train", type=int)
    a("--sigma", type=float, default=0.25)
    a("--n", type=int, default=10_000)
    a("--n0", type=int, default=100)
    a("--n-test", type=int, default=500)
    a("--cert-bs", type=int, default=1000)
    a("--seed", type=int, default=0)
    a("--save-min", type=float, default=15)
    a("--no-compile", action="store_true")
    a("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def train(args, student, amp):
    dev, log = args.device, open(f"{args.out}/log.jsonl", "a")
    X, Y = load(f"{args.data}/train.parquet", args.limit_train)
    X, Y = X.to(dev), Y.to(dev)
    teacher = Teacher(args.model).to(dev)
    d = teacher.enc.config.hidden_size

    # The teacher is frozen and sees un-augmented images, so its features are computed once.
    T = None
    for i in range(0, len(X), 500):
        with amp():
            t = teacher(preprocess(X[i:i + 500].float() / 255, args.size))
        if T is None:
            T = torch.empty((len(X), *t.shape[1:]), dtype=torch.float16, device=dev)
        T[i:i + 500] = t
    del teacher

    def report(row):
        print(row, flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    # Auxiliary probes on clean teacher features.
    probes, path = Probes(d).to(dev), f"{args.out}/probes.pt"
    if os.path.exists(path):
        probes.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    else:
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(args.seed)).to(dev)
        n_val = min(5000, len(X) - args.probe_n)
        fit, val = perm[:args.probe_n], perm[args.probe_n:args.probe_n + n_val]
        R = torch.cat([pool(T[i:i + 500].float()) for i in range(0, len(T), 500)])
        opt = torch.optim.AdamW(probes.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(args.probe_epochs):
            for i in fit[torch.randperm(len(fit), device=dev)].split(128):
                loss = sum(F.cross_entropy(o, Y[i]) for o in probes(R[i]))
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = [float((o.argmax(-1) == Y[val]).float().mean()) for o in probes(R[val])]
        report(dict(stage="probes", val_acc_patch=acc[0], val_acc_cls=acc[1]))
        save(probes.state_dict(), path)
        del R
    probes.requires_grad_(False)

    fwd = student if args.no_compile else torch.compile(student)

    def views(i, m):
        """m independent noise draws of images i at one shared sigma per image; order: view 1, view 2, ..."""
        s = (torch.rand(len(i), device=dev) * args.sigma_max).repeat(m)
        x = (X[i].float() / 255).repeat(m, 1, 1, 1)
        return fwd(preprocess(x + torch.randn_like(x) * s[:, None, None, None], args.size), s)

    def run(name, steps, bs, lrs, loss_fn):
        done, part = f"{args.out}/{name}.pt", f"{args.out}/{name}.part.pt"
        if os.path.exists(done):
            student.load_state_dict(torch.load(done, map_location=dev, weights_only=True))
            return
        opt = torch.optim.AdamW(student.groups(*lrs), weight_decay=1e-4, fused=dev == "cuda")
        params = [p for g in opt.param_groups for p in g["params"]]
        start = 0
        if os.path.exists(part):
            c = torch.load(part, map_location=dev, weights_only=True)
            student.load_state_dict(c["model"])
            opt.load_state_dict(c["opt"])
            start = c["step"]
            print(f"{name}: resuming at {start}", flush=True)
        torch.manual_seed(args.seed + 1_000_003 * (start + 1))
        t0 = last = time.time()
        for t in range(start, steps):
            i = torch.randint(len(X), (bs,), device=dev)
            with amp():
                loss, parts = loss_fn(i)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if (t + 1) % max(1, min(250, steps // 5)) == 0 or t + 1 == steps:
                row = dict(stage=name, step=t + 1, loss=loss.item(), sec=round(time.time() - t0, 1), **{k: v.item() for k, v in parts.items()})
                report(row)
                if not np.isfinite(row["loss"]):
                    raise RuntimeError(f"{name}: loss is not finite")
                if time.time() - last > 60 * args.save_min:
                    save(dict(model=student.state_dict(), opt=opt.state_dict(), step=t + 1), part)
                    last = time.time()
        save(student.state_dict(), done)
        if os.path.exists(part):
            os.remove(part)

    def stage1(i):
        rec = recovery_loss(views(i, 1).float(), T[i].float())
        return rec, dict(rec=rec)

    def stage2(i):
        z = views(i, 2)
        return stage2_loss(z.float(), T[i].float(), probes(pool(z)), Y[i])

    # Learning rates: refinement module, noise conditioning, backbone.
    run("stage1", args.s1, args.s1_bs, (1e-5, 1e-4, 1e-6), stage1)
    run("stage2", args.s2, args.s2_bs, (3e-6, 3e-5, 3e-7), stage2)

    head, path = make_head(d).to(dev), f"{args.out}/head.pt"
    if os.path.exists(path):
        return
    student.requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    for t in range(args.head_steps):
        i = torch.randint(len(X), (args.head_bs,), device=dev)
        with torch.no_grad(), amp():
            r = [pool(torch.cat([a, b])).chunk(2) for a, b in (views(j, 2).chunk(2) for j in i.split(256))]
        r = torch.cat([torch.cat([a for a, _ in r]), torch.cat([b for _, b in r])]).float()
        a, b = head(r).chunk(2)
        ce, kl = (F.cross_entropy(a, Y[i]) + F.cross_entropy(b, Y[i])) / 2, sym_kl(a, b)
        opt.zero_grad()
        (ce + 2 * kl).backward()
        opt.step()
        if (t + 1) % max(1, args.head_steps // 6) == 0:
            report(dict(stage="head", step=t + 1, ce=ce.item(), kl=kl.item(), acc=(a.argmax(-1) == Y[i]).float().mean().item()))
    save(head.state_dict(), path)


@torch.no_grad()
def evaluate(args, student, amp):
    dev = args.device
    student.load_state_dict(torch.load(f"{args.out}/stage2.pt", map_location=dev, weights_only=True))
    head = make_head(student.enc.config.hidden_size).to(dev)
    head.load_state_dict(torch.load(f"{args.out}/head.pt", map_location=dev, weights_only=True))
    student.eval()
    fwd = student if args.no_compile else torch.compile(student)

    def f(x):
        with amp():
            r = pool(fwd(preprocess(x, args.size), torch.full((len(x),), args.sigma, device=dev)))
        return head(r.float())

    X, Y = load(f"{args.data}/test.parquet")
    idx = list(range(0, len(X), len(X) // args.n_test))[:args.n_test]
    tag = f"s{args.sigma:g}_n{args.n}"
    path = f"{args.out}/certify_{tag}.jsonl"
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    with open(path, "a") as out:
        for j in idx[len(rows):]:
            t0 = time.time()
            gen = torch.Generator(dev).manual_seed(args.seed * 100_000 + j)
            c, r = certify(f, X[j].float().to(dev) / 255, args.sigma, 10, args.n0, args.n, bs=args.cert_bs, gen=gen)
            rows.append([int(Y[j]), c, r, time.time() - t0])
            out.write(json.dumps(rows[-1]) + "\n")
            out.flush()
    res = summarise([q[:3] for q in rows])
    res.update(sigma=args.sigma, n=args.n, images=len(rows), sec_per_1000_draws=float(np.median([q[3] for q in rows])) / (args.n + args.n0) * 1000)
    json.dump(res, open(f"{args.out}/result_{tag}.json", "w"), indent=1)
    print("RESULT", res, flush=True)


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    student = Student(args.model, args.size).to(args.device)
    amp = lambda: torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda")
    if args.phase == "train":
        json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)
        train(args, student, amp)
    else:
        evaluate(args, student, amp)


if __name__ == "__main__":
    main()
