"""Independent re-check of the published RepDS-S CIFAR-10 model.

Uses nothing from the training run: the public Hugging Face files, a fresh copy of the CIFAR-10 test set,
and the reference certification code of Cohen et al. 2019 (locuslab/smoothing, code/core.py, unmodified).

    modal run --detach check_app.py
"""
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch", "transformers", "scipy", "statsmodels", "pyarrow", "pillow", "numpy", "safetensors", "huggingface_hub")
app = modal.App("repds-check", image=image)
REPO = "saaaxxx/repds-s-cifar10"
CORE = "https://raw.githubusercontent.com/locuslab/smoothing/master/code/core.py"
CORE_SHA = "194857134fbcf4770a3d1823b5902123b391a1cc828298d6e3b8a0a7f67fb4d6"
TEST = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet"


@app.function(gpu="h100", cpu=4, memory=16384, timeout=20 * 60)
def run(job):
    import hashlib, io, json, os, sys, time, urllib.request
    import numpy as np, pyarrow.parquet as pq, torch, scipy.stats
    from PIL import Image
    from huggingface_hub import hf_hub_download

    name, sigma, idx = job
    os.makedirs("/w", exist_ok=True)
    src = urllib.request.urlopen(CORE).read()
    assert hashlib.sha256(src).hexdigest() == CORE_SHA, "reference code changed"
    open("/w/core.py", "wb").write(src)
    if not hasattr(scipy.stats, "binom_test"):      # removed from new SciPy; only the unused predict() needs it
        scipy.stats.binom_test = None
    for f in ("repds.py", "load.py", "smooth.py"):  # anonymous download, as a stranger would
        os.replace(hf_hub_download(REPO, f, local_dir="/w/dl", token=False), f"/w/{f}")
    sys.path.insert(0, "/w")
    from core import Smooth
    from load import load_repds

    model = load_repds(REPO, "cuda")

    class Base(torch.nn.Module):
        def forward(self, batch):
            return model(batch, sigma)

    urllib.request.urlretrieve(TEST, "/w/test.parquet")
    t = pq.read_table("/w/test.parquet").to_pydict()
    imgs, labels = t["img"], t["label"]
    assert len(labels) == 10_000
    smooth = Smooth(Base(), 10, sigma)
    torch.manual_seed(12345)
    rows, t0 = [], time.time()
    for j in idx:
        x = torch.from_numpy(np.array(Image.open(io.BytesIO(imgs[j]["bytes"])).convert("RGB"))).permute(2, 0, 1).float().cuda() / 255
        c, r = smooth.certify(x, 100, 10_000, 0.001, 1000)
        rows.append((int(labels[j]), int(c), float(r)))
    y, p, r = (np.array(v) for v in zip(*rows))
    ok = y == p
    out = {"job": name, "sigma": sigma, "images": len(rows), "minutes": round((time.time() - t0) / 60, 1),
           "ACR": round(float((ok * r).mean()), 4),
           **{f"CA@{e:g}": round(100 * float((ok & (r >= e)).mean()), 1) for e in (0, 0.25, 0.5, 0.75, 1.0)}}
    if name == "paired":  # same photos as the published run: compare photo by photo
        tag = f"s{sigma:g}_n10000"
        pub = [json.loads(l) for l in open(hf_hub_download(REPO, f"results/certify_{tag}.jsonl", token=False))][:len(rows)]
        assert [q[0] for q in pub] == list(y), "labels differ"
        out["same_answer"] = int(sum(q[1] == c for q, c in zip(pub, p)))
        out["max_radius_diff"] = round(float(max(abs(q[2] - rr) for q, rr in zip(pub, r))), 4)
        out["published_ACR_same_photos"] = round(float(np.mean([q[2] * (q[0] == q[1]) for q in pub])), 4)
    print("CHECK", json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main():
    fresh = list(range(10, 10_000, 20))            # 500 photos never used in the published run (that used 0, 20, 40, ...)
    jobs = [("fresh", 0.25, fresh), ("fresh", 0.5, fresh), ("paired", 0.5, list(range(0, 1200, 20)))]
    for j in jobs:
        print("call", j[0], j[1], run.spawn(j).object_id)
