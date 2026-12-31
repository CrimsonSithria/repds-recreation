"""Run RepDS stages on Modal. Every function has a hard timeout so a stuck job cannot eat the credits.

    modal run modal_app.py::prepare
    modal run --detach modal_app.py::go --gpu l40s --hours 2 --args "--out /vol/runs/main"
"""
import subprocess
import modal

vol = modal.Volume.from_name("repds", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "scipy", "pyarrow", "pillow", "numpy")
    .env({"HF_HOME": "/vol/hf"})
)
for f in ("repds.py", "smooth.py", "train.py", "test_repds.py"):
    image = image.add_local_file(f, f"/code/{f}")
app = modal.App("repds", image=image)
CIFAR = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{}-00000-of-00001.parquet"


@app.function(volumes={"/vol": vol}, cpu=2, memory=6144, timeout=600)
def prepare_remote():
    import os, urllib.request
    os.makedirs("/vol/data", exist_ok=True)
    for s in ("train", "test"):
        if not os.path.exists(f"/vol/data/{s}.parquet"):
            urllib.request.urlretrieve(CIFAR.format(s), f"/vol/data/{s}.parquet")
    # real pretrained weights: the student must start out identical to the teacher
    subprocess.run(["python", "/code/test_repds.py"], check=True)
    vol.commit()


@app.function(volumes={"/vol": vol}, cpu=4, memory=16384, timeout=3600)
def train_remote(args):
    import threading, time
    p = subprocess.Popen(["python", "-u", "/code/train.py", "--data", "/vol/data", *args])
    while p.poll() is None:  # save finished stages and certified images as we go
        time.sleep(60)
        vol.commit()
    vol.commit()
    assert p.returncode == 0, p.returncode


@app.local_entrypoint()
def prepare():
    prepare_remote.remote()


@app.local_entrypoint()
def go(args: str, gpu: str = "a10g", hours: float = 1.0):
    train_remote.with_options(gpu=gpu, timeout=int(hours * 3600)).remote(args.split())


@app.function(volumes={"/vol": vol}, gpu="h100", cpu=4, memory=16384, timeout=int(4.25 * 3600))
def full_remote(out):
    """Whole recipe, then certification at the paper's three noise levels. Resumes if restarted."""
    import time
    for extra in (["--phase", "train"], *(["--phase", "certify", "--sigma", s] for s in ("0.25", "0.5", "1.0"))):
        p = subprocess.Popen(["python", "-u", "/code/train.py", "--data", "/vol/data", "--out", out, *extra])
        while p.poll() is None:
            time.sleep(30)
            vol.commit()
        vol.commit()
        assert p.returncode == 0, extra


@app.local_entrypoint()
def full(out: str = "/vol/runs/main"):
    print("call", full_remote.spawn(out).object_id)
