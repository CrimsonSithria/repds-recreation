"""Package the trained model on Modal, upload it to a PRIVATE repo, then test a fresh download."""
import os, sys
import modal
REPO = "saaaxxx/repds-s-cifar10"
vol = modal.Volume.from_name("repds")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers", "scipy", "pyarrow", "pillow", "numpy", "safetensors", "huggingface_hub")
         .env({"HF_HOME": "/tmp/hf"}).add_local_dir("hf", "/code"))
app = modal.App("repds-publish", image=image)
sec = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("hf", "")})


@app.function(volumes={"/vol": vol.read_only()}, secrets=[sec], cpu=2, memory=8192, timeout=600)
def push():
    import shutil, torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file
    sys.path.insert(0, "/code")
    from load import RepDS
    shutil.copytree("/code", "/tmp/repo", ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs("/tmp/repo/results")
    run = "/vol/runs/main"
    for f in os.listdir(run):
        if f.endswith((".json", ".jsonl")):
            shutil.copy(f"{run}/{f}", "/tmp/repo/results/")
    m = RepDS()
    m.student.load_state_dict(torch.load(f"{run}/stage2.pt", map_location="cpu", weights_only=True))
    m.head.load_state_dict(torch.load(f"{run}/head.pt", map_location="cpu", weights_only=True))
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, "/tmp/repo/model.safetensors")
    api = HfApi()
    api.create_repo(REPO, private=True, exist_ok=False)
    api.upload_folder(repo_id=REPO, folder_path="/tmp/repo", commit_message="RepDS-S on CIFAR-10: weights, code and results")
    info = api.model_info(REPO, files_metadata=True)
    print("PRIVATE", info.private, [(s.rfilename, s.size) for s in info.siblings])


@app.function(volumes={"/vol": vol.read_only()}, secrets=[sec], gpu="l40s", cpu=2, memory=8192, timeout=600)
def check():
    """Uses only the downloaded repo (plus CIFAR-10 test images) and compares with the original certificates."""
    import json, torch
    from huggingface_hub import snapshot_download
    d = snapshot_download(REPO)
    sys.path.insert(0, d)
    from load import load_repds
    from smooth import certify
    from train import load
    m = load_repds(d, "cuda")
    X, Y = load("/vol/data/test.parquet")
    for s in (0.25, 0.5, 1.0):
        old = [json.loads(l) for l in open(f"{d}/results/certify_s{s:g}_n10000.jsonl")]
        same, gap = 0, 0.0
        for k in range(12):
            j = k * 20
            c, r = certify(lambda b: m(b, s), X[j].float().cuda() / 255, s, 10, bs=1000, gen=torch.Generator("cuda").manual_seed(j))
            assert old[k][0] == int(Y[j])
            same += c == old[k][1]; gap = max(gap, abs(r - old[k][2]))
        print(f"CHECK sigma {s}: {same}/12 same answer, largest radius difference {gap:.4f}")


@app.local_entrypoint()
def main():
    push.remote()
    check.remote()
