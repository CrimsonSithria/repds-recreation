"""Load the trained model and classify or certify an image.

    from load import load_repds
    model = load_repds("saaaxxx/repds-s-cifar10")
    logits = model(x + 0.5 * torch.randn_like(x), sigma=0.5)   # x: (B, 3, 32, 32), pixels in [0, 1]

Or from the command line, on a picture file:  python load.py cat.png --sigma 0.5
"""
import argparse
import os

import torch
import torch.nn as nn
from safetensors.torch import load_file

from repds import Student, make_head, pool, preprocess
from smooth import certify

LABELS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class RepDS(nn.Module):
    def __init__(self, backbone="facebook/dinov2-small"):
        super().__init__()
        self.student = Student(backbone)
        self.head = make_head(self.student.enc.config.hidden_size)

    @torch.no_grad()
    def forward(self, noisy, sigma):
        s = torch.full((len(noisy),), float(sigma), device=noisy.device)
        with torch.autocast(noisy.device.type, dtype=torch.bfloat16, enabled=noisy.device.type == "cuda"):
            r = pool(self.student(preprocess(noisy), s))
        return self.head(r.float())


def load_repds(path=".", device="cpu"):
    """`path` is a local folder or a Hugging Face repo id."""
    f = os.path.join(path, "model.safetensors")
    if not os.path.exists(f):
        from huggingface_hub import hf_hub_download
        f = hf_hub_download(path, "model.safetensors")
    model = RepDS()
    model.load_state_dict(load_file(f))
    return model.to(device).eval()


if __name__ == "__main__":
    import numpy as np
    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--n", type=int, default=10_000)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.array(Image.open(a.image).convert("RGB").resize((32, 32)))).permute(2, 0, 1).float().to(dev) / 255
    m = load_repds(os.path.dirname(os.path.abspath(__file__)), dev)
    c, r = certify(lambda b: m(b, a.sigma), x, a.sigma, 10, n=a.n)
    print("abstains" if c < 0 else f"{LABELS[c]}, guaranteed for any change with L2 size below {r:.3f}")
