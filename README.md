# RepDS recreation (CIFAR-10)

Full write-up and per-noise tables: [`results.md`](results.md).

Trained model weights (public on Hugging Face): [`saaaxxx/repds-s-cifar10`](https://huggingface.co/saaaxxx/repds-s-cifar10).

## What was claimed

- **Authors claim** ("Fast Randomized Smoothing via Representation Space Denoising", Shin & Jeong, ICLR 2027, [OpenReview `l69cFqdnt6`](https://openreview.net/forum?id=l69cFqdnt6)): RepDS-S produces image classifiers with provably guaranteed resistance to small image tampering ("certified accuracy"), faster than older randomized-smoothing methods. No official code was found online.

## What we ran

- Rebuilt RepDS-S from the paper equations (`repds.py`, `smooth.py`, `train.py`) and trained one seed on CIFAR-10 on a Modal H100 (`modal_app.py`).
- Certified 500 CIFAR-10 test images at noise levels `sigma = 0.25, 0.5, 1.0` (`N0=100, N=10,000, alpha=0.001`).
- Ran an independent re-check (`check/check_app.py`) downloading only the public Hugging Face model, a fresh CIFAR-10 copy, and the unmodified reference certification code from `locuslab/smoothing` (`code/core.py`) on 60 repeated photos and 500 brand-new photos.

## What held up (and limits)

- **Held up, close to the paper (we ran):** best certified accuracy over noise levels on the first 500 photos vs paper (Tables 5, 8, 9):
  - radius 0.25: **81.0%** vs 80.6%
  - radius 0.50: **65.4%** vs 68.0%
  - radius 0.75: **48.4%** vs 49.0%
  - radius 1.00: **37.4%** vs 37.0%
  - Average certified radius (ACR): **0.565** vs 0.569 (`sigma 0.25`), **0.729** vs 0.739 (`sigma 0.5`).
- **Independent re-check (we ran):** 60/60 identical answers on the repeated photos; 1 to 4 points lower on 500 fresh photos (inside sampling noise, all in the same direction). Fair summary: close to the paper, possibly slightly below.
- **Only read (not run):** ImageNet results, the paper's `N=100,000` headline table (Table 2), and the comparison against older DDS methods.
- **Limits:** one training run / one seed; ±4 points sampling noise on 500 images; details left unstated in the paper were guessed (marked `UNSTATED` in code); speed was not directly compared on matched hardware.

## What it cost

- Main training + evaluation on Modal H100: **$15.97**.
- Independent re-check on Modal H100: **about $2**.

## Files & how to rerun

- `repds.py`, `smooth.py`, `train.py`, `test_repds.py` — core implementation, certification, training, and unit checks.
- `modal_app.py` — Modal H100 launcher.
- `check/check_app.py` — independent re-check using `saaaxxx/repds-s-cifar10` and `locuslab/smoothing`.
- `hf/` — helper scripts and README for the public Hugging Face release.
- `old/`, `pilot025.log` — earlier pilot scripts and log kept for traceability.

Model weights are not stored in git; download them from [`saaaxxx/repds-s-cifar10`](https://huggingface.co/saaaxxx/repds-s-cifar10). To rerun on Modal, execute `modal run modal_app.py` (requires Modal credentials and costs H100 GPU time) or `modal run check/check_app.py` for the independent re-check.
