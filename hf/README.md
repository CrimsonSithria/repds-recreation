---
license: apache-2.0
base_model: facebook/dinov2-small
datasets:
- uoft-cs/cifar10
pipeline_tag: image-classification
tags:
- certified-robustness
- randomized-smoothing
- adversarial-robustness
- reproduction
---

# RepDS-S on CIFAR-10 (unofficial reproduction)

An independent reproduction of the CIFAR-10 model from
[**Fast Randomized Smoothing via Representation Space Denoising**](https://openreview.net/forum?id=l69cFqdnt6)
by **Jeongjin Shin and Jongheon Jeong** (ICLR 2027). The method and all ideas are theirs. This repo is not affiliated
with or endorsed by the authors. The code was written from the paper with the help of Claude, because we found no
public code at the time (December 2026).

**Result: the paper's CIFAR-10 numbers at N = 10,000 were reproduced within sampling noise**, with one training run and one seed.
A second set of 500 test images scored 1 to 4 points lower (see *Independent re-check*), so read this as close to the paper, possibly slightly below.

## What it does

The model classifies a photo by adding random noise to it thousands of times and taking a majority vote. That vote comes
with a mathematical guarantee: no change to the photo smaller than a certain size can alter the answer. Earlier methods
clean each noisy photo with a diffusion model first, which is slow. RepDS instead trains the image encoder
(DINOv2 ViT-S/14) to produce clean features directly from the noisy photo.

## Results

Certified accuracy: the share of 500 test images that are classified correctly *and* guaranteed at that L2 radius
(pixels scaled 0 to 1). ACR is the average certified radius. Both sides use N0 = 100, N = 10,000, alpha = 0.001.
Values are percentages except ACR.

| noise σ | | r = 0 | 0.25 | 0.5 | 0.75 | 1.0 | ACR |
|---|---|---|---|---|---|---|---|
| 0.25 | this model | 90.6 | 81.0 | 65.4 | 48.4 | 0.0 | 0.565 |
| 0.25 | paper | 90.8 | 80.6 | 68.0 | 46.8 | – | 0.569 |
| 0.5 | this model | 75.8 | 66.8 | 58.8 | 47.8 | 37.4 | 0.729 |
| 0.5 | paper | – | 68.0 | 58.2 | 49.0 | 37.0 | 0.739 |
| 1.0 | this model | 53.8 | 47.6 | 41.4 | 35.4 | 29.8 | 0.688 |

Paper rows come from its Tables 5, 8 and 9; it gives no N = 10,000 row for σ = 1.0. At σ = 0.25, N = 10,000 cannot
certify a radius above about 0.80, hence the 0.0. Per-image outputs are in `results/`.

## Independent re-check

To test the result beyond the first 500 images, the published weights were certified again with the unmodified
reference code of Cohen et al. (2019) ([locuslab/smoothing](https://github.com/locuslab/smoothing), `code/core.py`),
with the same settings (N0 = 100, N = 10,000, alpha = 0.001). The script is `check/check_app.py`.

- Same images as above (the first 60, σ = 0.5): the same class for 60 of 60, ACR 0.812 against 0.807.
- 500 different test images (indices 10, 30, 50, …):

| noise σ | r = 0 | 0.25 | 0.5 | 0.75 | 1.0 | ACR |
|---|---|---|---|---|---|---|
| 0.25 | 87.8 | 77.8 | 64.8 | 44.6 | 0.0 | 0.545 |
| 0.5 | 73.6 | 66.2 | 55.8 | 44.0 | 34.6 | 0.692 |

These are 1 to 4 points below the first set and the paper. Each gap is inside sampling noise for 500 images, but they
all point the same way. The paper does not say which 500 images it used.

## Limits

- 500 images give roughly ±4 points of sampling noise, so small gaps in either direction mean nothing.
- One seed. The paper's headline CIFAR-10 table (Table 2: 83.2 / 70.0 / 52.2 / 38.4 at radii 0.25 / 0.5 / 0.75 / 1.0)
  uses N = 100,000, which was not run. Do not compare the numbers here with that table.
- ImageNet and the paper's other experiments were not attempted, and no baseline method was rerun.
- Speed was not compared with the paper: the hardware differs.
- The guarantee covers small L2 changes only. It says nothing about rotations, crops or other photos.
- CIFAR-10 only: ten classes, 32×32 images. Do not use it for real decisions.

### Details the paper does not state, chosen here

Deployed head width 512 with GELU; no flips or crops; BF16 and gradient clipping at 1.0; sinusoidal frequencies and
noise-embedder shape; class and position embeddings frozen along with the patch embedding; every 20th test image.
Each is marked `UNSTATED` in the code or listed at the top of `train.py`.

## Use

```bash
hf download saaaxxx/repds-s-cifar10 --local-dir repds && cd repds
pip install -r requirements.txt
python load.py photo.png --sigma 0.5      # a GPU is strongly recommended
```

One model covers every noise level: pass the σ you added. Noise goes on the 32×32 image, without clipping.

## Training

Appendix E.2 settings: 150k updates of feature recovery (batch 256), 50k updates with classification and consistency
losses (batch 128, two noisy views), then a 600-step head fit. It took about 3 hours on one H100. Training and
certification together cost about $16.

| file | |
|---|---|
| `model.safetensors` | trained encoder, refinement blocks and head |
| `load.py` | load, classify, certify |
| `repds.py`, `train.py`, `smooth.py` | model, training, certification |
| `test_repds.py` | checks of the losses, the certificate and the initialisation |
| `modal_app.py` | how it was run on Modal |
| `results/` | training log, settings, per-image certificates, `independent_check.json` |
| `check/check_app.py` | the independent re-check |

## Citation

Please cite the original paper:

```bibtex
@inproceedings{shin2027fast,
  title     = {Fast Randomized Smoothing via Representation Space Denoising},
  author    = {Shin, Jeongjin and Jeong, Jongheon},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=l69cFqdnt6}
}
```
