# RepDS recreation: CIFAR-10 results (2026-12-26)

**Outcome:** the paper's CIFAR-10 numbers for RepDS-S were reproduced within sampling noise. One training run, one seed.

Paper: "Fast Randomized Smoothing via Representation Space Denoising" (Shin & Jeong, ICLR 2027). Code: this folder.
Run: Modal, H100, 10:50 to 14:17 UTC, finished normally, billed $15.97.

"Certified accuracy at radius r" is the share of test images that are classified correctly with a guarantee that no
change to the image smaller than r (L2 distance, pixels scaled 0 to 1) can alter the answer. ACR is the average guaranteed radius.
Both sides use 500 test images, N0=100, N=10,000, alpha=0.001. Values in % except ACR.

## Per noise level

| sigma | | radius 0 | 0.25 | 0.5 | 0.75 | 1.0 | ACR |
|---|---|---|---|---|---|---|---|
| 0.25 | ours | 90.6 | 81.0 | 65.4 | 48.4 | 0.0 | 0.565 |
| 0.25 | paper | 90.8 | 80.6 | 68.0 | 46.8 | - | 0.569 |
| 0.5 | ours | 75.8 | 66.8 | 58.8 | 47.8 | 37.4 | 0.729 |
| 0.5 | paper | - | 68.0 | 58.2 | 49.0 | 37.0 | 0.739 |
| 1.0 | ours | 53.8 | 47.6 | 41.4 | 35.4 | 29.8 | 0.688 |

The 0.0 is expected: at sigma 0.25 with N=10,000 the largest radius that can be certified is about 0.80.
The paper gives no N=10,000 row for sigma 1.0. Paper rows are from its Tables 5, 8 and 9.

## Best over the noise levels

| radius | ours | paper |
|---|---|---|
| 0.25 | 81.0 | 80.6 |
| 0.5 | 65.4 | 68.0 |
| 0.75 | 48.4 | 49.0 |
| 1.0 | 37.4 | 37.0 |

## Against the older method (paper's own numbers; we did not run it)

| ACR | sigma 0.25 | sigma 0.5 |
|---|---|---|
| ours | 0.565 | 0.729 |
| older method (DDS), standard encoder | 0.500 | 0.664 |
| older method (DDS), fine-tuned encoder | 0.553 | 0.723 |

Clearly above the standard version. The lead over the fine-tuned version is too small to call with 500 images.

## Limits

- 500 images give about +/-4 points of sampling noise, so small gaps either way mean nothing.
- One seed. Settings the paper leaves out were guessed (marked UNSTATED in the code), including which 500 test images to use.
- The paper's headline CIFAR-10 table uses N=100,000; that was not run.
- Speed was not compared: we measured 0.06 s per 1,000 draws on an H100; the paper's 0.791 s is from different hardware.
- ImageNet and the paper's other experiments were not attempted.

## Raw output

    RESULT {'CA@0': 90.60000000000001, 'CA@0.25': 81.0, 'CA@0.5': 65.4, 'CA@0.75': 48.4, 'CA@1': 0.0, 'ACR': 0.5649477894424292, 'sigma': 0.25, 'n': 10000, 'images': 500, 'sec_per_1000_draws': 0.06277277918145208}
    RESULT {'CA@0': 75.8, 'CA@0.25': 66.8, 'CA@0.5': 58.8, 'CA@0.75': 47.8, 'CA@1': 37.4, 'ACR': 0.7287706631859865, 'sigma': 0.5, 'n': 10000, 'images': 500, 'sec_per_1000_draws': 0.061704982625375875}
    RESULT {'CA@0': 53.800000000000004, 'CA@0.25': 47.599999999999994, 'CA@0.5': 41.4, 'CA@0.75': 35.4, 'CA@1': 29.799999999999997, 'ACR': 0.6883008138412356, 'sigma': 1.0, 'n': 10000, 'images': 500, 'sec_per_1000_draws': 0.06189242447956953}

## Independent re-check, 2026-12-26 22:00 to 22:15 UTC

Script: `check/check_app.py` (Modal, H100, about $2). It uses only the public Hugging Face
files (anonymous download), a fresh copy of the CIFAR-10 test set, and the unmodified reference certification code of
Cohen et al. 2019 (`locuslab/smoothing`, `code/core.py`, sha256 `194857134fbc...`). N0 = 100, N = 10,000, alpha = 0.001.

- Same photos as the published run (first 60, sigma 0.5): 60 of 60 same answers, largest radius difference 0.10, ACR 0.812 vs 0.807.
- 500 photos not used before (test indices 10, 30, 50, ...):

| sigma | r = 0 | 0.25 | 0.5 | 0.75 | 1.0 | ACR |
|---|---|---|---|---|---|---|
| 0.25 | 87.8 | 77.8 | 64.8 | 44.6 | 0.0 | 0.545 |
| 0.5 | 73.6 | 66.2 | 55.8 | 44.0 | 34.6 | 0.692 |

These are 1 to 4 points below the first 500 photos and the paper, each gap inside sampling noise (about 3 points standard
error for a difference between two sets of 500), but all in the same direction. Fair wording: close to the paper, possibly slightly below.

Also re-verified: paper figures against Tables 8 and 9 of the PDF; scores recomputed from the public per-image files;
public files identical to the local code; no keys in the public files; no official code found online.
Note: the paper's headline CIFAR-10 table (Table 2) uses N = 100,000 and reports 83.2 / 70.0 / 52.2 / 38.4 at radii
0.25 / 0.5 / 0.75 / 1.0. That protocol was not run here, so do not compare our numbers with that table.
