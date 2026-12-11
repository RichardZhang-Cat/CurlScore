# CurlScore

[![arXiv](https://img.shields.io/badge/arXiv-2612.17065-b31b1b.svg)](https://arxiv.org/abs/2612.17065)

Official implementation of **CurlScore: Non-Conservative Geometry for OOD Detection in Diffusion Models** (AAAI 2027).

CurlScore is a training-free out-of-distribution score for pretrained diffusion models. A true
score field is a gradient, so its Jacobian is a symmetric Hessian; a learned score is never
constrained to be one. Writing `J` for the Jacobian of the learned score, CurlScore reads the
largest singular value of its skew-symmetric part `A = (J - J^T) / 2`. That matrix is exactly zero
for an ideal in-distribution score, so its size measures how far the learned field departs from
being a gradient. A higher value means more out-of-distribution.

This repository contains only the method. There is no training, no fine-tuning, and no dependence
on any particular diffusion codebase.

## Files

| File | Contents |
|---|---|
| `curlscore.py` | The method: applying `A` to a vector, the power iteration, and the score. |
| `evaluate.py` | AUROC and FPR95. |
| `selftest.py` | Correctness checks that need no checkpoint and no data. |
| `run_example.py` | Driver: score two directories of images and report the metrics. |

## Quick start

The self-test runs on the CPU in a few seconds and downloads nothing:

```
python selftest.py
```

It builds a small random network on a 16-dimensional input, materialises the full Jacobian, and
checks the matrix-free estimator against exact linear algebra: that `apply_A` reproduces `A v`,
that the operator really is skew-symmetric, that its singular values occur in equal pairs, and
that the power iteration recovers the exact largest singular value.

## Scoring real data

```
python run_example.py --id-dir <dir> --ood-dir <dir> \
    --model <checkpoint> --edm-root <dir> --timestep <t>
```

Each directory should hold PNG or JPEG images. `--timestep` is converted to a noise level by the
linear-beta schedule; pass `--sigma` instead to set it directly.

`load_denoiser` in `run_example.py` is the only backbone-specific function. Its body is the
adapter used for the results in the paper: the EDM checkpoints are pickled dnnlib objects, so the
`dnnlib` and `torch_utils` packages of the EDM release must be on the path, which is what
`--edm-root` is for. An EDM network is already a denoiser taking `(x, sigma)`, so no wrapper is
needed.

To use a different backbone, replace that body with anything satisfying

```
net(x, sigma) -> denoised
    x      : (B, C, H, W) with values in [-1, 1], already noised
    sigma  : the noise level, a 0-dimensional tensor on the same device as x
    return : the denoised prediction, same shape as x
```

A network that predicts the noise instead of the clean signal can be wrapped as
`lambda x, s: x - s * eps_net(x, s)`.

## Using the score directly

```python
from curlscore import curl_score

scores = curl_score(net, images, sigma, n_draws=8, n_iters=5)
```

`images` is `(N, C, H, W)` in `[-1, 1]`; the return value is a numpy array of length `N`.

## Requirements

`torch`, `numpy`, `scikit-learn`, `pillow`. No GPU is required for `selftest.py`; scoring real
images is much faster with one.

## Models and data

Nothing was trained or fine-tuned for this work; every number in the paper comes from a publicly
available pretrained checkpoint.

| Used for | Model | Source |
|---|---|---|
| CIFAR-10, CIFAR-100, SVHN, CelebA at 32x32 | unconditional EDM | [EigenScore](https://github.com/wustl-cig/EigenScore) |
| ImageNet at 64x64 | unconditional iDDPM | [improved-diffusion](https://github.com/openai/improved-diffusion) |
| flow matching on CIFAR-10 | 1-Rectified Flow | [RectifiedFlow](https://github.com/gnobitab/RectifiedFlow) |

The 500 in-distribution and 500 out-of-distribution test images used on every benchmark are the ones released by the [EigenScore](https://github.com/wustl-cig/EigenScore).


## Citation
If you find our work helpful for your research, please consider citing our paper:

```bibtex
@inproceedings{curlscore2027,
  title = {CurlScore: Non-Conservative Geometry for OOD Detection in Diffusion Models},
  author = {Chi Zhang and Wei Wang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

If you have any questions or suggestions, please feel free to contact me via `chi.zhang@bjtu.edu.cn`.