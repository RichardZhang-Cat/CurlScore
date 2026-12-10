"""Score two directories of images with CurlScore and report AUROC and FPR95.

The method needs only a callable `net(x, sigma) -> denoised`. `load_denoiser` below is the single
place that has to be adapted to a particular diffusion codebase; everything else is generic.

Example:

    python run_example.py --id-dir data/cifar10 --ood-dir data/svhn \\
        --model /path/to/checkpoint --timestep 75
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import torch
from PIL import Image

from curlscore import curl_score
from evaluate import auroc, fpr95


def sigma_from_timestep(t, total_steps=1000):
    """Noise level of the linear-beta schedule at timestep t, indexed from 0.

    sigma = sqrt((1 - abar_t) / abar_t), with betas spaced linearly from 1e-4 to 0.02. For
    instance t = 75 gives sigma = 0.2579.
    """
    if not 0 <= t < total_steps:
        raise ValueError(f"timestep {t} outside [0, {total_steps - 1}]")
    betas = np.linspace(1e-4, 0.02, total_steps, dtype=np.float64)
    abar = np.cumprod(1.0 - betas)[t]
    return float(np.sqrt((1.0 - abar) / abar))


def load_denoiser(path, device, edm_root=None):
    """Return a callable `net(x, sigma) -> denoised`.

    This is the only function tied to a particular diffusion codebase. The contract is:

        x      : tensor of shape (B, C, H, W) with values in [-1, 1], already noised
        sigma  : the noise level, a 0-dimensional tensor on the same device as x
        return : the denoised prediction, of the same shape as x

    The body below is the adapter used for the results reported in the paper. Those checkpoints
    are the unconditional EDM models released with the EigenScore code (see the README). Each is
    a pickled dnnlib object, so the `dnnlib` and `torch_utils` packages of the EDM release have to
    be importable before the pickle can be resolved; pass the directory holding them as
    `--edm-root`. An EDM network is already a denoiser taking (x, sigma), so no wrapper is needed.

    For a different backbone, replace the body. If the network predicts the noise eps rather than
    the clean signal, wrap it as

        lambda x, s: x - s * eps_net(x, s)

    and if it is indexed by a discrete timestep rather than a continuous sigma, close over the
    schedule and convert inside the wrapper. The network should be in eval mode with its
    parameters frozen; gradients are taken with respect to the input, never the weights.
    """
    if edm_root:
        for d in (edm_root, os.path.join(edm_root, "EDM")):
            if d not in sys.path:
                sys.path.insert(0, d)
    try:
        import dnnlib        # noqa: F401  the pickle refers to these two modules by name
        import torch_utils   # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "an EDM checkpoint is a pickled dnnlib object; put the dnnlib and torch_utils "
            "packages of the EDM release on the path with --edm-root"
        ) from exc

    with open(path, "rb") as f:
        net = pickle.load(f)["ema"].to(device).eval()
    for param in net.parameters():
        param.requires_grad_(False)   # gradients are taken w.r.t. the input, never the weights
    return net


def load_images(directory, device, limit=0):
    """Load every image in a directory as a (N, C, H, W) tensor scaled to [-1, 1]."""
    paths = sorted(
        p for ext in ("png", "jpg", "jpeg")
        for p in glob.glob(os.path.join(directory, f"*.{ext}"))
    )
    if not paths:
        raise SystemExit(f"no images found in {directory}")
    if limit:
        paths = paths[:limit]
    imgs = []
    for p in paths:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1) * 2 - 1)
    return torch.stack(imgs).to(device)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id-dir", required=True, help="directory of in-distribution images")
    ap.add_argument("--ood-dir", required=True, help="directory of out-of-distribution images")
    ap.add_argument("--model", required=True, help="path to the diffusion checkpoint")
    ap.add_argument("--edm-root", default=None,
                    help="directory holding the dnnlib and torch_utils packages of the EDM "
                         "release, required to unpickle an EDM checkpoint")
    noise = ap.add_mutually_exclusive_group(required=True)
    noise.add_argument("--sigma", type=float, help="noise level to score at")
    noise.add_argument("--timestep", type=int,
                       help="timestep, converted to sigma by the linear-beta schedule")
    ap.add_argument("--n-draws", type=int, default=8, help="noise draws averaged over")
    ap.add_argument("--n-iters", type=int, default=5, help="power iterations per draw")
    ap.add_argument("--batch", type=int, default=24, help="images per network call")
    ap.add_argument("--limit", type=int, default=0,
                    help="score only the first N images of each directory (0 = all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    sigma = args.sigma if args.sigma is not None else sigma_from_timestep(args.timestep)
    net = load_denoiser(args.model, args.device, args.edm_root)

    id_images = load_images(args.id_dir, args.device, args.limit)
    ood_images = load_images(args.ood_dir, args.device, args.limit)
    print(f"sigma {sigma:.4f} | n_draws {args.n_draws} | n_iters {args.n_iters} | "
          f"{id_images.shape[0]} ID and {ood_images.shape[0]} OOD images")

    kw = dict(n_draws=args.n_draws, n_iters=args.n_iters, batch=args.batch)
    id_scores = curl_score(net, id_images, sigma, **kw)
    ood_scores = curl_score(net, ood_images, sigma, **kw)

    print(f"mean CurlScore   ID {id_scores.mean():.4f}   OOD {ood_scores.mean():.4f}")
    print(f"AUROC  {auroc(id_scores, ood_scores):.4f}")
    print(f"FPR95  {fpr95(id_scores, ood_scores):.4f}   "
          f"(OOD as the positive class; see evaluate.py)")


if __name__ == "__main__":
    main()
