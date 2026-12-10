"""CurlScore: out-of-distribution detection from the skew-symmetric part of the score Jacobian.

Equation, remark and proposition numbers below refer to the main paper.

A true score field is a gradient, s = grad log p, so its Jacobian is a Hessian and is symmetric,
and the skew-symmetric part of an ideal in-distribution score Jacobian is therefore exactly zero
(Remark 1, the conservative null). A learned score is never constrained to be a gradient, and the
skew-symmetric part of its Jacobian

    A = (J - J^T) / 2                                                              # Eq. (3)

measures how far it departs from one. Proposition 1 bounds this quantity on in-distribution
inputs, and Proposition 2 shows that the largest singular value of A is what separates the two
populations. CurlScore is that largest singular value, used directly as a per-sample OOD score
(Eq. 8): a higher value means more out-of-distribution.

The network that is differentiated is the *denoiser* D rather than the score s. The two Jacobians
are related by J_D = I + sigma^2 J_s, and the identity is symmetric, so it cancels in the skew
part:

    skew(J_D) = sigma^2 * skew(J_s).

At a fixed noise level sigma^2 is a positive constant shared by every image, so it rescales all
scores identically and leaves the ranking, and hence the AUROC, unchanged.

The Jacobian is never assembled. A is applied to a vector through one vector-Jacobian product and
one Jacobian-vector product, and its largest singular value is obtained by power iteration, so the
cost is a handful of network evaluations per image rather than a d x d matrix.

Interface: `net` is any callable `net(x, sigma) -> denoised`, where `x` has shape (B, C, H, W), the
return value has the same shape, and `sigma` is a 0-dimensional tensor on the same device as `x`.
Nothing else about the backbone is assumed.
"""
import numpy as np
import torch


def jacobian_products(net, x, sigma, v):
    """Return (J v, J^T v) for the Jacobian J of `net` with respect to `x`.

    J^T v is a plain vector-Jacobian product. J v is obtained by the double-backward trick: the
    quantity J^T u is linear in the cotangent u, so differentiating it with respect to u along v
    yields J v. This uses reverse-mode autodiff only, which matters because diffusion backbones
    often define custom autograd.Functions that provide no forward-mode rule.
    """
    x1 = x.detach().requires_grad_(True)
    Jt_v = torch.autograd.grad(net(x1, sigma), x1, grad_outputs=v)[0]

    x2 = x.detach().requires_grad_(True)
    out = net(x2, sigma)
    u = torch.zeros_like(out, requires_grad=True)
    Jt_u = torch.autograd.grad(out, x2, grad_outputs=u, create_graph=True)[0]
    J_v = torch.autograd.grad(Jt_u, u, grad_outputs=v)[0]
    return J_v, Jt_v


def apply_A(net, x, sigma, v):
    """Apply the skew-symmetric part A = (J - J^T) / 2 of the Jacobian to v; Eq. (3)."""
    J_v, Jt_v = jacobian_products(net, x, sigma, v)
    return 0.5 * (J_v - Jt_v)


def _normalize(v):
    """Scale every element of the batch to unit norm, independently."""
    n = v.flatten(1).norm(dim=1).clamp_min(1e-20)
    return v / n.view(-1, *([1] * (v.dim() - 1)))


def sigma1(net, x, sigma, n_iters=5):
    """Largest singular value of A, one value per element of the batch `x`.

    Power iteration on A^T A. Because A is skew-symmetric we have A^T = -A, so the transposed
    application reuses the same routine with a sign flip and needs no separate operator.

    Convergence is fast here for a structural reason: the singular values of a skew-symmetric
    matrix occur in equal pairs, so the top eigenvalue of A^T A is (at least) doubly degenerate
    and the rate is governed by the gap between sigma_1 and sigma_3 rather than sigma_1 and
    sigma_2. A handful of iterations therefore suffices. The rate is proved in the convergence
    proposition of the supplementary material, and `selftest.py` reproduces it numerically.
    """
    v = _normalize(torch.randn_like(x))
    s1 = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    shape = (-1, *([1] * (x.dim() - 1)))
    for _ in range(n_iters):
        w = apply_A(net, x, sigma, v)
        AtAv = -apply_A(net, x, sigma, w)                 # A^T (A v) = -A (A v)
        norm = AtAv.flatten(1).norm(dim=1)
        v = AtAv / norm.clamp_min(1e-20).view(shape)
        s1 = torch.sqrt(norm.clamp_min(0.0))              # sqrt of the top eigenvalue of A^T A
    return s1


def curl_score(net, images, sigma, n_draws=8, n_iters=5, batch=24):
    """CurlScore for a batch of clean images; Eq. (8) of the paper.

    Each image is noised to the working noise level, sigma_1 of A is estimated at that noised
    point, and the estimates are averaged over independent draws.

    images   : tensor of shape (N, C, H, W) with values in [-1, 1]
    sigma    : noise level, a float or a 0-dimensional tensor
    n_draws  : independent noise draws averaged over, to reduce the variance of the estimate
    n_iters  : power iterations per draw
    batch    : images per network call; it sets speed and memory, and because the noise is drawn
               one chunk at a time it also fixes the random stream, so under a fixed seed two
               batch sizes give scores that differ by sampling noise

    Returns a numpy array of length N. Higher means more out-of-distribution.

    Cost: one application of A is two forward passes, each power iteration applies A twice, so a
    single image takes 4 * n_iters * n_draws forward passes.
    """
    # Diffusion backbones commonly index the network by a tensor noise level rather than a Python
    # float, so normalise once here and hand the network a 0-dimensional tensor from then on.
    if not torch.is_tensor(sigma):
        sigma = torch.tensor(float(sigma), device=images.device, dtype=images.dtype)

    n = images.shape[0]
    total = np.zeros(n)
    for _ in range(n_draws):
        for start in range(0, n, batch):
            x0 = images[start:start + batch]
            x = x0 + sigma * torch.randn_like(x0)
            s1 = sigma1(net, x, sigma, n_iters=n_iters)
            total[start:start + x0.shape[0]] += s1.detach().cpu().numpy()
            if x.is_cuda:
                # the double-backward graph is large; release it between chunks
                torch.cuda.empty_cache()
    return total / n_draws
