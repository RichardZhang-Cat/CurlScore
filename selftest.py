"""Verify the estimator without a checkpoint and without a dataset.

Everything here runs on the CPU in a few seconds. A small random network stands in for the
denoiser, on an input small enough that the full Jacobian can be materialised, which makes it
possible to check the matrix-free estimator against exact linear algebra:

  1. `apply_A` reproduces A v for random v, where A = (J - J^T)/2 is built from an explicit
     Jacobian;
  2. the operator that `apply_A` implements really is skew-symmetric;
  3. the singular values of A occur in equal pairs, the structural property that the convergence
     analysis relies on;
  4. the power iteration in `sigma1` recovers the exact largest singular value.

The functions under test are the ones the method itself uses; nothing is re-implemented here.

Run with:  python selftest.py
"""
import torch

from curlscore import apply_A, sigma1

SHAPE = (1, 1, 4, 4)     # d = 16, small enough for an explicit Jacobian
DIM = 16
SIGMA = 0.25
DTYPE = torch.float64    # tight tolerances; the method itself is dtype-agnostic


def make_net(seed=0):
    """A small random network standing in for a diffusion denoiser.

    It only has to satisfy the interface `net(x, sigma) -> denoised` with x of shape (B, C, H, W).
    Nothing about it needs to be a real denoiser for the algebraic checks below.
    """
    torch.manual_seed(seed)
    layers = torch.nn.Sequential(
        torch.nn.Linear(DIM, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, DIM),
    ).to(DTYPE)
    for p in layers.parameters():
        p.requires_grad_(False)

    def net(x, sigma):
        return layers(x.flatten(1)).view_as(x)

    return net


def explicit_skew(net, x, sigma):
    """Materialise J by differentiating every output coordinate, then take its skew part.

    Only feasible because the input here is 16-dimensional; the method never does this.
    """
    def flat(v):
        return net(v.view(SHAPE), sigma).flatten()

    J = torch.autograd.functional.jacobian(flat, x.flatten())
    return 0.5 * (J - J.T), J


def main():
    torch.manual_seed(0)
    net = make_net()
    x = torch.randn(SHAPE, dtype=DTYPE)
    A, _ = explicit_skew(net, x, SIGMA)

    # 1. the matrix-free application agrees with the explicit matrix
    v = torch.randn(SHAPE, dtype=DTYPE)
    got = apply_A(net, x, SIGMA, v).flatten()
    want = A @ v.flatten()
    err = (got - want).abs().max().item()
    assert err < 1e-9, f"apply_A does not match A @ v (max abs error {err:.2e})"
    print(f"  [1/4] apply_A matches the explicit A v            max abs error {err:.2e}")

    # 2. the operator that apply_A implements is skew-symmetric
    basis = torch.eye(DIM, dtype=DTYPE)
    cols = [apply_A(net, x, SIGMA, e.view(SHAPE), ).flatten() for e in basis]
    M = torch.stack(cols, dim=1)                     # M[:, j] = A e_j
    skew_err = (M + M.T).abs().max().item()
    assert skew_err < 1e-9, f"the operator is not skew-symmetric (max abs error {skew_err:.2e})"
    print(f"  [2/4] the operator is skew-symmetric              max abs error {skew_err:.2e}")

    # 3. singular values come in equal pairs
    sv = torch.linalg.svdvals(A)
    pair_err = (sv[0::2] - sv[1::2]).abs().max().item()
    assert pair_err < 1e-8, f"singular values do not pair up (max gap {pair_err:.2e})"
    print(f"  [3/4] singular values occur in equal pairs        max gap {pair_err:.2e}")

    # 4. the power iteration recovers the exact largest singular value.
    #    More iterations are used here than the paper uses, precisely to check convergence.
    exact = sv[0].item()
    torch.manual_seed(1)
    got = sigma1(net, x, SIGMA, n_iters=60).item()
    rel = abs(got - exact) / exact
    assert rel < 1e-6, f"power iteration did not converge (relative error {rel:.2e})"
    print(f"  [4/4] power iteration recovers sigma_1            "
          f"{got:.10f} vs {exact:.10f}, relative error {rel:.2e}")

    # The convergence rate is set by the gap to the next *distinct* singular value. Because the
    # spectrum is paired, sigma_2/sigma_1 is exactly 1, so an iteration limited by that ratio could
    # never converge at all; what limits it is sigma_3/sigma_1. The decay below tracks
    # (sigma_3/sigma_1)^(4*iters), the rate proved in the paper.
    r2 = (sv[1] / sv[0]).item()
    r3 = (sv[2] / sv[0]).item()
    print(f"\nconvergence  (sigma_2/sigma_1 = {r2:.6f}, an exact pair; "
          f"sigma_3/sigma_1 = {r3:.4f})")
    print("  iters    sigma_1 estimate    relative error    (sigma_3/sigma_1)^(4*iters)")
    for it in (1, 2, 3, 5, 10, 20):
        torch.manual_seed(1)
        est = sigma1(net, x, SIGMA, n_iters=it).item()
        print(f"  {it:>5}    {est:.10f}     {abs(est - exact) / exact:.2e}          {r3 ** (4 * it):.2e}")

    torch.manual_seed(1)
    late = abs(sigma1(net, x, SIGMA, n_iters=20).item() - exact) / exact
    assert late < 1e-8, (
        "the iteration did not converge; if the rate were governed by sigma_2 rather than "
        "sigma_3 it could not, since sigma_2/sigma_1 = 1 here"
    )
    print("\nall checks passed")


if __name__ == "__main__":
    main()
