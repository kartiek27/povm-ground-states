"""Sample estimators of Pauli expectation values and their gradients.

All expectation values are sample means of single-shot estimators
(:mod:`povm_gs.povm`):  <P> ~ (1/N) sum_n prod_{j in supp P} b^{(n)}_{j, alpha_j},
with b^{(n)}_j = 3 n_{x^{(n)}_j} the estimator Bloch vector of sample n.

Operators are addressed by integer ids into the tables built by
:func:`povm_gs.paulis.build_product_tables` (``sites_padded``, ``axes_padded``,
``offsets``).  Everything is computed in blocks of operators x samples so the
memory footprint is independent of the number of operators, which grows as
~ L^2 R^2 for the products needed by the Gram matrices.

Two ways of turning these estimators into gradients are provided:

* :func:`st_bloch_gradients`  - gradients of the batch-mean losses with respect
  to the sample Bloch vectors, to be back-propagated through the
  Gumbel-softmax straight-through samples (manuscript Sec. IV C 2).
* :func:`per_sample_costs`    - the single-sample values of the losses, used by
  the score-function estimator  grad E_p[c] = E_p[(c(x) - b) grad log p(x)].
  Because the energy and, at fixed eigenvectors v and weights f, the PSD loss
  are both *linear* in p(x), this estimator is unbiased.
"""

from __future__ import annotations

from typing import Optional

import torch


# --------------------------------------------------------------------- helpers

def _block_products(bloch: torch.Tensor, sites: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    """prod_t bloch[:, sites[m, t], axes[m, t]] for a block of M weight-w operators.

    bloch: (b, L, 3); sites, axes: (M, w) long.  Returns (b, M) float64.
    The product is streamed over t to avoid a (b, M, w, 3) intermediate.
    """
    b = bloch.shape[0]
    M, w = sites.shape
    prod = torch.ones((b, M), device=bloch.device, dtype=torch.float64)
    for t in range(w):
        vt = bloch[:, sites[:, t], :]  # (b, M, 3)
        idx = axes[:, t].view(1, M, 1).expand(b, -1, 1)
        prod = prod * vt.gather(dim=2, index=idx).squeeze(-1)
    return prod


def exps_for_ids(
    bloch: torch.Tensor,
    ids: torch.Tensor,
    sites_padded: torch.Tensor,
    axes_padded: torch.Tensor,
    *,
    batch_chunk: int = 4096,
) -> torch.Tensor:
    """Sample means of an arbitrary (small) list of operator ids.  Differentiable in ``bloch``."""
    ids = ids.to(torch.long).reshape(-1)
    s_all = sites_padded[ids]
    a_all = axes_padded[ids]
    w_all = (s_all >= 0).sum(dim=1)
    out = torch.empty((ids.numel(),), device=bloch.device, dtype=torch.float32)
    B = bloch.shape[0]
    zero_mask = w_all == 0
    if zero_mask.any():
        out[zero_mask] = 1.0
    for wgt in range(1, int(w_all.max().item()) + 1 if ids.numel() else 1):
        mask = w_all == wgt
        if not mask.any():
            continue
        sites = s_all[mask, :wgt].to(torch.long)
        axes = a_all[mask, :wgt].to(torch.long)
        acc = None
        for b0 in range(0, B, batch_chunk):
            blk = _block_products(bloch[b0:b0 + batch_chunk], sites, axes).sum(dim=0)
            acc = blk if acc is None else acc + blk
        out[mask] = (acc / float(B)).to(torch.float32)
    return out


# ------------------------------------------------------------- buffer estimator

@torch.no_grad()
def compute_exps_trainval(
    bloch: torch.Tensor,
    sites_padded: torch.Tensor,
    axes_padded: torch.Tensor,
    offsets: torch.Tensor,
    n_train: Optional[int] = None,
    *,
    op_block: int = 16_000,
    batch_chunk: int = 4_000,
):
    """Expectation values of *all* operator ids from a (buffer) batch of samples.

    If ``n_train`` is given the batch is split into a 'training' part
    ``bloch[:n_train]`` and a 'validation' part ``bloch[n_train:]`` and both
    expectation vectors are returned (manuscript Sec. IV B 3).

    Returns ``(num_ops,)`` float32 tensor(s); entry 0 is the identity (= 1).
    Numerically identical to ``cost_SIC_k.compute_exps_fast_trainval`` of the
    original scripts (float32 accumulation over sample blocks).
    """
    device = bloch.device

    def _one(bp: torch.Tensor) -> torch.Tensor:
        Bp = bp.shape[0]
        num_ops = sites_padded.shape[0]
        max_w = offsets.shape[0] - 1
        exps = torch.empty((num_ops,), dtype=torch.float32, device=device)
        exps[0] = 1.0
        for w in range(1, max_w + 1):
            s, e = int(offsets[w, 0].item()), int(offsets[w, 1].item())
            if e <= s:
                continue
            for op0 in range(s, e, op_block):
                op1 = min(e, op0 + op_block)
                M = op1 - op0
                sites = sites_padded[op0:op1, :w].to(torch.long)
                axes = axes_padded[op0:op1, :w].to(torch.long)
                acc = torch.zeros((M,), dtype=torch.float32, device=device)
                for b0 in range(0, Bp, batch_chunk):
                    bchunk = bp[b0:b0 + batch_chunk]
                    bc = bchunk.shape[0]
                    v = bchunk[:, sites, :]  # (bc, M, w, 3)
                    a = axes.view(1, M, w, 1).expand(bc, -1, -1, 1)
                    acc += v.gather(dim=3, index=a).squeeze(-1).prod(dim=2).sum(dim=0)
                exps[op0:op1] = acc / float(Bp)
        return exps

    if n_train is None:
        return _one(bloch)
    B = bloch.shape[0]
    if not (0 < n_train < B):
        raise ValueError(f"n_train must be in (0, {B}), got {n_train}")
    return _one(bloch[:n_train]), _one(bloch[n_train:])


# ------------------------------------------------- straight-through (paper) path

def st_bloch_gradients(
    bloch: torch.Tensor,
    w_psd: torch.Tensor,
    h_ind: torch.Tensor,
    h_val: torch.Tensor,
    sites_padded: torch.Tensor,
    axes_padded: torch.Tensor,
    offsets: torch.Tensor,
    *,
    op_block: int = 8_000,
    batch_chunk: int = 8_000,
):
    """Gradients with respect to the sample Bloch vectors of

        S(b)   = Re sum_p w_psd[p] <P_p>      (PSD functional, sum_{k,a} f v^dag M v)
        E(b)   = sum_t h_val[t] <P_{h_ind[t]}> (energy)

    where <.> are batch means.  The gradient is accumulated block by block
    with respect to a detached leaf, so peak memory is set by
    ``op_block x batch_chunk``.  Returns ``(grad_S, grad_E, S, E)`` with the
    gradients shaped like ``bloch``.
    """
    device = bloch.device
    B = bloch.shape[0]
    w_psd = w_psd.to(device=device, dtype=torch.complex64)
    grad_S = torch.zeros_like(bloch, dtype=torch.float32)
    S_val = w_psd[0].real.clone()

    max_w = offsets.shape[0] - 1
    for wgt in range(1, max_w + 1):
        s, e = int(offsets[wgt, 0].item()), int(offsets[wgt, 1].item())
        for op0 in range(s, e, op_block):
            op1 = min(e, op0 + op_block)
            w_block = w_psd[op0:op1].to(torch.complex128)
            if torch.all(w_block == 0):
                continue
            leaf = bloch.detach().requires_grad_(True)
            sites = sites_padded[op0:op1, :wgt].to(torch.long)
            axes = axes_padded[op0:op1, :wgt].to(torch.long)
            acc = None
            for b0 in range(0, B, batch_chunk):
                blk = _block_products(leaf[b0:b0 + batch_chunk], sites, axes).sum(dim=0)
                acc = blk if acc is None else acc + blk
            exps_block = (acc / float(B)).to(torch.float32)
            chunk = (w_block * exps_block.to(torch.complex128)).sum().real
            (g,) = torch.autograd.grad(chunk, leaf)
            grad_S.add_(g)
            S_val = S_val + chunk.detach()

    leaf = bloch.detach().requires_grad_(True)
    E = torch.dot(h_val.to(device), exps_for_ids(leaf, h_ind, sites_padded, axes_padded, batch_chunk=batch_chunk))
    (grad_E,) = torch.autograd.grad(E, leaf)
    return grad_S, grad_E, S_val.detach(), E.detach()


# ------------------------------------------------------ score-function path

@torch.no_grad()
def per_sample_costs(
    bloch: torch.Tensor,
    w_psd: torch.Tensor,
    h_ind: torch.Tensor,
    h_val: torch.Tensor,
    sites_padded: torch.Tensor,
    axes_padded: torch.Tensor,
    offsets: torch.Tensor,
    *,
    op_block: int = 8_000,
    batch_chunk: int = 8_000,
):
    """Single-sample values s(x) and e(x) of the PSD functional and the energy.

    s(x) = Re sum_p w_psd[p] P_p(x)  and  e(x) = sum_t h_val[t] P_{h_ind[t]}(x),
    so that their batch means equal the S and E of :func:`st_bloch_gradients`.
    Each is bounded, |P_p(x)| <= 3^{w_p} (Eq. 26), which keeps the variance of
    the score-function gradient under control.  Returns two ``(B,)`` float64 tensors.
    """
    device = bloch.device
    B = bloch.shape[0]
    w_re = w_psd.to(device).real.to(torch.float64)
    s = torch.full((B,), float(w_re[0]), device=device, dtype=torch.float64)
    max_w = offsets.shape[0] - 1
    for wgt in range(1, max_w + 1):
        lo, hi = int(offsets[wgt, 0].item()), int(offsets[wgt, 1].item())
        for op0 in range(lo, hi, op_block):
            op1 = min(hi, op0 + op_block)
            wb = w_re[op0:op1]
            if torch.all(wb == 0):
                continue
            sites = sites_padded[op0:op1, :wgt].to(torch.long)
            axes = axes_padded[op0:op1, :wgt].to(torch.long)
            for b0 in range(0, B, batch_chunk):
                s[b0:b0 + batch_chunk] += _block_products(bloch[b0:b0 + batch_chunk], sites, axes) @ wb

    h_ind = h_ind.to(torch.long)
    hs, ha = sites_padded[h_ind], axes_padded[h_ind]
    hw = (hs >= 0).sum(dim=1)
    e = torch.zeros((B,), device=device, dtype=torch.float64)
    hv = h_val.to(device=device, dtype=torch.float64)
    for wgt in range(1, int(hw.max().item()) + 1):
        m = hw == wgt
        if not m.any():
            continue
        prods = _block_products(bloch, hs[m, :wgt].to(torch.long), ha[m, :wgt].to(torch.long))
        e += prods @ hv[m]
    return s, e


def leave_one_out_baseline(c: torch.Tensor) -> torch.Tensor:
    """b_i = mean_{j != i} c_j.  Using it keeps the score-function gradient unbiased."""
    n = c.numel()
    return (c.sum() - c) / max(n - 1, 1)


@torch.no_grad()
def per_sample_energy(bloch: torch.Tensor, h_ind: torch.Tensor, h_val: torch.Tensor, sites_padded, axes_padded) -> torch.Tensor:
    """Single-sample energy e(x) = sum_t h_val[t] P_{h_ind[t]}(x), shape (B,) float64."""
    h_ind = h_ind.to(torch.long)
    hs, ha = sites_padded[h_ind], axes_padded[h_ind]
    hw = (hs >= 0).sum(dim=1)
    e = torch.zeros((bloch.shape[0],), device=bloch.device, dtype=torch.float64)
    hv = h_val.to(device=bloch.device, dtype=torch.float64)
    for wgt in range(1, int(hw.max().item()) + 1):
        m = hw == wgt
        if m.any():
            e += _block_products(bloch, hs[m, :wgt].to(torch.long), ha[m, :wgt].to(torch.long)) @ hv[m]
    return e
