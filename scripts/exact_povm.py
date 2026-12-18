"""Exact sampling of SIC-POVM outcome strings from a pure state (ED wave function).

The tetrahedral effects are rank one, E_a = w_a |phi_a><phi_a| (w_a = 1/2).  Measuring site 0
with outcome a leaves the remaining sites in the pure state <phi_a|_0 |psi> (unnormalised),
with probability w_a || <phi_a|_0 |psi> ||^2.  Sampling site by site is therefore a chain of
contractions of the state vector: O(2^L) work per sample, batched on the GPU.

Site j is tensor factor j of psi.reshape([2]*L) (site 0 leftmost), the convention of
povm_gs.hamiltonians and povm_gs.povm.outcome_distribution_exact.

    python scripts/exact_povm.py --selftest
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.povm import effects  # noqa: E402


def sic_rank_one():
    """(phi (4, 2) complex128, w (4,) float64) with E_a = w_a |phi_a><phi_a|."""
    E = effects()
    lam, vec = torch.linalg.eigh(E)
    assert bool((lam[:, 0].abs() < 1e-12).all()), "effects are not rank one"
    return vec[:, :, 1].clone(), lam[:, 1].real.clone()


@torch.no_grad()
def sample_exact(psi: torch.Tensor, L: int, n: int, *, batch: int = 2048, device="cpu",
                 generator: torch.Generator | None = None, dtype=torch.complex128):
    """n exact outcome strings (n, L) int64 and their exact log-probabilities (n,) float64."""
    phi, w = sic_rank_one()
    phic = phi.conj().to(device, dtype)  # (4, 2): <phi_a|
    logw = torch.log(w).to(device)
    psi = psi.to(device, dtype).reshape(-1)
    psi = psi / torch.linalg.vector_norm(psi)
    toks, lps = [], []
    for b0 in range(0, n, batch):
        b = min(batch, n - b0)
        S = psi.unsqueeze(0).expand(b, -1)  # (b, 2^L), normalised
        lp = torch.zeros(b, dtype=torch.float64, device=device)
        tk = torch.empty((b, L), dtype=torch.long, device=device)
        for j in range(L):
            S = S.reshape(b, 2, -1)
            V = torch.einsum("as,bsr->bar", phic, S)  # (b, 4, rest): <phi_a| S
            nrm2 = (V.real ** 2 + V.imag ** 2).sum(-1)  # (b, 4)
            logp = (logw[None, :] + torch.log(nrm2.clamp_min(1e-300))).double()  # conditional (S normalised)
            p = torch.softmax(logp, dim=1)  # renormalise against rounding
            a = torch.multinomial(p, 1, generator=generator).squeeze(1)
            tk[:, j] = a
            lp += torch.log(p.gather(1, a[:, None]).squeeze(1))
            S = V[torch.arange(b, device=device), a]
            S = S / torch.sqrt(nrm2.gather(1, a[:, None]))
        toks.append(tk.cpu())
        lps.append(lp.cpu())
    return torch.cat(toks), torch.cat(lps)


@torch.no_grad()
def logprob_exact(psi: torch.Tensor, tokens: torch.Tensor, *, dtype=torch.complex128):
    """Exact log p(x) of given outcome strings (B, L), by the same contraction chain."""
    phi, w = sic_rank_one()
    phic = phi.conj().to(dtype)
    B, L = tokens.shape
    S = psi.to(dtype).reshape(1, -1).expand(B, -1)
    lp = torch.zeros(B, dtype=torch.float64)
    for j in range(L):
        S = S.reshape(B, 2, -1)
        V = torch.einsum("as,bsr->bar", phic, S)[torch.arange(B), tokens[:, j]]
        n2 = (V.abs() ** 2).sum(-1)  # S is normalised, so this is the conditional weight / w_a
        lp += torch.log(w[tokens[:, j]]) + torch.log(n2)
        S = V / torch.sqrt(n2)[:, None]
    return lp


def _selftest():
    from povm_gs.hamiltonians import exact_diag
    from povm_gs.povm import outcome_distribution_exact
    L = 6
    psi = torch.as_tensor(exact_diag(L, (0.3, 0.2, 0.1), (0.1, 0.0, 0.2), return_state=True)["psi"])
    P = outcome_distribution_exact(psi, L).reshape(-1)
    allx = torch.cartesian_prod(*[torch.arange(4)] * L)
    lp = logprob_exact(psi, allx)
    assert abs(float(P.sum()) - 1) < 1e-10
    err = float((lp.exp() - P).abs().max())
    print(f"logprob_exact vs outcome_distribution_exact: max |dp| = {err:.2e}")
    assert err < 1e-12
    g = torch.Generator().manual_seed(0)
    tok, lps = sample_exact(psi, L, 400_000, generator=g)
    idx = (tok * (4 ** torch.arange(L - 1, -1, -1))).sum(1)
    assert float((lps - lp[idx]).abs().max()) < 1e-10
    freq = torch.bincount(idx, minlength=4 ** L).double() / tok.shape[0]
    tv = 0.5 * float((freq - P).abs().sum())
    ideal = torch.bincount(torch.multinomial(P.float(), tok.shape[0], replacement=True, generator=g), minlength=4 ** L)
    tv_ideal = 0.5 * float((ideal.double() / tok.shape[0] - P).abs().sum())
    print(f"sampling: total-variation distance to exact = {tv:.4f}; ideal sampler with as many draws: {tv_ideal:.4f}")
    assert tv < 1.15 * tv_ideal
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        _selftest()
