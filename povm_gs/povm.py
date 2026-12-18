"""Tetrahedral SIC-POVM on a qubit (manuscript Sec. II A).

Effects    E_a = (I + n_a . sigma) / 4,           a = 0..3
Dual frame F_a = (I + 3 n_a . sigma) / 2,         rho_hat = sum_a p_a F_a

For an outcome string x the single-sample (unbiased) estimator of a Pauli
string P = prod_{j in supp P} sigma^{alpha_j}_j is

    P(x) = Tr[F_x P] = prod_{j in supp P} 3 (n_{x_j})_{alpha_j},            (Eq. 25)

i.e. the product of components of the "Bloch vectors" b_j = 3 n_{x_j}.  All
expectation values in the code are averages of such products.
"""

from __future__ import annotations

import math

import torch

#: Unit vectors of the regular tetrahedron, Eq. (7) of the manuscript.
TETRA_VECTORS_64 = torch.tensor(
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
    dtype=torch.float64,
) / math.sqrt(3.0)
#: float32 copy used by the (GPU) training code; identical to the old ``Config.TETRA_VECTORS``.
TETRA_VECTORS = TETRA_VECTORS_64.to(torch.float32)

NUM_OUTCOMES = 4

_PAULI = {
    "I": torch.eye(2, dtype=torch.complex128),
    "X": torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128),
    "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128),
    "Z": torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128),
}


def outcomes_to_bloch(onehot: torch.Tensor, vecs: torch.Tensor | None = None) -> torch.Tensor:
    """Map (soft) one-hot outcomes ``(B, L, 4)`` to estimator Bloch vectors ``(B, L, 3)``.

    For hard one-hots this returns ``3 n_{x_j}``; for the straight-through
    estimator gradients flow through the soft part of ``onehot``.
    """
    if vecs is None:
        vecs = TETRA_VECTORS
    return 3.0 * (onehot @ vecs.to(onehot.device, onehot.dtype))


def effects(vecs: torch.Tensor | None = None) -> torch.Tensor:
    """POVM effects E_a as a ``(4, 2, 2)`` complex tensor."""
    if vecs is None:
        vecs = TETRA_VECTORS_64
    sig = torch.stack([_PAULI["X"], _PAULI["Y"], _PAULI["Z"]])
    return (_PAULI["I"][None] + torch.einsum("ka,aij->kij", vecs.to(torch.complex128), sig)) / vecs.shape[0]


def dual_frame(vecs: torch.Tensor | None = None) -> torch.Tensor:
    """Dual operators F_a = (I + 3 n_a.sigma)/2 as a ``(4, 2, 2)`` complex tensor (Eq. 8)."""
    if vecs is None:
        vecs = TETRA_VECTORS_64
    sig = torch.stack([_PAULI["X"], _PAULI["Y"], _PAULI["Z"]])
    return 0.5 * (_PAULI["I"][None] + 3.0 * torch.einsum("ka,aij->kij", vecs.to(torch.complex128), sig))


def outcome_distribution_exact(psi: torch.Tensor, L: int) -> torch.Tensor:
    """Exact p(x) = <psi| (E_{x_1} (x) ... (x) E_{x_L}) |psi>, returned with shape ``(4,)*L``.

    Implemented as a sequential contraction: the reduced operator
    rho = |psi><psi| is contracted site by site with the effects,
    p(x) = Tr[rho  prod_j E_{x_j}] = sum rho_{s s'} prod_j (E_{x_j})_{s'_j s_j}.
    Memory ~ 4^L, intended for L <= 10.
    """
    E = effects()  # (4, 2, 2): E[a, s', s]
    v = psi.to(torch.complex128).reshape([2] * L)
    rho = torch.outer(v.reshape(-1), v.conj().reshape(-1))  # (2^L, 2^L)
    rho = rho.reshape([2] * L + [2] * L)  # ket indices s_0..s_{L-1}, bra indices s'_0..s'_{L-1}
    # contract site j: sum_{s_j, s'_j} rho[..s_j..; ..s'_j..] E[a, s'_j, s_j]
    out = rho
    for j in range(L):
        # current layout: (a_0..a_{j-1}, s_j..s_{L-1}, s'_j..s'_{L-1})
        nk = L - j
        ket_axis = j
        bra_axis = j + nk
        out = torch.tensordot(out, E, dims=([ket_axis, bra_axis], [2, 1]))  # appends a_j at the end
        out = torch.movedim(out, -1, j)
    p = out.real
    return p
