"""Model Hamiltonians and reference ("exact") data.

Hamiltonian (periodic chain, Pauli operators, as in the manuscript):

    H = sum_i [ Jx X_i X_{i+1} + Jy Y_i Y_{i+1} + Jz Z_i Z_{i+1} ] + sum_i [ hx X_i + hy Y_i + hz Z_i ].

Reference data, in order of preference (see :func:`reference_data`):

1. ``tfim_exact``     - transverse-field Ising chains (only Jx and hz non-zero) are
                         solved exactly for any even L by Jordan-Wigner fermions;
                         correlators are Pfaffians of the Majorana covariance.
2. ``exact_diag``      - sparse Lanczos for L <= ``ed_max_L`` (default 18).
3. DMRG files          - ``(Jx,Jy,Jz,hx,hy,hz)=(..)_L=..npz`` with keys
                         ``ener_exact, xx_exact, yy_exact, zz_exact``.

Correlation matrices follow the convention of the training code: ``xx[i, j] =
<X_i X_j>`` for i != j and ``xx[i, i] = <X_i>`` (the "X*_0 = I" convention of
Figs. 3, 4, 7).
"""

from __future__ import annotations

import os
from functools import reduce

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


# --------------------------------------------------------------- Hamiltonian

def heisenberg_terms(L: int, J, h) -> list[tuple[float, str]]:
    """List of (coefficient, Pauli string) for H above.  Term order is identical
    to the original ``build_heisenberg_hamiltonian`` (bond terms, then fields;
    each translated over all sites)."""
    templates = []
    for c, op in zip(J, "XYZ"):
        if abs(c) > 1e-6:
            templates.append(([0, 1], [op, op], c))
    for c, op in zip(h, "XYZ"):
        if abs(c) > 1e-6:
            templates.append(([0], [op], c))
    terms = []
    for coords, paulis, coeff in templates:
        chars = ["I"] * L
        for pos, p in zip(coords, paulis):
            chars[pos] = p
        s = "".join(chars)
        for i in range(L):
            terms.append((coeff, s[i:] + s[:i]))
    return terms


def file_tag(J, h, L) -> str:
    return f"(Jx,Jy,Jz,hx,hy,hz)=({J[0]:.2f},{J[1]:.2f},{J[2]:.2f},{h[0]:.2f},{h[1]:.2f},{h[2]:.2f})_L={L}"


# ------------------------------------------------------------- sparse ED

_P = {
    "I": sp.identity(2, format="csr", dtype=np.complex128),
    "X": sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=np.complex128)),
    "Y": sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=np.complex128)),
    "Z": sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=np.complex128)),
}


def pauli_sparse(s: str) -> sp.csr_matrix:
    """Sparse matrix of a Pauli string; qubit 0 is the leftmost kron factor."""
    return reduce(lambda a, b: sp.kron(a, b, format="csr"), (_P[c] for c in s))


def _row0_correlators(apply, L: int, psi: np.ndarray, op: str) -> np.ndarray:
    row = np.zeros(L)
    for r in range(L):
        chars = ["I"] * L
        chars[0] = op
        chars[r] = op
        row[r] = np.real(np.vdot(psi, apply("".join(chars), psi)))
    return row


def _circulant(row: np.ndarray) -> np.ndarray:
    L = row.shape[0]
    return np.stack([np.roll(row, i) for i in range(L)])


def exact_diag(L: int, J, h, *, return_state: bool = False):
    """Ground state of H by sparse Lanczos.  Returns dict(energy, xx, yy, zz[, psi]).

    Correlators are computed for the first row and extended by translation
    invariance (exact for a non-degenerate translation-invariant ground state).
    """
    H = sum(c * pauli_sparse(s) for c, s in heisenberg_terms(L, J, h))
    vals, vecs = eigsh(H, k=2, which="SA", tol=1e-12)
    order = np.argsort(vals)
    E0, psi = float(vals[order[0]]), vecs[:, order[0]]
    gap = float(vals[order[1]] - vals[order[0]])
    apply = lambda s, v: pauli_sparse(s) @ v
    out = {"energy": E0, "gap": gap}
    for op, key in zip("XYZ", ("xx", "yy", "zz")):
        out[key] = _circulant(_row0_correlators(apply, L, psi, op))
    if return_state:
        out["psi"] = psi
    return out


# ------------------------------------------------------ free-fermion TFIM

def _pfaffian(A: np.ndarray) -> complex:
    """Pfaffian of a complex antisymmetric matrix (Parlett-Reid with pivoting)."""
    A = np.array(A, dtype=np.complex128)
    n = A.shape[0]
    if n % 2:
        return 0.0
    pf = 1.0 + 0j
    for k in range(0, n - 1, 2):
        kp = k + 1 + np.abs(A[k + 1:, k]).argmax()
        if kp != k + 1:
            A[[k + 1, kp], :] = A[[kp, k + 1], :]
            A[:, [k + 1, kp]] = A[:, [kp, k + 1]]
            pf *= -1
        if A[k + 1, k] == 0:
            return 0.0
        pf *= A[k, k + 1]
        if k + 2 < n:
            tau = A[k, k + 2:] / A[k, k + 1]
            A[k + 2:, k + 2:] += np.outer(tau, A[k + 2:, k + 1]) - np.outer(A[k + 2:, k + 1], tau)
    return pf


def _majorana_monomial(pauli: str):
    """Write a Pauli string as coeff * gamma_{i1} ... gamma_{in} (i1 < ... < in).

    Jordan-Wigner: a_j = (prod_{l<j} Z_l) X_j, b_j = (prod_{l<j} Z_l) Y_j, so
    Z_j = -i a_j b_j and X_j = S_j a_j, Y_j = S_j b_j with S_j = prod_{l<j}(-i a_l b_l).
    gamma_{2j} = a_j, gamma_{2j+1} = b_j.
    """
    seq: list[int] = []
    coeff = 1.0 + 0j
    for j, c in enumerate(pauli):
        if c == "I":
            continue
        if c == "Z":
            coeff *= -1j
            seq += [2 * j, 2 * j + 1]
        else:
            for l in range(j):
                coeff *= -1j
                seq += [2 * l, 2 * l + 1]
            seq.append(2 * j if c == "X" else 2 * j + 1)
    # bring to sorted order, tracking the sign, and cancel gamma^2 = 1
    arr = list(seq)
    sign = 1
    for i in range(len(arr)):  # bubble sort (lists are short)
        for k in range(len(arr) - 1 - i):
            if arr[k] > arr[k + 1]:
                arr[k], arr[k + 1] = arr[k + 1], arr[k]
                sign = -sign
    out: list[int] = []
    for x in arr:
        if out and out[-1] == x:
            out.pop()
        else:
            out.append(x)
    return coeff * sign, out


def tfim_exact(L: int, Jx: float, hz: float):
    """Exact ground state of H = Jx sum X_i X_{i+1} + hz sum Z_i (PBC, even L).

    The ground state lies in the Z-parity-even sector, where the fermions obey
    antiperiodic boundary conditions; the quadratic Majorana Hamiltonian
    H = (i/4) gamma^T A gamma is diagonalised and the covariance
    <gamma gamma^T> = 1 + sign(iA) gives all correlators by Wick's theorem.
    Verified against :func:`exact_diag` in ``tests/test_references.py``.
    """
    if L % 2:
        raise ValueError("tfim_exact needs even L")
    n = 2 * L
    A = np.zeros((n, n))
    for j in range(L):
        a, b = 2 * j, 2 * j + 1
        A[a, b] += -2 * hz
        A[b, a] += 2 * hz  # hz Z_j = -i hz a_j b_j
        an = 2 * ((j + 1) % L)
        eta = 1.0 if j < L - 1 else -1.0  # antiperiodic closing bond in the even sector
        # Jx X_j X_{j+1} = -i Jx b_j a_{j+1}  (times eta on the closing bond)
        A[b, an] += -2 * Jx * eta
        A[an, b] += 2 * Jx * eta
    iA = 1j * A
    w, U = np.linalg.eigh(iA)
    S = (U * np.sign(w)) @ U.conj().T
    C = np.eye(n) + S  # <gamma_m gamma_n>
    E = float(np.real(0.25 * np.sum(iA * C)))

    def expval(pauli: str) -> float:
        c, idx = _majorana_monomial(pauli)
        if len(idx) == 0:
            return float(np.real(c))
        M = C[np.ix_(idx, idx)].copy()
        M = np.triu(M, 1) - np.triu(M, 1).T
        return float(np.real(c * _pfaffian(M)))

    out = {"energy": E}
    for op, key in zip("XYZ", ("xx", "yy", "zz")):
        row = np.zeros(L)
        for r in range(L):
            chars = ["I"] * L
            chars[0] = op
            chars[r] = op
            row[r] = expval("".join(chars))
        out[key] = _circulant(row)
    return out


# ---------------------------------------------------------------- dispatcher

def reference_data(L: int, J, h, reference_dir: str = ".", ed_max_L: int = 18):
    """Best available reference for (L, J, h).

    Returns dict(energy, xx, yy, zz, source) or None if nothing is available.
    """
    J = tuple(float(x) for x in J)
    h = tuple(float(x) for x in h)
    is_tfim = abs(J[1]) < 1e-12 and abs(J[2]) < 1e-12 and abs(h[0]) < 1e-12 and abs(h[1]) < 1e-12
    if is_tfim and L % 2 == 0:
        d = tfim_exact(L, J[0], h[2])
        d["source"] = "free fermions (exact)"
        return d
    if L <= ed_max_L:
        d = exact_diag(L, J, h)
        d["source"] = "exact diagonalisation"
        return d
    path = os.path.join(reference_dir, file_tag(J, h, L) + ".npz")
    if os.path.isfile(path):
        f = np.load(path)
        return {"energy": float(f["ener_exact"]), "xx": f["xx_exact"], "yy": f["yy_exact"],
                "zz": f["zz_exact"], "source": f"DMRG file {os.path.basename(path)}"}
    return None
