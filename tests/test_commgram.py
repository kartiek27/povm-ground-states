"""Weight-3 Gram matrices and the ground-state condition, checked exactly against ED at L = 8.

All 4^L POVM outcomes are enumerated with their exact probabilities p(x), so the
estimators must reproduce <psi| A_a(k)^dag A_b(k) |psi> and
<psi| A_a(k)^dag [H, A_b(k)] |psi> to float32 accuracy, computed here directly
on the state vector.
"""

import itertools
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.commgram import CommGram  # noqa: E402
from povm_gs.config import TrainConfig  # noqa: E402
from povm_gs.fastgram import FastGram  # noqa: E402
from povm_gs.hamiltonians import exact_diag  # noqa: E402
from povm_gs.povm import TETRA_VECTORS, outcome_distribution_exact  # noqa: E402
from povm_gs.train import build_problem  # noqa: E402

_P = {"X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0 + 0j, -1.0])}


def apply_string(psi, s, L):
    """P|psi> for a Pauli string s (site 0 = leftmost tensor factor)."""
    v = psi.reshape([2] * L)
    for i, c in enumerate(s):
        if c != "I":
            v = np.moveaxis(np.tensordot(_P[c], v, axes=([1], [i])), 0, i)
    return v.reshape(-1)


def momentum_states(psi, pool, idxs_list, PH_list, L):
    """|A_a(k) psi> for every template a and momentum k: array (K, G, 2^L)."""
    K = PH_list[0].shape[0]
    out = np.zeros((K, len(idxs_list), 2 ** L), complex)
    for a, (idxs, ph) in enumerate(zip(idxs_list, PH_list)):
        ph = ph.cpu().numpy()
        for j, n in enumerate(idxs.tolist()):
            out[:, a] += ph[:, j, None] * apply_string(psi, pool[n], L)[None, :]
    return out


@pytest.fixture(scope="module", params=[((0.3, 0.3, 0.3), (0.0, 0.0, 0.0)), ((0.3, 0.2, 0.1), (0.1, 0.0, 0.2))])
def setup(request):
    J, h = request.param
    L = 8
    cfg = TrainConfig(L=L, J=J, h=h, max_weight=3, max_range=2, w3_range=2)
    prob = build_problem(cfg, torch.device("cpu"))
    psi = np.asarray(exact_diag(L, J, h, return_state=True)["psi"], complex)
    p = outcome_distribution_exact(torch.from_numpy(psi), L).reshape(-1)
    tok = torch.tensor(list(itertools.product(range(4), repeat=L)))
    bloch = 3.0 * (torch.nn.functional.one_hot(tok, 4).float() @ TETRA_VECTORS)
    Hpsi = sum(c * apply_string(psi, s, L) for c, s in prob["h_terms"])
    return dict(L=L, cfg=cfg, prob=prob, psi=psi, Hpsi=Hpsi, p=p.float(), bloch=bloch)


def test_energy_convention(setup):
    E = np.vdot(setup["psi"], setup["Hpsi"]).real
    J, h = setup["cfg"].J, setup["cfg"].h
    assert abs(E - exact_diag(setup["L"], J, h)["energy"]) < 1e-8


def test_weight3_gram_exact(setup):
    prob, L = setup["prob"], setup["L"]
    o = prob["orbits"]
    assert len(prob["groups"]) == 48
    A = momentum_states(setup["psi"], prob["pool"], o["idxs_list"], o["PH_list"], L)
    M_ref = np.einsum("kai,kbi->kab", A.conj(), A)
    M = FastGram(prob["tables"], o).gram(setup["bloch"], chunk=8192, weights=setup["p"]).numpy()
    assert np.abs(M - M_ref).max() < 2e-4 * np.abs(M_ref).max()
    assert min(np.linalg.eigvalsh(M[k]).min() for k in range(L)) > -1e-4


def test_commutator_gram_exact(setup):
    prob, L = setup["prob"], setup["L"]
    cg = CommGram(prob["pool"], prob["groups"], prob["h_terms"], prob["momenta"], L, torch.device("cpu"))
    assert cg.G == 21
    sub = [g for g in prob["groups"] if not isinstance(g["key"][0], tuple)]
    from povm_gs.paulis import prepare_orbit_cache
    idxs_list, PH_list, *_ = prepare_orbit_cache(sub, prob["momenta"], L)
    A = momentum_states(setup["psi"], prob["pool"], idxs_list, PH_list, L)
    # [H, A_b] psi = H A_b psi - A_b H psi
    HA = np.zeros_like(A)
    AH = momentum_states(setup["Hpsi"], prob["pool"], idxs_list, PH_list, L)
    Hdense_apply = lambda v: sum(c * apply_string(v, s, L) for c, s in prob["h_terms"])  # noqa: E731
    for k in range(A.shape[0]):
        for b in range(A.shape[1]):
            HA[k, b] = Hdense_apply(A[k, b])
    C_ref = np.einsum("kai,kbi->kab", A.conj(), HA - AH)
    C = cg.gram(setup["bloch"], chunk=8192, weights=setup["p"], hermitian=False).numpy()
    scale = np.abs(C_ref).max()
    assert np.abs(C - C_ref).max() < 2e-4 * scale
    assert np.abs(C_ref - C_ref.conj().transpose(0, 2, 1)).max() < 1e-8 * max(scale, 1)  # Hermitian for an eigenstate
    assert min(np.linalg.eigvalsh(0.5 * (C[k] + C[k].conj().T)).min() for k in range(L)) > -1e-4 * scale


def test_commutator_functional_matches_gram(setup):
    prob, L = setup["prob"], setup["L"]
    cg = CommGram(prob["pool"], prob["groups"], prob["h_terms"], prob["momenta"], L, torch.device("cpu"))
    g = torch.Generator().manual_seed(0)
    bl = setup["bloch"][torch.randint(0, setup["bloch"].shape[0], (3000,), generator=g)]
    C = cg.gram(bl)
    V = torch.randn(L, cg.G, 3, dtype=torch.complex64, generator=g)
    f = torch.rand(L, 3, generator=g)
    Bk = FastGram.weights_from_eigs(V, f)
    S_ref = float(torch.einsum("kab,kab->", Bk, C).real)
    S = float(cg.functional(bl, Bk))
    assert abs(S - S_ref) < 1e-3 * max(1.0, abs(S_ref))
    s_ps = cg.functional(bl, Bk, per_sample=True)
    assert abs(float(s_ps.mean()) - S_ref) < 1e-3 * max(1.0, abs(S_ref))
    gr = cg.functional_grad(bl, Bk)
    leaf = bl.clone().requires_grad_(True)
    (g_ref,) = torch.autograd.grad(cg.functional(leaf, Bk), leaf)
    assert float((gr - g_ref).abs().max() / g_ref.abs().max()) < 1e-5
