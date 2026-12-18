"""Reference data: free-fermion TFIM against exact diagonalisation; POVM reconstruction."""

import itertools
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.hamiltonians import exact_diag, tfim_exact  # noqa: E402
from povm_gs.povm import dual_frame, outcome_distribution_exact  # noqa: E402


@pytest.mark.parametrize("L,hz", [(6, 0.3), (8, 0.3), (8, 0.6), (10, 0.1)])
def test_tfim_free_fermions_match_ed(L, hz):
    a = tfim_exact(L, 0.3, hz)
    b = exact_diag(L, (0.3, 0.0, 0.0), (0.0, 0.0, hz))
    assert abs(a["energy"] - b["energy"]) < 1e-10
    for k in ("xx", "yy", "zz"):
        assert np.abs(a[k] - b[k]).max() < 1e-8


def test_povm_reconstruction_is_exact():
    L = 3
    g = torch.Generator().manual_seed(0)
    psi = torch.randn(2 ** L, dtype=torch.complex128, generator=g)
    psi /= psi.norm()
    p = outcome_distribution_exact(psi, L)
    assert abs(float(p.sum()) - 1) < 1e-12 and float(p.min()) >= 0
    F = dual_frame()
    rho = torch.zeros(2 ** L, 2 ** L, dtype=torch.complex128)
    for x in itertools.product(range(4), repeat=L):
        op = F[x[0]]
        for a in x[1:]:
            op = torch.kron(op, F[a])
        rho += p[x] * op
    assert float((rho - torch.outer(psi, psi.conj())).abs().max()) < 1e-12
