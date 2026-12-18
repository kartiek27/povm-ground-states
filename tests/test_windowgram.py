"""Exact checks of the window / symmetry buffer estimator (povm_gs/windowgram.py).

All 4^L outcomes are enumerated with exact weights, so
* plain-mode WindowGram maps must reproduce FastGram.gram / CommGram.gram (same estimator, regrouped);
* the window estimator, averaged with the model's own p(x), must equal the exact model expectations
  (unbiasedness, exact identity);
* symmetry averaging must leave the exact ground-state expectations unchanged (Heisenberg and TFIM).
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
from povm_gs.model import build_model  # noqa: E402
from povm_gs.povm import TETRA_VECTORS, outcome_distribution_exact  # noqa: E402
from povm_gs.train import build_problem  # noqa: E402
from povm_gs.windowgram import WindowGram  # noqa: E402

L = 8
DEV = torch.device("cpu")


def _setup(J, h, mode, symmetrize=False):
    cfg = TrainConfig(L=L, J=J, h=h, max_weight=3, max_range=3, w3_range=2, gs_condition=True, gs_range=2)
    prob = build_problem(cfg, DEV)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    with torch.no_grad():  # random but not tiny weights, so the model distribution is far from uniform
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    wg = WindowGram(model, prob, L, J, h, DEV, with_comm=True, cg_max_range=2, W=3, symmetrize=symmetrize, mode=mode)
    tok = torch.tensor(list(itertools.product(range(4), repeat=L)))
    return cfg, prob, model, wg, tok


@pytest.fixture(scope="module")
def heis():
    return _setup((0.3, 0.3, 0.3), (0.0, 0.0, 0.0), "plain")


def test_plain_maps_match_fastgram_and_commgram(heis):
    cfg, prob, model, wg, tok = heis
    with torch.no_grad():
        lp = torch.cat([model.log_prob(tok[i:i + 8192]) for i in range(0, tok.shape[0], 8192)])
    p = torch.softmax(lp.double(), 0).float()
    bloch = 3.0 * (torch.nn.functional.one_hot(tok, 4).float() @ TETRA_VECTORS)
    y = wg.pattern_sums(tok, weights=p)[0]
    y = y / y[-1]
    M = wg.matrices(y, "M")
    M_ref = FastGram(prob["tables"], prob["orbits"]).gram(bloch, chunk=8192, weights=p)
    assert (M - M_ref).abs().max() < 2e-4 * M_ref.abs().max()
    cg = CommGram(prob["pool"], prob["groups"], prob["h_terms"], prob["momenta"], L, DEV, max_range=2)
    C = wg.matrices(y, "C")
    C_ref = cg.gram(bloch, chunk=8192, weights=p)
    assert (C - C_ref).abs().max() < 2e-4 * C_ref.abs().max()


def test_window_estimator_unbiased(heis):
    cfg, prob, model, wg_plain, tok = heis
    wg = WindowGram(model, prob, L, cfg.J, cfg.h, DEV, with_comm=True, cg_max_range=2, W=3, symmetrize=False, mode="window")
    with torch.no_grad():
        lp = torch.cat([model.log_prob(tok[i:i + 8192]) for i in range(0, tok.shape[0], 8192)])
    p = torch.softmax(lp.double(), 0).float()
    y_exact = wg_plain.pattern_sums(tok, weights=p)[0]
    S = wg.states(tok)
    y_win = wg.pattern_sums(tok, S, weights=p)[0]
    assert (y_win - y_exact).abs().max() < 1e-4
    y_loop = wg.pattern_sums(tok, S, weights=p, batched=False)[0]
    assert (y_win - y_loop).abs().max() < 1e-4


@pytest.mark.parametrize("J,h", [((0.3, 0.3, 0.3), (0.0, 0.0, 0.0)), ((0.3, 0.0, 0.0), (0.0, 0.0, 0.3))])
def test_symmetrisation_preserves_ground_state(J, h):
    cfg, prob, model, wg, tok = _setup(J, h, "plain", symmetrize=True)
    psi = np.asarray(exact_diag(L, J, h, return_state=True)["psi"], complex)
    p = outcome_distribution_exact(torch.from_numpy(psi), L).reshape(-1).float()
    y = wg.pattern_sums(tok, weights=p)[0]
    y = y / y[-1]
    ys = wg.symmetrise(y)
    assert len(wg.group) == (120 if J[0] == J[1] == J[2] else 4)
    assert (ys - y).abs().max() < 1e-5
    # and it is a projection that does change a non-symmetric vector
    yr = y + 0.1 * torch.randn_like(y)
    assert (wg.symmetrise(yr) - yr).abs().max() > 1e-3
    assert (wg.symmetrise(wg.symmetrise(yr)) - wg.symmetrise(yr)).abs().max() < 1e-6
