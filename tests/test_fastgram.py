"""The momentum-space Gram estimator must equal the direct estimator exactly (up to float32 rounding)."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.config import TrainConfig  # noqa: E402
from povm_gs.estimators import compute_exps_trainval, per_sample_costs, st_bloch_gradients  # noqa: E402
from povm_gs.fastgram import FastGram  # noqa: E402
from povm_gs.gram import gram_allk, lowest_eigenpairs, psd_weights  # noqa: E402
from povm_gs.paulis import expand_momentum_alphas_allk_cached  # noqa: E402
from povm_gs.povm import TETRA_VECTORS  # noqa: E402
from povm_gs.train import build_problem  # noqa: E402


def _bloch(B, L, seed):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randint(0, 4, (B, L), generator=g)
    return 3.0 * (torch.nn.functional.one_hot(tok, 4).float() @ TETRA_VECTORS)


@pytest.mark.parametrize("L,R", [(8, 1), (8, 2), (8, 4), (16, 2), (32, 3)])
def test_gram_equals_direct(L, R):
    cfg = TrainConfig(L=L, J=(0.3, 0.2, 0.1), h=(0.1, 0.0, 0.2), max_range=R)
    p = build_problem(cfg, torch.device("cpu"))
    t, o = p["tables"], p["orbits"]
    bloch = _bloch(3000, L, 0)
    ex = compute_exps_trainval(bloch, t["sites_padded"], t["axes_padded"], t["offsets"])
    C_direct = gram_allk(ex[t["A2_ind"]] * t["A2_ph"], o["idxs_list"], o["PH_list"], o["Icat"], o["group_id"], o["PHcat"])
    fg = FastGram(t, o)
    C_fast = fg.gram(bloch, chunk=1000)
    scale = C_direct.abs().max()
    assert float((C_fast - C_direct).abs().max() / scale) < 2e-5


@pytest.mark.parametrize("L,R", [(8, 2), (16, 2)])
def test_psd_functional_and_gradient_equal_operator_weights(L, R):
    cfg = TrainConfig(L=L, J=(0.3, 0.3, 0.3), max_range=R)
    p = build_problem(cfg, torch.device("cpu"))
    t, o = p["tables"], p["orbits"]
    fg = FastGram(t, o)
    bloch = _bloch(2000, L, 1)
    ex = compute_exps_trainval(_bloch(4000, L, 2), t["sites_padded"], t["axes_padded"], t["offsets"])
    C = gram_allk(ex[t["A2_ind"]] * t["A2_ph"], o["idxs_list"], o["PH_list"], o["Icat"], o["group_id"], o["PHcat"])
    ne = 6
    W, V = lowest_eigenpairs(C, o["allowed"], ne)
    f = torch.rand(V.shape[0], ne)
    M = len(p["pool"])
    alphas = expand_momentum_alphas_allk_cached(V, M, o["Icat"], o["group_id"], o["PHcat"]).permute(1, 0, 2).reshape(M, -1)
    w = psd_weights(t["A2_ind"], t["A2_ph"], alphas * f.reshape(-1).sqrt(), t["sites_padded"].shape[0])
    gS, _, S_ref, _ = st_bloch_gradients(bloch, w, t["h_ind"], t["h_val"], t["sites_padded"], t["axes_padded"], t["offsets"])
    Bk = FastGram.weights_from_eigs(V, f)
    leaf = bloch.clone().requires_grad_(True)
    S = fg.psd_functional(leaf, Bk)
    (g,) = torch.autograd.grad(S, leaf)
    assert abs(float(S) - float(S_ref)) < 1e-3 * max(1.0, abs(float(S_ref)))
    assert float((g - gS).abs().max() / gS.abs().max()) < 1e-3
    g_chunked = fg.psd_functional_grad(bloch, Bk)
    assert float((g_chunked - g).abs().max() / g.abs().max()) < 1e-5
    s_ps, _ = per_sample_costs(bloch, w, t["h_ind"], t["h_val"], t["sites_padded"], t["axes_padded"], t["offsets"])
    s_fast = fg.psd_functional(bloch, Bk, per_sample=True)
    assert float((s_fast.double() - s_ps).abs().max() / s_ps.abs().max()) < 1e-3

