"""Gradient estimators against the exact gradient (exhaustive enumeration at small L)."""

import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.config import TrainConfig  # noqa: E402
from povm_gs.estimators import leave_one_out_baseline, per_sample_costs, st_bloch_gradients  # noqa: E402
from povm_gs.model import SICAutoregressiveGenerator  # noqa: E402
from povm_gs.povm import outcomes_to_bloch  # noqa: E402
from povm_gs.train import build_problem  # noqa: E402

L = 4


def _setup(seed=0):
    cfg = TrainConfig(L=L, J=(0.3, 0.3, 0.3), h=(0.0, 0.0, 0.3), max_range=1)
    prob = build_problem(cfg, torch.device("cpu"))
    torch.manual_seed(seed)
    model = SICAutoregressiveGenerator(L=L, d_model=16, n_layers=1, pos_encoding="parity")
    t = prob["tables"]
    w = torch.randn(t["sites_padded"].shape[0], dtype=torch.complex64) * 0.05
    return model, t, w


def _exact(model, t, w):
    allx = torch.tensor(list(itertools.product(range(4), repeat=L)))
    bloch = outcomes_to_bloch(torch.nn.functional.one_hot(allx, 4).double())
    s, e = per_sample_costs(bloch, w, t["h_ind"], t["h_val"], t["sites_padded"], t["axes_padded"], t["offsets"])
    p = model.log_prob(allx).exp()
    loss = (p.double() * (e + s)).sum()
    g = torch.autograd.grad(loss, list(model.parameters()))
    return torch.cat([x.reshape(-1) for x in g]), float(loss)


def test_per_sample_costs_average_to_batch_means():
    model, t, w = _setup()
    with torch.no_grad():
        oh, _ = model.sample(5000, "cpu")
    bloch = outcomes_to_bloch(oh)
    s, e = per_sample_costs(bloch, w, t["h_ind"], t["h_val"], t["sites_padded"], t["axes_padded"], t["offsets"])
    _, _, S, E = st_bloch_gradients(bloch, w, t["h_ind"], t["h_val"], t["sites_padded"], t["axes_padded"], t["offsets"])
    assert abs(float(s.mean()) - float(S)) < 1e-4
    assert abs(float(e.mean()) - float(E)) < 1e-4


def test_score_function_gradient_is_unbiased():
    model, t, w = _setup()
    g_exact, _ = _exact(model, t, w)
    params = list(model.parameters())
    reps, B = 40, 4000
    acc = torch.zeros_like(g_exact)
    torch.manual_seed(1)
    for _ in range(reps):
        with torch.no_grad():
            oh, tok = model.sample(B, "cpu")
            s, e = per_sample_costs(outcomes_to_bloch(oh), w, t["h_ind"], t["h_val"], t["sites_padded"], t["axes_padded"], t["offsets"])
            c = e + s
            a = (c - leave_one_out_baseline(c)).float()
        g = torch.autograd.grad((a * model.log_prob(tok)).mean(), params)
        acc += torch.cat([x.reshape(-1) for x in g]) / reps
    rel = float((acc - g_exact).norm() / g_exact.norm())
    cos = float(acc @ g_exact / (acc.norm() * g_exact.norm()))
    print(f"score estimator: relative error {rel:.3f}, cosine {cos:.4f}")
    assert cos > 0.97 and rel < 0.25


def test_straight_through_gradient_is_biased_but_correlated():
    """Documents the bias of the paper's estimator: correlated with, but not equal to, the exact gradient."""
    model, t, w = _setup()
    g_exact, _ = _exact(model, t, w)
    params = list(model.parameters())
    reps, B = 40, 4000
    acc = torch.zeros_like(g_exact)
    torch.manual_seed(1)
    for _ in range(reps):
        oh, _ = model.sample(B, "cpu", T=0.5, straight_through=True)
        bloch = outcomes_to_bloch(oh)
        gS, gE, _, _ = st_bloch_gradients(bloch, w, t["h_ind"], t["h_val"], t["sites_padded"], t["axes_padded"], t["offsets"])
        g = torch.autograd.grad(bloch, params, grad_outputs=gS + gE)
        acc += torch.cat([x.reshape(-1) for x in g]) / reps
    rel = float((acc - g_exact).norm() / g_exact.norm())
    cos = float(acc @ g_exact / (acc.norm() * g_exact.norm()))
    print(f"straight-through estimator (T=0.5): relative error {rel:.3f}, cosine {cos:.4f}")
    assert cos > 0.0
