"""Rigorous lower bound on the ground-state energy from the momentum-resolved Gram constraints.

Translation-invariant relaxation (cf. Baumgratz & Plenio, NJP 14, 023027 (2012)):

    E_R = min_y  sum_t h_t y_{Q_t}   s.t.   y_I = 1,   M^(k)(y) >= 0  for all momenta k,

where y_Q are the expectation values of all Pauli strings Q that appear in the
Gram matrices of the weight-2, range-R templates (one variable per
translation class) and M^(k)(y) is linear in y.  Every physical
translation-invariant state is feasible, so E_R <= E_0 per site, and E_R is
non-decreasing in R.  At L = 6, 8 imposing in addition that y comes from a
POVM distribution p(x) >= 0 does not change E_R (scripts/sdp_relaxation.py),
so E_R is also the best energy the POVM-constrained training can reach at
range R in the noise-free limit.

Use: (i) a certified lower bound; (ii) a diagnostic for the training: a
trained energy clearly below E_R means the network violates its own
constraints by more than the sampling tolerance (tau too large); (iii)
correlations of the minimiser show how tight the R-constraints are.

The coefficients of M^(k)(y) are built with one template fixed at its
reference site (translation invariance), so the cost is O(G^2 L K) rather
than O(G^2 L^2 K).

Usage::

    python scripts/sdp_lower_bound.py --L 32 --J 0.3 0.3 0.3 --h 0 0 0 --ranges 1 2 3 --solver SCS
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.config import TrainConfig  # noqa: E402
from povm_gs.hamiltonians import reference_data  # noqa: E402
from povm_gs.train import build_problem  # noqa: E402


def operator_classes(sites_padded, axes_padded, L):
    """Translation class of every operator id (identity -> 0)."""
    s = sites_padded.numpy().astype(np.int64)
    a = axes_padded.numpy().astype(np.int64)
    keys = {}
    cls = np.empty(s.shape[0], dtype=np.int64)
    for i in range(s.shape[0]):
        pairs = [(int(si), int(ai)) for si, ai in zip(s[i], a[i]) if si >= 0]
        if pairs:
            best = None
            for _, (s0, _) in enumerate(pairs):  # canonical form: some support site moved to 0, lexicographically minimal
                cand = tuple(sorted(((si - s0) % L, ai) for si, ai in pairs))
                best = cand if best is None or cand < best else best
        else:
            best = ()
        cls[i] = keys.setdefault(best, len(keys))
    assert cls[0] == 0
    return cls, len(keys)


def build_constraints(L, J, h, R):
    """Sparse linear maps y -> Re/Im of M^(k) (restricted to allowed templates) and the energy vector."""
    cfg = TrainConfig(L=L, J=tuple(J), h=tuple(h), max_range=R)
    prob = build_problem(cfg, torch.device("cpu"))
    t, o = prob["tables"], prob["orbits"]
    cls, nq = operator_classes(t["sites_padded"], t["axes_padded"], L)
    A2 = t["A2_ind"].numpy()
    ph = t["A2_ph"].numpy().astype(np.complex128)
    PH = [p.numpy().astype(np.complex128) for p in o["PH_list"]]  # (K, La)
    idx = [i.numpy() for i in o["idxs_list"]]
    K = len(cfg.momenta)
    G = len(idx)
    allowed = o["allowed"].numpy()
    blocks = []
    for k in range(K):
        keep = np.nonzero(allowed[k])[0]
        g = len(keep)
        pos = {a: i for i, a in enumerate(keep)}
        rows, cols, vals = [], [], []
        for a in keep:
            n0 = 0  # reference element of orbit a; translation invariance gives the other La-1 terms
            La = len(idx[a])
            for b in keep:
                q = cls[A2[idx[a][n0], idx[b]]]  # (Lb,)
                v = La * np.conj(PH[a][k, n0]) * PH[b][k, :] * ph[idx[a][n0], idx[b]]
                rows.append(np.full(len(q), pos[a] * g + pos[b]))
                cols.append(q)
                vals.append(v)
        Mk = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(g * g, nq))
        Mk.sum_duplicates()
        blocks.append((g, Mk))
    hvec = np.zeros(nq)
    np.add.at(hvec, cls[t["h_ind"].numpy()], t["h_val"].numpy().astype(np.float64))
    corr_cls = {key: cls[t[f"{key}_ind"].numpy()[0]] for key in ("xx", "yy", "zz")}
    return dict(blocks=blocks, hvec=hvec, nq=nq, K=K, G=G, corr_cls=corr_cls, cfg=cfg)


def solve(data, solver="SCS", eps=1e-6, verbose=False):
    import cvxpy as cp

    y = cp.Variable(data["nq"])
    cons = [y[0] == 1]
    for g, Mk in data["blocks"]:
        Re = cp.reshape(Mk.real @ y, (g, g), order="C")
        Im = cp.reshape(Mk.imag @ y, (g, g), order="C")
        X = cp.bmat([[Re, -Im], [Im, Re]])
        cons.append(0.5 * (X + X.T) >> 0)
    prob = cp.Problem(cp.Minimize(data["hvec"] @ y), cons)
    t0 = time.time()
    kw = {"eps": eps, "max_iters": 200000} if solver == "SCS" else {}
    prob.solve(solver=solver, verbose=verbose, **kw)
    return float(prob.value), np.asarray(y.value), prob.status, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--J", type=float, nargs=3, default=[0.3, 0.3, 0.3])
    ap.add_argument("--h", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--ranges", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--solver", default="SCS")
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--reference-dir", default="references")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    L = args.L
    ref = reference_data(L, args.J, args.h, args.reference_dir)
    E0 = ref["energy"] / L if ref else float("nan")
    print(f"L={L} J={args.J} h={args.h}  reference E/L = {E0:.6f} ({ref['source'] if ref else 'none'})", flush=True)
    out = {"L": L, "J": args.J, "h": args.h, "E0_per_site": E0, "ranges": []}
    for R in args.ranges:
        if 2 * R > L:
            continue
        t0 = time.time()
        data = build_constraints(L, args.J, args.h, R)
        tb = time.time() - t0
        E, y, status, dt = solve(data, args.solver, args.eps)
        rows = {k: y[c].tolist() for k, c in data["corr_cls"].items()}
        err = float(max(np.max(np.abs(np.array(rows[k][1:]) - np.mean([np.roll(ref[k][i], -i) for i in range(L)], 0)[1:]))
                        for k in rows)) if ref else float("nan")
        rec = {"R": R, "classes": data["nq"], "templates": data["G"], "E_R_per_site": E / L, "dE_per_site": E / L - E0,
               "corr_err_max": err, "status": status, "solve_s": dt, "build_s": tb, "rows": rows}
        out["ranges"].append(rec)
        print(f"R={R}  classes={data['nq']:6d}  E_R/L={E / L:+.6f}  E_R/L - E0/L = {E / L - E0:+.2e}  "
              f"max corr err={err:.3f}  ({status}, build {tb:.0f}s, solve {dt:.0f}s)", flush=True)
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
