"""How well does the R-constrained relaxation determine correlations?

Solve the translation-invariant relaxation of :mod:`sdp_lower_bound` for E_R,
then restrict to the (near-)optimal face  E <= E_R + delta * L  and minimise /
maximise selected two-point correlators <P_0 P_d> over it.  The interval
[min, max] is the set of correlator values the relaxation cannot distinguish
at (essentially) optimal energy; the exact value and a trained model's value
are compared against it.  A wide interval means the relaxation's own minimiser
carries no reliable correlation information, independent of which optimum the
solver happens to return.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sdp_lower_bound import build_constraints  # noqa: E402
from povm_gs.hamiltonians import reference_data  # noqa: E402


def main():
    import cvxpy as cp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--J", type=float, nargs=3, default=[0.3, 0.3, 0.3])
    ap.add_argument("--h", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--keys", nargs="+", default=["xx"], help="correlator families (xx, yy, zz)")
    ap.add_argument("--dists", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--delta", type=float, default=1e-4, help="energy slack per site above E_R")
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--reference-dir", default="references")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ref = reference_data(a.L, a.J, a.h, a.reference_dir)
    data = build_constraints(a.L, a.J, a.h, a.R)
    y = cp.Variable(data["nq"])
    cons = [y[0] == 1]
    for g, Mk in data["blocks"]:
        Re = cp.reshape(Mk.real @ y, (g, g), order="C")
        Im = cp.reshape(Mk.imag @ y, (g, g), order="C")
        X = cp.bmat([[Re, -Im], [Im, Re]])
        cons.append(0.5 * (X + X.T) >> 0)
    kw = dict(solver="SCS", eps=a.eps, max_iters=200000)
    p0 = cp.Problem(cp.Minimize(data["hvec"] @ y), cons)
    p0.solve(**kw)
    E_R = float(p0.value)
    y_opt = np.asarray(y.value)
    print(f"L={a.L} R={a.R}  E_R/L={E_R / a.L:+.6f}  E0/L={ref['energy'] / a.L:+.6f}  ({p0.status})", flush=True)
    face = cons + [data["hvec"] @ y <= E_R + a.delta * a.L]
    out = {"L": a.L, "J": a.J, "h": a.h, "R": a.R, "delta": a.delta, "E_R_per_site": E_R / a.L,
           "E0_per_site": ref["energy"] / a.L, "correlators": []}
    for key in a.keys:
        exact = np.mean([np.roll(ref[key][i], -i) for i in range(a.L)], 0)
        for d in a.dists:
            c = data["corr_cls"][key][d]
            lo_p = cp.Problem(cp.Minimize(y[c]), face)
            lo_p.solve(**kw)
            lo = float(lo_p.value)
            hi_p = cp.Problem(cp.Maximize(y[c]), face)
            hi_p.solve(**kw)
            hi = float(hi_p.value)
            rec = {"key": key, "d": d, "min": lo, "max": hi, "width": hi - lo, "at_E_R_solution": float(y_opt[c]),
                   "exact": float(exact[d]), "exact_inside": bool(lo - 1e-4 <= exact[d] <= hi + 1e-4),
                   "status": [lo_p.status, hi_p.status]}
            out["correlators"].append(rec)
            print(f"  <{key}>(d={d:2d})  range [{lo:+.4f}, {hi:+.4f}]  width {hi - lo:.4f}  "
                  f"SDP-solution {y_opt[c]:+.4f}  exact {exact[d]:+.4f}", flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
