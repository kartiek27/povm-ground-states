"""Gram-matrix spectra of exact ground states: where does the tolerance tau come from?

For a small chain (default L = 8) the exact SIC-POVM outcome distribution of
the exact ground state is enumerated.  The script reports

1. the *noise-free* Gram spectra M^(k) and the number of (numerically) exact
   null modes, i.e. operators A with A|psi> = 0;
2. the statistics of the training-time quantities obtained by sampling B
   outcome strings from the exact distribution and splitting them into a
   training and a validation half, exactly as in training: lambda_val, the
   noise scale Q_k (65% quantile of |lambda_tr - lambda_val|) and z = lambda_val / Q_k
   for the lowest ``num_eigs`` modes of every momentum sector.

For an exactly null mode z is pure noise centred near 0, so the spread of z
over the null modes sets how far below zero a *physical* state's Rayleigh
quotients typically fall, i.e. the tolerance tau needed to avoid penalising
the true ground state.  The script prints quantiles of -z over all modes and
over the exactly null ones (``tau_q95`` is the proposed recipe).

Usage::

    python scripts/tau_groundtruth.py --L 8 --J 0.3 0.3 0.3 --h 0 0 0 --B 128000 --reps 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.config import TrainConfig  # noqa: E402
from povm_gs.estimators import _block_products, compute_exps_trainval  # noqa: E402
from povm_gs.gram import gram_allk, lowest_eigenpairs  # noqa: E402
from povm_gs.hamiltonians import exact_diag  # noqa: E402
from povm_gs.povm import TETRA_VECTORS_64, outcome_distribution_exact  # noqa: E402
from povm_gs.train import build_problem  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--J", type=float, nargs=3, default=[0.3, 0.3, 0.3])
    ap.add_argument("--h", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--B", type=int, default=128_000, help="samples per estimate (training buffer size)")
    ap.add_argument("--reps", type=int, default=20, help="independent buffers")
    ap.add_argument("--num-eigs", type=int, default=20)
    ap.add_argument("--null-tol", type=float, default=1e-5)
    ap.add_argument("--out", default="tau_groundtruth.json")
    args = ap.parse_args()
    L = args.L

    cfg = TrainConfig(L=L, J=tuple(args.J), h=tuple(args.h), max_range=args.R)
    prob = build_problem(cfg, torch.device("cpu"))
    t, o = prob["tables"], prob["orbits"]
    oargs = (o["idxs_list"], o["PH_list"], o["Icat"], o["group_id"], o["PHcat"])
    ne = min(args.num_eigs, len(prob["groups"]))

    ed = exact_diag(L, args.J, args.h, return_state=True)
    p = outcome_distribution_exact(torch.from_numpy(ed["psi"]), L).reshape(-1).double().clamp(min=0.0)
    p = p / p.sum()
    # digits of outcome index (qubit 0 = most significant, matching outcome_distribution_exact)
    n = 4 ** L
    idx = torch.arange(n)
    digits = torch.stack([(idx // 4 ** (L - 1 - j)) % 4 for j in range(L)], dim=1)
    vecs = (3.0 * TETRA_VECTORS_64).to(torch.float32)

    # ---- noise-free expectation values: <P> = sum_x p(x) P(x)
    ex = torch.zeros(t["sites_padded"].shape[0], dtype=torch.float64)
    offs = t["offsets"]
    ex[0] = 1.0
    for w in range(1, offs.shape[0]):
        s, e_ = int(offs[w, 0]), int(offs[w, 1])
        for op0 in range(s, e_, 4000):
            op1 = min(e_, op0 + 4000)
            si, ax = t["sites_padded"][op0:op1, :w].long(), t["axes_padded"][op0:op1, :w].long()
            acc = torch.zeros(op1 - op0, dtype=torch.float64)
            for b0 in range(0, n, 8192):
                acc += p[b0:b0 + 8192] @ _block_products(vecs.double()[digits[b0:b0 + 8192]], si, ax)
            ex[op0:op1] = acc
    E_check = float((t["h_val"].double() * ex[t["h_ind"]]).sum()) / L
    C_exact = gram_allk((ex[t["A2_ind"]] * t["A2_ph"].to(torch.complex128)).to(torch.complex64), *oargs)
    W_ex, _ = lowest_eigenpairs(C_exact, o["allowed"], len(prob["groups"]))
    W_ex = W_ex.double()
    n_null = int((W_ex.abs() < args.null_tol).sum())
    n_small = int((W_ex < 1e-2).sum())
    print(f"L={L} J={args.J} h={args.h} R={args.R}: E/L exact {ed['energy'] / L:.6f}, from POVM {E_check:.6f}; "
          f"gap {ed['gap']:.4f}", flush=True)
    print(f"  exact Gram: {n_null} null modes (|lambda| < {args.null_tol}), {n_small} modes < 1e-2, "
          f"of {int(torch.isfinite(W_ex).sum())}; lowest per k: {np.round(W_ex[:, 0].numpy(), 5).tolist()}", flush=True)

    # ---- sampled statistics, as in training
    g = torch.Generator().manual_seed(0)
    zs, zs_null, Qs = [], [], []
    for r in range(args.reps):
        x = torch.multinomial(p.float(), args.B, replacement=True, generator=g)
        bl = vecs[digits[x]]
        # random translation (as in training)
        sh = torch.randint(0, L, (args.B,), generator=g)
        bl = torch.gather(bl, 1, ((torch.arange(L)[None] - sh[:, None]) % L)[..., None].expand(-1, -1, 3))
        etr, eva = compute_exps_trainval(bl, t["sites_padded"], t["axes_padded"], t["offsets"], args.B // 2)
        Ctr = gram_allk(etr[t["A2_ind"]] * t["A2_ph"], *oargs)
        Cva = gram_allk(eva[t["A2_ind"]] * t["A2_ph"], *oargs)
        W, V = lowest_eigenpairs(Ctr, o["allowed"], ne)
        lv = torch.einsum("lgk,lgh,lhk->lk", V.conj(), Cva, V).real
        Q = torch.nanquantile((lv - W).abs(), 0.65, dim=1)
        z = lv / Q[:, None]
        # which sampled modes correspond to exact null modes: overlap with the exact null space
        Vn = []
        for k in range(C_exact.shape[0]):
            keep = o["allowed"][k].nonzero().view(-1)
            w_, v_ = torch.linalg.eigh(C_exact[k][keep][:, keep].to(torch.complex128))
            null = v_[:, w_.abs() < args.null_tol]
            vk = V[k][keep].to(torch.complex128)
            ov = (null.conj().T @ vk).abs().pow(2).sum(0) if null.shape[1] else torch.zeros(vk.shape[1])
            Vn.append(ov > 0.5)
        is_null = torch.stack(Vn)
        zs.append(z.reshape(-1))
        zs_null.append(z[is_null])
        Qs.append(Q)
    z_all = torch.cat(zs).numpy()
    z_null = torch.cat(zs_null).numpy() if sum(len(a) for a in zs_null) else np.array([])
    q = lambda a, qq: float(np.quantile(a, qq)) if len(a) else float("nan")
    res = {
        "L": L, "J": args.J, "h": args.h, "R": args.R, "B": args.B, "gap": ed["gap"],
        "E_exact_per_site": ed["energy"] / L, "n_null_exact": n_null, "n_small_exact": n_small,
        "lowest_exact_per_k": W_ex[:, 0].tolist(),
        "z_all_quantiles": {s: q(z_all, v) for s, v in (("q01", 0.01), ("q05", 0.05), ("q50", 0.5), ("q95", 0.95))},
        "z_null_quantiles": {s: q(z_null, v) for s, v in (("q01", 0.01), ("q05", 0.05), ("q50", 0.5), ("q95", 0.95))},
        "n_null_sampled_per_rep": len(z_null) / args.reps,
        "tau_q95": q(np.abs(z_null), 0.95) if len(z_null) else q(-z_all, 0.95),
        "z_all": z_all.tolist(), "z_null": z_null.tolist(),
    }
    # Penalty weight that the *exact* ground state would receive, sum_modes f(z), per buffer,
    # as a function of tau (s = 1).  Recipe: smallest tau with total weight <= 1 (and <= 0.1).
    taus = np.round(np.arange(0.0, 8.01, 0.25), 2)
    reps = args.reps
    pen = [float(np.sum(1.0 / (1.0 + np.exp(z_all + tau))) / reps) for tau in taus]
    res["penalty_vs_tau"] = {"tau": taus.tolist(), "sum_f": pen}
    res["tau_star_1"] = float(next((tt for tt, pp in zip(taus, pen) if pp <= 1.0), np.nan))
    res["tau_star_0p1"] = float(next((tt for tt, pp in zip(taus, pen) if pp <= 0.1), np.nan))
    res["n_modes_z_below_1"] = float(np.sum(z_all < 1.0) / reps)
    print(f"  exact-state penalty sum_f: tau=1 -> {pen[4]:.2f}, tau=2 -> {pen[8]:.2f}, tau=4 -> {pen[16]:.3f};  "
          f"tau* (sum_f<=1) = {res['tau_star_1']}, tau* (sum_f<=0.1) = {res['tau_star_0p1']};  "
          f"modes with z<1 per buffer: {res['n_modes_z_below_1']:.1f}", flush=True)
    print(f"  sampled (B={args.B}, {args.reps} reps): null modes among lowest {ne}/k: {res['n_null_sampled_per_rep']:.1f}; "
          f"z(null) q05/q50/q95 = {res['z_null_quantiles']['q05']:+.2f}/{res['z_null_quantiles']['q50']:+.2f}/"
          f"{res['z_null_quantiles']['q95']:+.2f}; z(all) q01/q05 = {res['z_all_quantiles']['q01']:+.2f}/"
          f"{res['z_all_quantiles']['q05']:+.2f};  proposed tau = q95|z_null| = {res['tau_q95']:.2f}", flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
