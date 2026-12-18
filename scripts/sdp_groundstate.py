"""Correlator SDP with the ground-state condition <O^dag [H, O]> >= 0.

A shadow-free relaxation over the expectation values y_P of translation-
invariant Pauli strings P (one real variable per translation class, y_I = 1)
of a periodic chain of length L with

    H = sum_i [ Jx X_i X_{i+1} + Jy Y_i Y_{i+1} + Jz Z_i Z_{i+1} + hx X_i + hy Y_i + hz Z_i ].

Operator basis: the identity and the weight <= 2, range <= R templates a used in
training (X, Y, Z at site 0; P_0 Q_d for d = 1..R), combined into momentum
operators A_{a,k} = sum_j e^{ikj} a_j.  Two families of constraints:

* positivity (as in sdp_lower_bound.py):
      M^(k)_ab = (1/L) <A_a^dag A_b> = sum_r e^{ikr} <a_0 b_r>              >= 0
* ground-state condition (``--gs``):  for the ground state, <O^dag (H - E0) O> >= 0
  for every O, and <O^dag [H, O]> = <O^dag (H - E0) O>, so
      C^(k)_ab = (1/L) <A_a^dag [H, A_b]> = sum_r e^{ikr} <a_0 [H, b_r]>    >= 0,
  with C Hermitian.  E0 does not appear.  With the identity in the basis
  (k = 0), C >= 0 also enforces stationarity <[H, b]> = 0 for every template b.

Every translation-invariant ground state is feasible, so the minimum energy E_R
(resp. E_R^gs with --gs) is a rigorous lower bound on E0 per site.  For selected
correlators <X_0 X_d> the script also returns the range of values allowed on
the near-optimal face E <= E_min + delta * L.

``--check-exact`` evaluates every constraint on the exact-diagonalisation
ground state (L <= 16) as a test of the construction.

Usage::

    python scripts/sdp_groundstate.py --L 16 --R 2 --gs --check-exact --dists 1 2 4 8
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from povm_gs.hamiltonians import exact_diag, reference_data  # noqa: E402

# ------------------------------------------------------------ Pauli algebra
# A Pauli string is a sorted tuple of (site, axis) with axis 1, 2, 3 = X, Y, Z.
# Single-site products: s_a s_b = delta_ab + i eps_abc s_c.
_MUL = {}
for _a in (1, 2, 3):
    for _b in (1, 2, 3):
        if _a == _b:
            _MUL[_a, _b] = (1, 0)
        else:
            _c = 6 - _a - _b
            _MUL[_a, _b] = (1j if (_a, _b, _c) in ((1, 2, 3), (2, 3, 1), (3, 1, 2)) else -1j, _c)


def pmul(p, q, L):
    """Product of Pauli strings p q -> (phase, string), sites mod L."""
    d = {}
    for s, a in p:
        d[s % L] = a
    phase = 1
    for s, b in q:
        s %= L
        if s in d:
            ph, c = _MUL[d[s], b]
            phase *= ph
            if c:
                d[s] = c
            else:
                del d[s]
        else:
            d[s] = b
    return phase, tuple(sorted(d.items()))


def anticommute(p, q, L):
    dp = {s % L: a for s, a in p}
    return sum(1 for s, b in q if (s % L) in dp and dp[s % L] != b) % 2 == 1


def shift(p, r, L):
    return tuple(sorted(((s + r) % L, a) for s, a in p))


class Classes:
    """Translation classes of Pauli strings -> variable index (identity = 0)."""

    def __init__(self, L):
        self.L, self.idx, self.reps = L, {(): 0}, [()]

    def __call__(self, p):
        if not p:
            return 0
        key = min(tuple(sorted(((s - s0) % self.L, a) for s, a in p)) for s0, _ in p)
        i = self.idx.get(key)
        if i is None:
            i = self.idx[key] = len(self.reps)
            self.reps.append(key)
        return i


def templates(R, w=2, w3_span=None):
    """Pauli strings of weight 1..w whose leftmost site is 0 and whose span is <= R
    (w = 2: the training templates X_0, P_0 Q_d with d <= R).  Strings of weight >= 3
    are restricted to span <= w3_span if given (w3_span = 2: contiguous triples only)."""
    t = []
    for k in range(1, w + 1):
        span = R if (k < 3 or w3_span is None) else w3_span
        for rest in itertools.combinations(range(1, span + 1), k - 1):
            sites = (0,) + rest
            t += [tuple(zip(sites, ax)) for ax in itertools.product((1, 2, 3), repeat=k)]
    return t


def ham_terms(L, J, h):
    """Translation-invariant terms of H as (coefficient, string at site 0..)."""
    out = [(c, ((0, a), (1, a))) for c, a in zip(J, (1, 2, 3)) if abs(c) > 0]
    out += [(c, ((0, a),)) for c, a in zip(h, (1, 2, 3)) if abs(c) > 0]
    return out


# ------------------------------------------------------------ constraint maps

def _blocks(L, G, nq, rows, rs, cls_, vals, extra):
    """Momentum blocks k = 2 pi m / L as sparse maps y -> vec(block); identity row/col at k = 0."""
    rows, rs, cls_, vals = np.asarray(rows), np.asarray(rs), np.asarray(cls_), np.asarray(vals, dtype=complex)
    out = []
    for m in range(L):
        v = vals * np.exp(2j * np.pi * m / L * rs)
        g, rr, cc = G, rows, cls_
        if m == 0:  # (G+1)x(G+1) with the identity as index G
            rr = (rows // G) * (G + 1) + rows % G
            rr, cc, v = np.concatenate([rr, extra[0]]), np.concatenate([cc, extra[1]]), np.concatenate([v, extra[2]])
            g = G + 1
        Mk = sp.csr_matrix((v, (rr, cc)), shape=(g * g, nq))
        Mk.sum_duplicates()
        out.append((g, Mk))
    return out


def build(L, J, h, R, gs, m_weight=2, m_range=None, w3_span=None):
    """Constraint maps.  M uses templates(m_range, m_weight); C uses the training
    templates(R, 2).  With m_weight = 3, m_range = R + 1 every Pauli string that
    occurs in C also occurs in M, so C does not introduce unconstrained moments."""
    cl = Classes(L)
    TM = templates(m_range or R, m_weight, w3_span)
    TC = templates(R, 2)
    H = ham_terms(L, J, h)
    sq = np.sqrt(L)
    # ---- M^(k)_ab = sum_r e^{ikr} <a_0 b_r>
    GM = len(TM)
    rM, sM, cM, vM = [], [], [], []
    for ia, a in enumerate(TM):
        for ib, b in enumerate(TM):
            for r in range(L):
                ph, q = pmul(a, shift(b, r, L), L)
                rM.append(ia * GM + ib); sM.append(r); cM.append(cl(q)); vM.append(ph)
    g1 = GM + 1
    er, ec, ev = [GM * g1 + GM], [0], [1.0]  # M_II = 1, M_Ib = M_bI = sqrt(L) <b>
    for ib, b in enumerate(TM):
        er += [GM * g1 + ib, ib * g1 + GM]; ec += [cl(b), cl(b)]; ev += [sq, sq]
    extraM = (np.array(er), np.array(ec), np.array(ev, dtype=complex))
    # ---- C^(k)_ab = sum_r e^{ikr} <a_0 [H, b_r]>,  [t, b] = 2 t b for anticommuting strings
    Cb, GC = None, len(TC)
    if gs:
        comm = []  # [H, b] at r = 0 as a list of (phase*coef, string)
        for b in TC:
            terms = []
            for c, t in H:
                for i in range(-2, R + 2):  # translates of t overlapping b (others commute)
                    ti = shift(t, i, L)
                    if anticommute(ti, b, L):
                        ph, q = pmul(ti, b, L)
                        terms.append((2 * c * ph, q))
            comm.append(terms)
        rC, sC, cC, vC = [], [], [], []
        for ia, a in enumerate(TC):
            for ib in range(GC):
                for r in range(L):
                    for co, q in comm[ib]:
                        ph, q2 = pmul(a, shift(q, r, L), L)
                        rC.append(ia * GC + ib); sC.append(r); cC.append(cl(q2)); vC.append(co * ph)
        g1 = GC + 1
        er, ec, ev = [], [], []  # C_{I,b} = sqrt(L) <[H, b]>;  C_{b,I} = <b [H, 1]> = 0
        for ib in range(GC):
            for co, q in comm[ib]:
                er.append(GC * g1 + ib); ec.append(cl(q)); ev.append(sq * co)
        extraC = (np.array(er, dtype=int), np.array(ec, dtype=int), np.array(ev, dtype=complex))
    nq = len(cl.reps)
    Mb = _blocks(L, GM, nq, rM, sM, cM, vM, extraM)
    if gs:
        Cb = _blocks(L, GC, nq, rC, sC, cC, vC, extraC)
    hvec = np.zeros(nq)
    for c, t in H:
        hvec[cl(t)] += c * L
    corr = {d: cl(((0, 1), (d, 1))) for d in range(1, L // 2 + 1)}
    return dict(M=Mb, C=Cb, hvec=hvec, nq=nq, reps=cl.reps, corr=corr, G=GM, GC=GC)


# ------------------------------------------------------------ exact check

def exact_values(L, J, h, reps):
    """<P> on the ED ground state for every class representative (L <= 16)."""
    psi = exact_diag(L, J, h, return_state=True)["psi"]
    n = np.arange(2 ** L, dtype=np.int64)
    pop = np.zeros(2 ** L, dtype=np.int8)  # parity of the bit count of n
    for b in range(L):
        pop ^= ((n >> b) & 1).astype(np.int8)
    out = np.zeros(len(reps))
    for i, p in enumerate(reps):
        f = zm = 0
        ny = 0
        for s, a in p:
            bit = 1 << (L - 1 - s)
            if a in (1, 2):
                f |= bit
            if a in (2, 3):
                zm |= bit
            ny += a == 2
        par = pop[n & zm] if zm else 0
        val = np.vdot(psi[n ^ f], (1j ** ny) * (1 - 2 * par) * psi)
        out[i] = val.real
    return out, psi


def herm_min_eig(blocks, y):
    lo, asym = np.inf, 0.0
    for g, Mk in blocks:
        A = (Mk @ y).reshape(g, g)
        lo = min(lo, np.linalg.eigvalsh(0.5 * (A + A.conj().T)).min())
        asym = max(asym, np.abs(A - A.conj().T).max())
    return lo, asym


# ------------------------------------------------------------ SDP

def psd_cons(blocks, y, cp, hermitian_equal):
    cons = []
    for g, Mk in blocks:
        Re = cp.reshape(Mk.real @ y, (g, g), order="C")
        Im = cp.reshape(Mk.imag @ y, (g, g), order="C")
        X = cp.bmat([[Re, -Im], [Im, Re]])
        cons.append(0.5 * (X + X.T) >> 0)
        if hermitian_equal:
            cons += [Re - Re.T == 0, Im + Im.T == 0]
    return cons


def start_memory_guard(max_gb, min_free_gb=1.5, poll=0.5):
    """Abort (exit 3) if this process exceeds max_gb RSS or the machine runs low on memory.

    Large cvxpy/solver problems can grow to many times physical RAM and push the
    whole machine into swap; macOS does not enforce RLIMIT_AS, so poll instead.
    """
    import threading

    import psutil

    proc = psutil.Process()
    peak = [0.0]
    swap0 = psutil.swap_memory().used / 2**30

    def watch():
        while True:
            rss = proc.memory_info().rss / 2**30
            peak[0] = max(peak[0], rss)
            free = psutil.virtual_memory().available / 2**30
            dswap = psutil.swap_memory().used / 2**30 - swap0  # RSS hides swapped-out pages on macOS
            if rss > max_gb or free < min_free_gb or dswap > 4.0:
                print(f"MEMORY GUARD: aborting (RSS {rss:.1f} GB, limit {max_gb} GB; system available {free:.1f} GB, "
                      f"floor {min_free_gb} GB; swap grew {dswap:+.1f} GB, limit 4 GB)", file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(poll)

    threading.Thread(target=watch, daemon=True).start()
    return peak


def main():
    import cvxpy as cp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--J", type=float, nargs=3, default=[0.3, 0.3, 0.3])
    ap.add_argument("--h", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--gs", action="store_true", help="add the ground-state condition C^(k) >= 0")
    ap.add_argument("--m-weight", type=int, default=2, help="max Pauli weight of the M templates (3: cover all moments of C)")
    ap.add_argument("--m-range", type=int, default=0, help="max span of the M templates (default R; use R+1 with --m-weight 3)")
    ap.add_argument("--w3-span", type=int, default=0, help="max span of weight-3 M templates (default m-range; 2 = contiguous triples)")
    ap.add_argument("--check-exact", action="store_true")
    ap.add_argument("--dists", type=int, nargs="*", default=[], help="distances for <X0 Xd> ranges; 0 means all d = 1..L/2")
    ap.add_argument("--delta", type=float, default=1e-4, help="per-site slack on the face energy")
    ap.add_argument("--face-energy", default="emin", choices=["emin", "exact"],
                    help="face for correlator ranges: E <= E_min + delta, or E <= E0 + delta (rigorous bounds)")
    ap.add_argument("--skip-energy", action="store_true", help="skip the E_min solve (only with --face-energy exact)")
    ap.add_argument("--eps", type=float, default=1e-7)
    ap.add_argument("--solver", default="SCS", choices=["SCS", "CLARABEL"])
    ap.add_argument("--reference-dir", default="references")
    ap.add_argument("--ed-max-L", type=int, default=18, help="use sparse ED as the reference up to this L")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-mem-gb", type=float, default=10.0, help="abort if RSS exceeds this (0 disables the guard)")
    a = ap.parse_args()
    peak = start_memory_guard(a.max_mem_gb) if a.max_mem_gb > 0 else [float("nan")]

    t0 = time.time()
    data = build(a.L, a.J, a.h, a.R, a.gs, a.m_weight, a.m_range or None, a.w3_span or None)
    print(f"L={a.L} R={a.R} gs={a.gs} M-templates w<={a.m_weight} span<={a.m_range or a.R} w3-span<={a.w3_span or (a.m_range or a.R)}: {data['nq']} variables, "
          f"{data['G']} M-templates, {data['GC']} C-templates, build {time.time() - t0:.1f}s", flush=True)
    ref = reference_data(a.L, a.J, a.h, a.reference_dir, ed_max_L=a.ed_max_L)
    E0 = ref["energy"] / a.L
    out = {"L": a.L, "J": a.J, "h": a.h, "R": a.R, "gs": a.gs, "m_weight": a.m_weight, "m_range": a.m_range or a.R, "w3_span": a.w3_span or (a.m_range or a.R), "E0_per_site": E0, "nq": data["nq"]}

    if a.check_exact:
        ye, _ = exact_values(a.L, a.J, a.h, data["reps"])
        Eex = data["hvec"] @ ye / a.L
        mM = herm_min_eig(data["M"], ye)
        print(f"exact state: E/L from y = {Eex:+.8f} (ED {E0:+.8f});  min eig M = {mM[0]:+.2e} (antiherm {mM[1]:.1e})", flush=True)
        out["exact_check"] = {"E": Eex, "M_min": mM[0]}
        if a.gs:
            mC = herm_min_eig(data["C"], ye)
            print(f"             min eig C = {mC[0]:+.2e}, max |C - C^dag| = {mC[1]:.1e}", flush=True)
            out["exact_check"].update(C_min=mC[0], C_antiherm=mC[1])

    y = cp.Variable(data["nq"])
    cons = [y[0] == 1] + psd_cons(data["M"], y, cp, False)
    if a.gs:
        cons += psd_cons(data["C"], y, cp, True)
    kw = dict(solver="SCS", eps=a.eps, max_iters=500000) if a.solver == "SCS" else dict(solver="CLARABEL")
    exact_xx = np.mean([np.roll(ref["xx"][i], -i) for i in range(a.L)], 0)
    dists = list(range(1, a.L // 2 + 1)) if a.dists == [0] else a.dists

    def save():
        out["peak_rss_gb"] = peak[0]
        if a.out:
            json.dump(out, open(a.out, "w"), indent=1)

    ys = None
    if not a.skip_energy:
        p0 = cp.Problem(cp.Minimize(data["hvec"] @ y), cons)
        t0 = time.time()
        p0.solve(**kw)
        Emin = float(p0.value) / a.L
        ys = np.asarray(y.value)
        print(f"E_min/L = {Emin:+.6f}   E_min/L - E0/L = {Emin - E0:+.2e}   ({p0.status}, {time.time() - t0:.0f}s)", flush=True)
        out.update(E_min_per_site=Emin, gap=Emin - E0, status=p0.status)
        # correlators of the energy minimiser, every distance (one solve gives them all)
        out["at_min"] = [dict(d=d, value=float(ys[data["corr"][d]]), exact=float(exact_xx[d])) for d in range(1, a.L // 2 + 1)]
        print("  at-min <X0 Xd>: " + "  ".join(f"d={r['d']}: {r['value']:+.4f} ({r['exact']:+.4f})" for r in out["at_min"]), flush=True)
        save()

    # Face for the correlator ranges.  'exact': E <= E0 + delta (every ground state is
    # feasible, so the range is a rigorous bound containing the exact value).
    # 'emin': E <= E_min + delta (spread of near-optimal SDP points; not a bound when gap > delta).
    if a.face_energy == "exact":
        Eface = E0 + a.delta
    else:
        if a.skip_energy:
            raise SystemExit("--face-energy emin needs the energy solve (drop --skip-energy)")
        Eface = Emin + a.delta
    out.update(face_energy=a.face_energy, face_E_per_site=Eface, delta=a.delta)
    face = cons + [data["hvec"] @ y <= Eface * a.L]
    out["corr"] = []
    for d in dists:
        c = data["corr"][d]
        t0 = time.time()
        lo = cp.Problem(cp.Minimize(y[c]), face); lo.solve(**kw)
        hi = cp.Problem(cp.Maximize(y[c]), face); hi.solve(**kw)
        rec = dict(d=d, min=float(lo.value), max=float(hi.value), exact=float(exact_xx[d]),
                   status=[lo.status, hi.status], solve_s=time.time() - t0)
        if ys is not None:
            rec["at_min"] = float(ys[c])
        rec["inside"] = bool(rec["min"] - 1e-4 <= rec["exact"] <= rec["max"] + 1e-4)
        out["corr"].append(rec)
        save()
        print(f"  <X0 X{d}>  range [{rec['min']:+.4f}, {rec['max']:+.4f}]  width {rec['max'] - rec['min']:.4f}  "
              f"exact {rec['exact']:+.4f}  {'in' if rec['inside'] else 'OUT'}  ({lo.status}/{hi.status}, {rec['solve_s']:.0f}s)", flush=True)
    save()
    print(f"peak RSS {peak[0]:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
