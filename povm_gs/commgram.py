"""Ground-state condition  C^(k)_ab = <A_a(k)^dag [H, A_b(k)]> >= 0  from POVM samples.

For the ground state, <O^dag (H - E0) O> >= 0 for every operator O, and
<O^dag [H, O]> = <O^dag (H - E0) O>, so the momentum blocks

    C^(k)_ab = sum_{n in a, m in b} conj(ph_a[k,n]) ph_b[k,m] <P_n [H, P_m]>

are positive semidefinite (and Hermitian) for every translation-invariant
ground state; E0 does not appear.  The templates a, b are the weight <= 2,
range <= R templates of the Gram matrix (weight-3 templates, if present, are
excluded: their commutators are long).

Estimator (same structure as :class:`povm_gs.fastgram.FastGram`):

    [H, P_m] = sum_j c_mj Q_mj      (c_mj = 2 coef_t * phase, over terms t anticommuting with P_m)

* P_n and Q_mj with disjoint supports: single-shot value s_n(x) q_mj(x), giving
  (1/B) sum_x conj(O_a(k,x)) D_b(k,x) with O_a(k,x) = sum_n ph_a[k,n] s_n(x) and
  D_b(k,x) = sum_m ph_b[k,m] d_m(x),  d_m(x) = sum_j c_mj q_mj(x);
* overlapping supports: add c_mj (phase * r(x) - s_n(x) q_mj(x)) where
  P_n Q_mj = phase * R.

Everything is linear in single-shot values, hence differentiable in the Bloch
vectors (straight-through gradient) and available per sample (score function).
``tests/test_commgram.py`` checks the estimator against exact diagonalisation.
"""

from __future__ import annotations

from collections import defaultdict

import torch

from .estimators import _block_products
from .paulis import prepare_orbit_cache

_AX = {"X": 0, "Y": 1, "Z": 2}
_CH = "XYZ"
# single-site products  s_a s_b = phase * s_c  (axes 0, 1, 2 = X, Y, Z; c = -1 for identity)
_MUL = {}
for _a in range(3):
    for _b in range(3):
        if _a == _b:
            _MUL[_a, _b] = (1, -1)
        else:
            _c = 3 - _a - _b
            _MUL[_a, _b] = (1j if (_a, _b) in ((0, 1), (1, 2), (2, 0)) else -1j, _c)


def _parse(s: str):
    """Pauli string 'IXZI..' -> dict site -> axis."""
    return {i: _AX[c] for i, c in enumerate(s) if c != "I"}


def _mul(p: dict, q: dict):
    """p q = phase * r for Pauli strings as dicts site -> axis."""
    ph, r = 1, dict(p)
    for i, b in q.items():
        if i in r:
            f, c = _MUL[r[i], b]
            ph *= f
            if c < 0:
                del r[i]
            else:
                r[i] = c
        else:
            r[i] = b
    return ph, r


def _anticommute(p: dict, q: dict) -> bool:
    return sum(1 for i, a in p.items() if i in q and q[i] != a) % 2 == 1


def _key(r: dict):
    return tuple(sorted(r.items()))


class _StringSet:
    """Unique Pauli strings with padded (sites, axes) tables for single-shot evaluation."""

    def __init__(self):
        self.index, self.items = {}, []

    def add(self, r: dict) -> int:
        k = _key(r)
        if k not in self.index:
            self.index[k] = len(self.items)
            self.items.append(k)
        return self.index[k]

    def tables(self, device):
        n = len(self.items)
        wmax = max((len(k) for k in self.items), default=1)
        sp = torch.full((n, max(wmax, 1)), -1, dtype=torch.long)
        ax = torch.zeros((n, max(wmax, 1)), dtype=torch.long)
        for i, k in enumerate(self.items):
            for t, (site, a) in enumerate(k):
                sp[i, t], ax[i, t] = site, a
        return sp.to(device), ax.to(device)


def _values(bloch, sp, ax):
    """Single-shot values (B, n) of the strings in (sp, ax), grouped by weight; differentiable."""
    w = (sp >= 0).sum(1)
    out = torch.ones((bloch.shape[0], sp.shape[0]), device=bloch.device, dtype=bloch.dtype)
    cols, vals = [], []
    for wgt in range(1, int(w.max()) + 1 if sp.shape[0] else 1):
        m = (w == wgt).nonzero().view(-1)
        if m.numel():
            cols.append(m)
            vals.append(_block_products(bloch, sp[m, :wgt], ax[m, :wgt]).to(bloch.dtype))
    if cols:
        out = out.index_copy(1, torch.cat(cols), torch.cat(vals, dim=1))
    return out


class CommGram:
    """Pre-computed structure for the ground-state condition (built once per run)."""

    def __init__(self, pool: list[str], groups: list[dict], h_terms: list[tuple[float, str]], momenta: torch.Tensor,
                 L: int, device, max_range: int | None = None):
        # weight <= 2 templates (key (op, op, disp); weight-1 keys have disp 1), optionally with disp <= max_range
        sub = [g for g in groups if not isinstance(g["key"][0], tuple)
               and (max_range is None or g["key"][1] == "I" or g["key"][2] <= max_range)]
        self.keys = [g["key"] for g in sub]
        idxs_list, PH_list, Icat, group_id, PHcat, allowed = prepare_orbit_cache(sub, momenta, L, device=device)
        self.allowed = allowed
        self.G, self.K = len(sub), PHcat.shape[0]
        self.group_id = group_id.long()
        self.PHcat = PHcat.to(torch.complex64)
        S = Icat.numel()
        members = [_parse(pool[int(i)]) for i in Icat.tolist()]
        H = [(float(c), _parse(s)) for c, s in h_terms]

        # member strings s_n
        mem = _StringSet()
        mem_ids = [mem.add(p) for p in members]
        # commutator strings Q_mj and coefficients c_mj
        qs = _StringSet()
        d_mem, d_q, d_c = [], [], []
        comm = []  # per member: list of (q dict, q id, coef)
        for m, p in enumerate(members):
            terms = defaultdict(complex)
            for c, t in H:
                if _anticommute(t, p):
                    ph, q = _mul(t, p)
                    terms[_key(q)] += 2.0 * c * ph
            lst = []
            for k, c in terms.items():
                if abs(c) < 1e-12:
                    continue
                q = dict(k)
                qi = qs.add(q)
                d_mem.append(m), d_q.append(qi), d_c.append(c)
                lst.append((q, qi, c))
            comm.append(lst)

        # overlapping (n, m, j): supp(P_n) & supp(Q_mj) nonempty
        by_site = defaultdict(list)
        for n, p in enumerate(members):
            for site in p:
                by_site[site].append(n)
        rs = _StringSet()
        pn, pm, pq, pr, pc = [], [], [], [], []
        for m, lst in enumerate(comm):
            for q, qi, c in lst:
                ns = sorted({n for site in q for n in by_site[site]})
                for n in ns:
                    ph, r = _mul(members[n], q)
                    pn.append(n), pm.append(m), pq.append(qi), pr.append(rs.add(r)), pc.append(c * ph)
        dev = device
        self.mem_sp, self.mem_ax = mem.tables(dev)
        self.mem_ids = torch.tensor(mem_ids, dtype=torch.long, device=dev)
        self.q_sp, self.q_ax = qs.tables(dev)
        self.r_sp, self.r_ax = rs.tables(dev)
        self.d_mem = torch.tensor(d_mem, dtype=torch.long, device=dev)
        self.d_q = torch.tensor(d_q, dtype=torch.long, device=dev)
        self.d_c = torch.tensor(d_c, dtype=torch.complex64, device=dev)
        self.pair_n = torch.tensor(pn, dtype=torch.long, device=dev)
        self.pair_m = torch.tensor(pm, dtype=torch.long, device=dev)
        self.pair_q = torch.tensor(pq, dtype=torch.long, device=dev)
        self.pair_r = torch.tensor(pr, dtype=torch.long, device=dev)
        # coefficient of r(x) is c_mj * phase(P_n Q_mj); of s_n q_mj it is c_mj
        self.pair_cr = torch.tensor(pc, dtype=torch.complex64, device=dev)
        self.pair_cq = self.d_c.new_tensor([0])  # placeholder, filled below
        cq = {(m, qi): c for m, lst in enumerate(comm) for _, qi, c in lst}
        self.pair_cq = torch.tensor([cq[(m, qi)] for m, qi in zip(pm, pq)], dtype=torch.complex64, device=dev)
        self.pair_ab = self.group_id[self.pair_n] * self.G + self.group_id[self.pair_m]
        self.pair_coef = self.PHcat[:, self.pair_n].conj() * self.PHcat[:, self.pair_m]  # (K, P)
        self.n_pairs = len(pn)
        self.S = S
        self.n_cols = max(self.r_sp.shape[0], self.q_sp.shape[0], S)
        lens = torch.bincount(self.group_id, minlength=self.G)
        self.uniform = bool((lens == lens[0]).all()) and bool((self.group_id == torch.arange(S, device=dev) // int(lens[0])).all())
        if self.uniform:
            self.La = int(lens[0])
            self.PH_blk = self.PHcat.view(self.K, self.G, self.La)
        else:
            self.PH_full = torch.zeros((self.K, S, self.G), dtype=torch.complex64, device=dev)
            self.PH_full[:, torch.arange(S, device=dev), self.group_id] = self.PHcat

    # ------------------------------------------------------------- amplitudes
    def _to_k(self, v):
        """(B, S) member values -> (B, K, G) momentum amplitudes sum_n ph[k, n] v_n."""
        v = v.to(torch.complex64)
        if self.uniform:
            return torch.einsum("bgl,kgl->bkg", v.view(-1, self.G, self.La), self.PH_blk)
        return torch.einsum("bs,ksg->bkg", v, self.PH_full)

    def amplitudes(self, bloch):
        """s (B, S) member values, q (B, nq) commutator-string values, O and D (B, K, G)."""
        s = _values(bloch, self.mem_sp, self.mem_ax)[:, self.mem_ids]
        q = _values(bloch, self.q_sp, self.q_ax)
        d = torch.zeros((bloch.shape[0], self.S), dtype=torch.complex64, device=bloch.device)
        d = d.index_add(1, self.d_mem, q[:, self.d_q].to(torch.complex64) * self.d_c[None, :])
        return s, q, self._to_k(s), self._to_k(d)

    def _pair_values(self, bloch, s, q):
        """(B, P) single-shot corrections c phase r(x) - c s_n(x) q_mj(x)."""
        r = _values(bloch, self.r_sp, self.r_ax)[:, self.pair_r].to(torch.complex64)
        sq = (s[:, self.pair_n] * q[:, self.pair_q]).to(torch.complex64)
        return self.pair_cr[None, :] * r - self.pair_cq[None, :] * sq

    # ------------------------------------------------------------- estimators
    def gram(self, bloch, *, chunk: int = 4096, hermitian: bool = True, weights: torch.Tensor | None = None):
        """Sample estimate of C^(k)_ab, shape (K, G, G) (Hermitian part by default).
        ``weights`` (B,), summing to 1, replaces the uniform sample mean (used by the exact tests)."""
        B = bloch.shape[0]
        chunk = self._chunk(chunk)
        dev = bloch.device
        C = torch.zeros((self.K, self.G, self.G), dtype=torch.complex64, device=dev)
        rsum = torch.zeros((self.r_sp.shape[0],), dtype=torch.float64, device=dev)
        SQ = torch.zeros((self.S, self.q_sp.shape[0]), dtype=torch.float64, device=dev)
        for b0 in range(0, B, chunk):
            bl = bloch[b0:b0 + chunk]
            s, q, O, D = self.amplitudes(bl)
            w = None if weights is None else weights[b0:b0 + chunk]
            Dw = D if w is None else D * w.to(torch.complex64)[:, None, None]
            C = C + O.permute(1, 2, 0).conj() @ Dw.permute(1, 0, 2)
            rv = _values(bl, self.r_sp, self.r_ax).double()
            sd, qd = s.double(), q.double()
            if w is None:
                rsum += rv.sum(0)
                SQ += sd.T @ qd
            else:
                wd = w.double()
                rsum += wd @ rv
                SQ += sd.T @ (qd * wd[:, None])
        corr = (self.pair_cr.to(torch.complex128) * rsum[self.pair_r]
                - self.pair_cq.to(torch.complex128) * SQ[self.pair_n, self.pair_q]).to(torch.complex64)
        if weights is None:
            C = C / B
            corr = corr / B
        add = torch.zeros((self.K, self.G * self.G), dtype=torch.complex64, device=dev)
        add.index_add_(1, self.pair_ab, self.pair_coef * corr[None, :])
        C = C + add.view(self.K, self.G, self.G)
        return 0.5 * (C + C.conj().transpose(-1, -2)) if hermitian else C

    def functional(self, bloch, Bk, *, per_sample: bool = False):
        """S_C = Re sum_k sum_ab Bk[k,a,b] C^(k)_ab (Bk Hermitian); batch mean or per-sample values."""
        Bk = Bk.to(torch.complex64)
        Bpair = (Bk.reshape(self.K, -1)[:, self.pair_ab] * self.pair_coef).sum(0)
        # Re sum_p Bpair_p (cr_p r_p(x) - cq_p s_n(x) q_j(x)) = r(x) . wr - s(x)^T Wsq q(x)   (values are real)
        wr = torch.zeros((self.r_sp.shape[0],), dtype=torch.float32, device=Bk.device)
        wr.index_add_(0, self.pair_r, (Bpair * self.pair_cr).real)
        Wsq = torch.zeros((self.S, self.q_sp.shape[0]), dtype=torch.float32, device=Bk.device)
        Wsq.index_put_((self.pair_n, self.pair_q), (Bpair * self.pair_cq).real, accumulate=True)

        def _vals(bl):
            s, q, O, D = self.amplitudes(bl)
            quad = torch.einsum("xka,kac,xkc->x", O.conj(), Bk, D).real
            rv = _values(bl, self.r_sp, self.r_ax)
            return quad + rv @ wr - ((s @ Wsq) * q).sum(1)

        if not per_sample:
            return _vals(bloch).mean()
        c = self._chunk(4096)
        return torch.cat([_vals(bloch[b0:b0 + c]) for b0 in range(0, bloch.shape[0], c)])

    def functional_grad(self, bloch, Bk):
        """Gradient of :meth:`functional` (batch mean) w.r.t. ``bloch``, chunked for bounded memory."""
        B = bloch.shape[0]
        c = self._chunk(4096)
        grads = []
        for b0 in range(0, B, c):
            leaf = bloch[b0:b0 + c].detach().requires_grad_(True)
            val = self.functional(leaf, Bk, per_sample=True).sum() / B
            (g,) = torch.autograd.grad(val, leaf)
            grads.append(g)
        return torch.cat(grads)

    def _chunk(self, chunk: int, budget: int = 2 ** 27) -> int:
        return max(16, min(chunk, budget // max(self.n_cols, 1)))
