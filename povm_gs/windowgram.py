"""Exact-window + symmetry-averaged estimator of the constraint matrices.

Both the Gram matrix M^(k) (:class:`povm_gs.fastgram.FastGram`) and the ground-state condition C^(k)
(:class:`povm_gs.commgram.CommGram`) are linear in the expectation values of Pauli strings,

    M^(k)_ab = sum_{n in a, m in b} conj(ph_a[k,n]) ph_b[k,m] phase_nm <Q_nm>,
    C^(k)_ab = sum_{n in a, m in b} conj(ph_a[k,n]) ph_b[k,m] sum_j c_mj phase_nmj <R_nmj>.

For a translation-invariant state <Q> depends only on the translation class of Q, so we precompute
the sparse maps  y -> M^(k), y -> C^(k)  from the vector y of class expectation values, and replace the
single-shot estimate of y by

* exact windows: for every placement of a string, the last W sites in sampling order are summed exactly
  with the network's conditionals p(window | sampled prefix); sites before the window keep their
  single-shot values.  Unbiased for the model distribution (the later sites marginalise trivially);
  strings of span <= W are evaluated without shot noise beyond that of their prefix.
* symmetry averaging: the estimate of every class is averaged over the symmetry group of H acting on
  the single-shot Bloch estimators (spin rotations / time reversal, as orthogonal 3x3 maps) and over
  the chain reflection.  Exact for any state with these symmetries, so it only removes noise.

y is laid out as the concatenation of the translation-averaged tensors T_p[a_1..a_w] (3^w entries)
of all site patterns p, plus a trailing 1 for the identity.  With ``mode='plain'`` the tensors are the
translation-averaged single-shot products, and the maps reproduce FastGram.gram / CommGram.gram
exactly (tests/test_windowgram.py).

Only the buffer statistics use this estimator; the gradient functionals are unchanged.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .commgram import _anticommute, _key, _mul, _parse
from .paulis import prepare_orbit_cache
from .povm import TETRA_VECTORS_64

K4 = 4


# ----------------------------------------------------------------------------- symmetry group
def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx


def _closure(gens, max_size=200):
    G = [np.eye(3)]
    frontier = [np.eye(3)]
    while frontier:
        nxt = []
        for g in frontier:
            for h in gens:
                x = g @ h
                u, _, vt = np.linalg.svd(x)
                x = u @ vt
                if not any(np.abs(x - y).max() < 1e-6 for y in G + nxt):
                    nxt.append(x)
        G += nxt
        frontier = nxt
        if len(G) > max_size:
            raise RuntimeError("symmetry group closure did not terminate")
    return G


def symmetry_group(J, h):
    """Orthogonal maps g of the Bloch vectors that leave H = sum J_a s^a s^a + h_a s^a invariant.

    Isotropic, field-free: icosahedral group (exact SO(3) average of tensors of rank <= 5) x time reversal.
    Otherwise: the octahedral rotations that preserve J and h, x time reversal when h_y = 0 (real H).
    Time reversal (complex conjugation) acts as diag(1, -1, 1)."""
    J = np.asarray(J, float)
    h = np.asarray(h, float)
    TR = np.diag([1.0, -1.0, 1.0])
    real = abs(h[1]) < 1e-12
    if np.allclose(J, J[0]) and np.allclose(h, 0):
        phi = (1 + 5 ** 0.5) / 2
        gens = [_rot((0, 1, phi), 2 * math.pi / 5), _rot((1, 1, 1), 2 * math.pi / 3)]
    else:
        octa = [np.array(P) * np.array(s)[None, :] for P in itertools.permutations(np.eye(3))
                for s in itertools.product((1, -1), repeat=3)]
        octa = [g for g in octa if np.linalg.det(g) > 0]
        gens = [g for g in octa if np.allclose(g @ np.diag(J) @ g.T, np.diag(J)) and np.allclose(g @ h, h)]
    if real:
        gens = gens + [TR]
    return _closure(gens)


# ----------------------------------------------------------------------------- main class
class WindowGram:
    def __init__(self, model, prob, L: int, J, h, device, *, cg_max_range=None, with_comm: bool = False,
                 W: int = 3, symmetrize: bool = True, mode: str = "window"):
        self.model, self.L, self.W, self.dev, self.mode = model, L, W, device, mode
        self.symmetrize = symmetrize
        tables, orbits = prob["tables"], prob["orbits"]
        sp = tables["sites_padded"].cpu().numpy()
        ax = tables["axes_padded"].cpu().numpy()
        self._pat_index, self.patterns = {}, []
        self._cls_cache = {}

        # ---- Gram matrix map
        Icat = orbits["Icat"].long().cpu()
        gid = orbits["group_id"].long().cpu().numpy()
        PH = orbits["PHcat"].cpu().numpy().astype(np.complex128)       # (K, S)
        self.K, self.G = PH.shape[0], int(gid.max()) + 1
        sub = tables["A2_ind"][Icat][:, Icat].cpu().numpy()               # (S, S) op ids of P_n P_m
        ph = tables["A2_ph"][Icat][:, Icat].cpu().numpy().astype(np.complex128)
        uniq, inv = np.unique(sub.reshape(-1), return_inverse=True)
        cls_u = np.array([self._cls_of_op(sp[o], ax[o]) for o in uniq.tolist()], dtype=np.int64)
        cls = cls_u[inv].reshape(sub.shape)
        S = sub.shape[0]
        n_idx, m_idx = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
        self._mapM = self._reduce(gid[n_idx].reshape(-1) * self.G + gid[m_idx].reshape(-1), cls.reshape(-1),
                                  ph.reshape(-1), n_idx.reshape(-1), m_idx.reshape(-1), PH)

        # ---- ground-state condition map (same template selection as CommGram)
        self._mapC = None
        if with_comm:
            groups = prob["groups"]
            subg = [g for g in groups if not isinstance(g["key"][0], tuple)
                    and (cg_max_range is None or g["key"][1] == "I" or g["key"][2] <= cg_max_range)]
            _, _, Ic, gidc, PHc, _ = prepare_orbit_cache(subg, prob["momenta"].cpu(), L, device="cpu")
            gidc = gidc.long().numpy()
            PHc = PHc.numpy().astype(np.complex128)
            self.Gc = int(gidc.max()) + 1
            members = [_parse(prob["pool"][int(i)]) for i in Ic.tolist()]
            H = [(float(c), _parse(s)) for c, s in prob["h_terms"]]
            comm = []
            for p in members:
                terms = defaultdict(complex)
                for c, t in H:
                    if _anticommute(t, p):
                        phs, q = _mul(t, p)
                        terms[_key(q)] += 2.0 * c * phs
                comm.append([(dict(k), c) for k, c in terms.items() if abs(c) > 1e-12])
            ab, cl, cf, nn, mm = [], [], [], [], []
            for m, lst in enumerate(comm):
                for q, c in lst:
                    for n, p in enumerate(members):
                        phs, r = _mul(p, q)
                        ab.append(gidc[n] * self.Gc + gidc[m])
                        cl.append(self._cls_of_dict(r))
                        cf.append(c * phs)
                        nn.append(n)
                        mm.append(m)
            self._mapC = self._reduce(np.array(ab), np.array(cl), np.array(cf, complex), np.array(nn), np.array(mm), PHc)

        # ---- y layout: pattern tensors (+ mirrored patterns), identity last
        for p in list(self.patterns):
            self._pattern_id(self._mirror(p))
        self.offsets = np.cumsum([0] + [3 ** len(p) for p in self.patterns])
        self.ny = int(self.offsets[-1]) + 1
        for mp in (self._mapM, self._mapC):
            if mp is not None:
                c = mp["cls"]
                pat, flat = c // 1000, c % 1000            # packed in _cls (identity: pattern -1)
                y_idx = np.where(pat < 0, self.ny - 1, self.offsets[np.maximum(pat, 0)] + flat)
                mp["y"] = torch.as_tensor(y_idx, dtype=torch.long, device=device)
                mp["ab"] = torch.as_tensor(mp["ab"], dtype=torch.long, device=device)
                mp["coef"] = torch.as_tensor(mp["coef"], dtype=torch.complex64, device=device)

        # ---- placements and symmetrisation operators
        self._placements = []
        for p in self.patterns:
            pl = []
            for j in range(L):
                pos = sorted(((s + j) % L, i) for i, s in enumerate(p))
                pl.append(([q for q, _ in pos], [i for _, i in pos]))
            self._placements.append(pl)
        self.group = symmetry_group(J, h) if symmetrize else [np.eye(3)]
        self._Pw = {}
        for w in sorted({len(p) for p in self.patterns}):
            P = np.zeros((3 ** w, 3 ** w))
            for g in self.group:
                gw = np.ones((1, 1))
                for _ in range(w):
                    gw = np.kron(gw, g)
                P += gw
            self._Pw[w] = torch.as_tensor(P / len(self.group), dtype=torch.float64, device=device)
        self._mirror_perm = []
        for p in self.patterns:
            mp = self._mirror(p)
            w = len(p)
            order = None
            for j in range(L):
                cand = sorted(((-s + j) % L, i) for i, s in enumerate(p))
                if tuple(c for c, _ in cand) == mp:
                    order = [i for _, i in cand]
                    break
            # T_p[a_0..a_{w-1}] (reflected) = T_mp[a_order[0], ..., a_order[w-1]]
            idx = np.arange(3 ** w).reshape([3] * w)
            perm = np.transpose(idx, axes=np.argsort(order)) if w > 1 else idx
            # entry f of T_p <- entry src[f] of T_mp
            src = np.empty(3 ** w, dtype=np.int64)
            for f, a in enumerate(itertools.product(range(3), repeat=w)):
                src[f] = np.ravel_multi_index(tuple(a[o] for o in order), [3] * w)
            self._mirror_perm.append((self._pattern_index_of(mp), torch.as_tensor(src, device=device)))
        self.V = (3.0 * TETRA_VECTORS_64).float().to(device)              # (4, 3) single-shot Pauli values
        # placements of each pattern grouped by window structure, for the batched window estimator
        self._groups = []
        for pi in range(len(self.patterns)):
            g = defaultdict(list)
            for pos, lab in self._placements[pi]:
                e = pos[-1]
                s0 = max(0, e - W + 1)
                shot = [q for q in pos if q < s0]
                g[(len(shot), tuple(q - s0 for q in pos if q >= s0), e - s0 + 1, tuple(lab))].append((shot, s0))
            lst = []
            for (ns, rel, ww, lab), items in g.items():
                shot = torch.tensor([it[0] for it in items], dtype=torch.long, device=device).view(len(items), ns)
                lst.append((ns, list(rel), ww, list(lab), shot, [it[1] for it in items]))
            self._groups.append(lst)

    # ------------------------------------------------------------------ classes
    def _pattern_index_of(self, key):
        return self._pat_index[key]

    def _pattern_id(self, key):
        if key not in self._pat_index:
            self._pat_index[key] = len(self.patterns)
            self.patterns.append(key)
        return self._pat_index[key]

    def _mirror(self, key):
        return self._canon([(-s) % self.L for s in key])

    def _canon(self, sites):
        return min(tuple(sorted((s - s0) % self.L for s in sites)) for s0 in sites)

    def _cls_of_items(self, items):
        """items: tuple of (site, axis 0..2).  Returns pattern_id * 1000 + flat axis index (identity: -1000)."""
        if not items:
            return -1000
        k = tuple(sorted(items))
        c = self._cls_cache.get(k)
        if c is not None:
            return c
        sites = [s for s, _ in k]
        key = self._canon(sites)
        for j in range(self.L):
            cand = sorted(((s + j) % self.L, a) for s, a in k)
            if tuple(q for q, _ in cand) == key:
                flat = int(np.ravel_multi_index(tuple(a for _, a in cand), [3] * len(key)))
                break
        c = self._pattern_id(key) * 1000 + flat
        self._cls_cache[k] = c
        return c

    def _cls_of_op(self, sites, axes):
        return self._cls_of_items(tuple((int(s), int(a)) for s, a in zip(sites, axes) if s >= 0))

    def _cls_of_dict(self, d):
        return self._cls_of_items(tuple(d.items()))

    def _reduce(self, ab, cls, phase, n, m, PH, chunk=1 << 18):
        """Sum the per-pair coefficients conj(PH[k,n]) PH[k,m] phase over pairs with equal (ab, cls)."""
        key = ab.astype(np.int64) * (1 << 32) + (cls.astype(np.int64) + (1 << 24))
        uk, inv = np.unique(key, return_inverse=True)
        coef = np.zeros((PH.shape[0], uk.size), dtype=np.complex128)
        for i0 in range(0, key.size, chunk):
            sl = slice(i0, i0 + chunk)
            c = PH[:, n[sl]].conj() * PH[:, m[sl]] * phase[sl][None, :]
            for k in range(PH.shape[0]):
                coef[k] += np.bincount(inv[sl], weights=c[k].real, minlength=uk.size) \
                    + 1j * np.bincount(inv[sl], weights=c[k].imag, minlength=uk.size)
        keep = np.abs(coef).max(0) > 1e-9
        return {"ab": (uk >> 32)[keep], "cls": ((uk & ((1 << 32) - 1)) - (1 << 24))[keep], "coef": coef[:, keep]}

    # ------------------------------------------------------------------ network pieces
    def _step(self, x, su, sp, t):
        m = self.model
        out_u, su = m.gru_uniform(x, su)
        out_p = None
        if m.use_second_stream:
            feat = m.site_features(t, 1, x.device, x.dtype).view(1, 1, -1).expand(x.shape[0], 1, -1)
            out_p, sp = m.gru_parity(torch.cat([x, feat], -1), sp)
        return F.softmax(m.out_proj(m._combine(out_u, out_p)[:, 0]).float(), -1), su, sp

    @torch.no_grad()
    def sample(self, B, generator=None):
        """Exact samples (tokens (B, L)) and the GRU states entering every site."""
        m = self.model
        su = m.h0_uniform.expand(-1, B, -1).contiguous()
        sp = m.h0_parity.expand(-1, B, -1).contiguous()
        x = m._bos(B, self.dev).contiguous()
        S, toks = [], []
        for t in range(self.L):
            S.append((su, sp, x))
            p, su, sp = self._step(x, su, sp, t)
            tok = torch.multinomial(p, 1, generator=generator)[:, 0]
            toks.append(tok)
            x = F.one_hot(tok, K4).to(x.dtype).view(B, 1, K4)
        return torch.stack(toks, 1), S

    @torch.no_grad()
    def states(self, tok):
        """GRU states entering every site for given tokens (teacher forcing)."""
        m = self.model
        B = tok.shape[0]
        su = m.h0_uniform.expand(-1, B, -1).contiguous()
        sp = m.h0_parity.expand(-1, B, -1).contiguous()
        x = m._bos(B, self.dev).contiguous()
        S = []
        for t in range(self.L):
            S.append((su, sp, x))
            _, su, sp = self._step(x, su, sp, t)
            x = F.one_hot(tok[:, t], K4).to(x.dtype).view(B, 1, K4)
        return S

    @torch.no_grad()
    def _window_probs(self, st, j, w):
        """p(sites j..j+w-1 | prefix) as (B, 4^w), leading digit = site j."""
        su, sp, x = st
        B = x.shape[0]
        P = torch.ones(B, 1, device=self.dev)
        for d in range(w):
            p, su, sp = self._step(x, su, sp, j + d)
            P = (P.reshape(-1, 1) * p).reshape(B, -1)
            if d < w - 1:
                n = su.shape[1]
                su, sp = su.repeat_interleave(K4, 1), sp.repeat_interleave(K4, 1)
                x = torch.eye(K4, device=self.dev, dtype=x.dtype).repeat(n, 1).view(-1, 1, K4)
        return P

    def _win_tensor(self, P, w, mask):
        B = P.shape[0]
        T = P.reshape(B, *([K4] * w))
        one = torch.ones(K4, device=self.dev)
        letters, outl = "abcdefgh"[:w], "pqrstuvw"
        ops = [self.V if d in mask else one for d in range(w)]
        sub = [f"{letters[d]}{outl[d]}" if d in mask else letters[d] for d in range(w)]
        outs = "".join(outl[d] for d in range(w) if d in mask)
        return torch.einsum(f"z{letters}," + ",".join(sub) + f"->z{outs}", T, *ops).reshape(B, -1)

    @staticmethod
    def _outer(parts, B, dev):
        o = torch.ones(B, 1, device=dev)
        for p in parts:
            o = (o[:, :, None] * p[:, None, :]).reshape(B, -1)
        return o

    @staticmethod
    def _to_pattern_order(t, labels, w):
        lead = t.shape[:-1]
        t = t.reshape(*lead, *([3] * w))
        perm = [len(lead) + labels.index(i) for i in range(w)]
        return t.permute(*range(len(lead)), *perm).reshape(*lead, -1)

    def _win_tensor_b(self, P, w, mask):
        """Batched _win_tensor: P (B, nj, 4^w) -> (B, nj, 3^|mask|)."""
        B, nj = P.shape[:2]
        T = P.reshape(B, nj, *([K4] * w))
        one = torch.ones(K4, device=self.dev)
        letters, outl = "abcdefgh"[:w], "pqrstuvw"
        ops = [self.V if d in mask else one for d in range(w)]
        sub = [f"{letters[d]}{outl[d]}" if d in mask else letters[d] for d in range(w)]
        outs = "".join(outl[d] for d in range(w) if d in mask)
        return torch.einsum(f"zy{letters}," + ",".join(sub) + f"->zy{outs}", T, *ops).reshape(B, nj, -1)

    @torch.no_grad()
    def _window_sums_batched(self, tok, S, Wmat, budget=4e7):
        """Window estimator with the placements of each pattern batched by window structure."""
        B, L, W = tok.shape[0], self.L, self.W
        b = self.V[tok]                                                    # (B, L, 3)
        # per-start GRU calls: fusing the starts (_window_probs_all) is no faster on an A100 and needs ~30 GB
        full = [self._window_probs(S[s], s, min(W, L - s)) for s in range(L)]
        marg = {}

        def P_of(s0, ww):
            if (s0, ww) not in marg:
                wf = min(W, L - s0)
                P = full[s0]
                marg[(s0, ww)] = P if ww == wf else P.reshape(B, 4 ** ww, 4 ** (wf - ww)).sum(-1)
            return marg[(s0, ww)]

        ys = torch.zeros(Wmat.shape[1], self.ny, dtype=torch.float64, device=self.dev)
        for pi, pat in enumerate(self.patterns):
            w = len(pat)
            acc = torch.zeros(Wmat.shape[1], 3 ** w, device=self.dev)
            for ns, rel, ww, lab, shot, s0s in self._groups[pi]:
                step = max(1, int(budget // (B * 3 ** w)))
                for j0 in range(0, len(s0s), step):
                    sl = s0s[j0:j0 + step]
                    nj = len(sl)
                    t = self._win_tensor_b(torch.stack([P_of(s0, ww) for s0 in sl], 1), ww, rel)   # (B, nj, 3^nb)
                    if ns:
                        sh = b[:, shot[j0:j0 + step]]                      # (B, nj, ns, 3)
                        o = sh[:, :, 0]
                        for d in range(1, ns):
                            o = (o[..., :, None] * sh[:, :, d, None, :]).reshape(B, nj, -1)
                        t = (o[..., :, None] * t[..., None, :]).reshape(B, nj, -1)
                    acc += self._to_pattern_order(torch.einsum("bp,bjf->pf", Wmat, t), lab, w)
            ys[:, self.offsets[pi]:self.offsets[pi + 1]] = acc.double() / L
        ys[:, -1] = Wmat.sum(0).double()
        return ys

    # ------------------------------------------------------------------ estimators
    @torch.no_grad()
    def pattern_sums(self, tok, S=None, weights=None, parts=None, batched=True):
        """Sum over samples (optionally weighted) and placements of the per-pattern estimates.
        ``parts``: list of index tensors; returns one y-vector (unnormalised) per part."""
        B, L, W = tok.shape[0], self.L, self.W
        if weights is None:
            weights = torch.ones(B, device=self.dev)
        if parts is None:
            parts = [torch.arange(B, device=self.dev)]
        wparts = []
        for ix in parts:
            w = torch.zeros(B, device=self.dev)
            w[ix] = weights[ix].float()
            wparts.append(w)
        Wmat = torch.stack(wparts, 1)                                      # (B, n_parts)
        if self.mode == "window" and batched:
            return self._window_sums_batched(tok, S, Wmat)
        b = self.V[tok]                                                    # (B, L, 3)
        cache = {}
        probs = {}

        def right(e, sites):
            s0 = max(0, e - W + 1)
            key = (e, tuple(sites))
            if key not in cache:
                if s0 not in probs:
                    probs[s0] = self._window_probs(S[s0], s0, min(W, L - s0))
                wfull = min(W, L - s0)
                ww = e - s0 + 1
                P = probs[s0]
                if ww < wfull:  # marginalise the trailing window sites
                    P = P.reshape(B, 4 ** ww, 4 ** (wfull - ww)).sum(-1)
                cache[key] = self._win_tensor(P, ww, [p - s0 for p in sites])
            return cache[key]

        ys = torch.zeros(len(parts), self.ny, dtype=torch.float64, device=self.dev)
        for pi, pat in enumerate(self.patterns):
            w = len(pat)
            acc = torch.zeros(len(parts), 3 ** w, device=self.dev)
            for pos, lab in self._placements[pi]:
                if self.mode == "plain":
                    t = self._outer([b[:, p] for p in pos], B, self.dev)
                else:
                    e = pos[-1]
                    s0 = max(0, e - W + 1)
                    shot = [b[:, p] for p in pos if p < s0]
                    t = self._outer(shot + [right(e, [p for p in pos if p >= s0])], B, self.dev)
                acc += self._to_pattern_order(Wmat.T @ t, lab, w)
            ys[:, self.offsets[pi]:self.offsets[pi + 1]] = acc.double() / L
        ys[:, -1] = Wmat.sum(0).double()
        return ys

    def symmetrise(self, y):
        """Average y (unnormalised or normalised) over the symmetry group and the chain reflection."""
        if not self.symmetrize:
            return y
        out = y.clone()
        for pi, pat in enumerate(self.patterns):
            o0, o1 = self.offsets[pi], self.offsets[pi + 1]
            mi, src = self._mirror_perm[pi]
            refl = y[..., self.offsets[mi]:self.offsets[mi + 1]][..., src]
            t = 0.5 * (y[..., o0:o1] + refl)
            out[..., o0:o1] = t @ self._Pw[len(pat)].T
        return out

    def matrices(self, y, which="M"):
        """(K, G, G) Hermitian matrices from a normalised y (identity entry 1)."""
        mp = self._mapM if which == "M" else self._mapC
        G = self.G if which == "M" else self.Gc
        vals = mp["coef"] * y.to(torch.complex64)[mp["y"]][None, :]
        out = torch.zeros(self.K, G * G, dtype=torch.complex64, device=self.dev)
        out.index_add_(1, mp["ab"], vals)
        out = out.view(self.K, G, G)
        return 0.5 * (out + out.conj().transpose(-1, -2))

    @torch.no_grad()
    def buffer_grams(self, tok, S, split):
        """C_tr, C_val (and CC_tr, CC_val) from one chunk of samples, split into train/validation halves."""
        B = tok.shape[0]
        n_tr = int(split * B)
        perm = torch.randperm(B, device=self.dev)
        ys = self.pattern_sums(tok, S, parts=[perm[:n_tr], perm[n_tr:]])
        ys = ys / ys[:, -1:]
        ys = self.symmetrise(ys)
        out = {"C_tr": self.matrices(ys[0], "M"), "C_val": self.matrices(ys[1], "M")}
        if self._mapC is not None:
            out["CC_tr"] = self.matrices(ys[0], "C")
            out["CC_val"] = self.matrices(ys[1], "C")
        return out
