"""Momentum-space Gram estimator in O(B L (G K + G^2 R)) instead of O(B L^2 G^2).

The direct estimator (:func:`povm_gs.gram.buffer_statistics`) evaluates the
sample mean of *every* product P_n P_m of two pool operators, whose number
grows as L^2, and then projects onto momenta.  Here we use

    M^(k)_ab = sum_{n in a, m in b} conj(ph_a[k,n]) ph_b[k,m] <P_n P_m>

and split the pairs (n, m) into

* non-overlapping supports: the single-shot estimator of P_n P_m is the
  product s_n(x) s_m(x) of the single-shot values, so their contribution is
  (1/B) sum_x conj(O_a(k,x)) O_b(k,x) with O_a(k,x) = sum_n ph_a[k,n] s_n(x),
  a batched matrix product;
* overlapping supports (|separation| <= ~2R, i.e. O(L R) pairs): the
  single-shot estimator is phase_nm * Q_nm(x) for the reduced Pauli string
  Q_nm, so we add the correction  phase_nm Q_nm(x) - s_n(x) s_m(x).

The result equals the direct estimator to floating-point accuracy (tested in
``tests/test_fastgram.py``) and is differentiable in the sample Bloch vectors,
so it also provides the PSD functional S = sum_k sum_ab Bk_ab M^(k)_ab for the
straight-through gradient and its single-sample values for the score-function
gradient.
"""

from __future__ import annotations

import torch

from .estimators import _block_products


def _values(bloch: torch.Tensor, ids: torch.Tensor, sites_padded, axes_padded) -> torch.Tensor:
    """Single-shot values (B, len(ids)) of the operators ``ids`` (float32; differentiable)."""
    w = (sites_padded[ids] >= 0).sum(1)
    out = torch.ones((bloch.shape[0], ids.numel()), device=bloch.device, dtype=bloch.dtype)
    cols = []
    vals = []
    for wgt in range(1, int(w.max()) + 1 if ids.numel() else 1):
        m = (w == wgt).nonzero().view(-1)
        if m.numel():
            cols.append(m)
            vals.append(_block_products(bloch, sites_padded[ids[m], :wgt].long(), axes_padded[ids[m], :wgt].long()).to(bloch.dtype))
    if cols:
        out = out.index_copy(1, torch.cat(cols), torch.cat(vals, dim=1))
    return out


class FastGram:
    """Pre-computed index structure for one operator pool (built once per run)."""

    def __init__(self, tables: dict, orbits: dict):
        A2_ind, A2_ph = tables["A2_ind"], tables["A2_ph"]
        self.sp, self.ax = tables["sites_padded"], tables["axes_padded"]
        dev = A2_ind.device
        idxs = orbits["idxs_list"]
        self.G = len(idxs)
        self.K = orbits["PHcat"].shape[0]
        Icat = orbits["Icat"].long()
        self.Icat = Icat
        self.group_id = orbits["group_id"].long()
        self.PHcat = orbits["PHcat"].to(torch.complex64)  # (K, S)
        # op id of each pool element (pool[0] is the identity, so P_0 P_n = P_n with phase 1)
        assert bool((A2_ph[0] == 1).all())
        self.member_ids = A2_ind[0, Icat].long()  # (S,)
        S = Icat.numel()
        # position of every pool element inside Icat
        pos = torch.full((A2_ind.shape[0],), -1, dtype=torch.long, device=dev)
        pos[Icat] = torch.arange(S, device=dev)
        # overlapping member pairs: weight(Q_nm) < weight(P_n) + weight(P_m)
        wop = (self.sp >= 0).sum(1)
        w_mem = wop[self.member_ids]  # (S,)
        sub_ids = A2_ind[Icat][:, Icat]  # (S, S) op ids of P_n P_m
        ov = wop[sub_ids.long()] < (w_mem[:, None] + w_mem[None, :])
        pn, pm = ov.nonzero(as_tuple=True)  # positions in Icat
        self.pair_n, self.pair_m = pn, pm
        self.pair_q = sub_ids[pn, pm].long()
        self.pair_ph = A2_ph[Icat[pn], Icat[pm]].to(torch.complex64)
        self.pair_ab = self.group_id[pn] * self.G + self.group_id[pm]
        # per-momentum coefficient of each pair: conj(ph_a[k,n]) ph_b[k,m]
        self.pair_coef = (self.PHcat[:, pn].conj() * self.PHcat[:, pm])  # (K, P)
        self.n_pairs = pn.numel()
        # the corrections are linear in the values of the distinct strings Q and bilinear in
        # the member values: evaluate each distinct Q once per sample and use s^T s / s W s^T instead of
        # materialising (B, n_pairs) arrays.
        self.q_uniq, self.q_inv = torch.unique(self.pair_q, return_inverse=True)
        self.S = S
        self.n_cols = max(int(self.q_uniq.numel()), S)
        # template-wise phases for O_a(k, x) = sum_n ph_a[k, n] s_n(x).  When every orbit has the
        # same length (always the case for L > 2R) Icat is G contiguous blocks of equal length and
        # the map is G small (b x La) @ (La x K) products; otherwise use a dense (S, G) map.
        lens = torch.bincount(self.group_id, minlength=self.G)
        self.uniform = bool((lens == lens[0]).all()) and bool((self.group_id == torch.arange(S, device=dev) // int(lens[0])).all())
        if self.uniform:
            self.La = int(lens[0])
            self.PH_blk = self.PHcat.view(self.K, self.G, self.La)  # (K, G, La)
        else:
            self.PH_full = torch.zeros((self.K, S, self.G), dtype=torch.complex64, device=dev)
            self.PH_full[:, torch.arange(S, device=dev), self.group_id] = self.PHcat

    # ------------------------------------------------------------- amplitudes
    def amplitudes(self, bloch: torch.Tensor):
        """Single-shot member values s (B, S) and momentum amplitudes O (B, K, G)."""
        s = _values(bloch, self.member_ids, self.sp, self.ax)  # (B, S)
        sc = s.to(torch.complex64)
        if self.uniform:
            O = torch.einsum("bgl,kgl->bkg", sc.view(-1, self.G, self.La), self.PH_blk)
        else:
            O = torch.einsum("bs,ksg->bkg", sc, self.PH_full)
        return s, O

    def _pair_correction_values(self, bloch, s):
        """(B, P) single-shot corrections phase*Q(x) - s_n(x) s_m(x)."""
        q = _values(bloch, self.pair_q, self.sp, self.ax).to(torch.complex64)
        return self.pair_ph[None, :] * q - (s[:, self.pair_n] * s[:, self.pair_m]).to(torch.complex64)

    # ------------------------------------------------------------- estimators
    def gram(self, bloch: torch.Tensor, *, chunk: int = 4096, weights: torch.Tensor | None = None) -> torch.Tensor:
        """Sample estimate of M^(k)_ab, shape (K, G, G); identical to the direct estimator.
        ``weights`` (B,), summing to 1, replaces the uniform sample mean (used by the exact tests)."""
        B = bloch.shape[0]
        chunk = self._chunk(chunk)
        dev = bloch.device
        C = torch.zeros((self.K, self.G, self.G), dtype=torch.complex64, device=dev)
        qsum = torch.zeros((self.q_uniq.numel(),), dtype=torch.float64, device=dev)
        SS = torch.zeros((self.S, self.S), dtype=torch.float64, device=dev)
        for b0 in range(0, B, chunk):
            bl = bloch[b0:b0 + chunk]
            s, O = self.amplitudes(bl)
            w = None if weights is None else weights[b0:b0 + chunk]
            Ok = O.permute(1, 0, 2)  # (K, b, G)
            Ow = Ok if w is None else Ok * w.to(torch.complex64)[None, :, None]
            C = C + Ok.conj().transpose(1, 2) @ Ow
            qv = _values(bl, self.q_uniq, self.sp, self.ax).double()
            sd = s.double()
            if w is None:
                qsum += qv.sum(0)
                SS += sd.T @ sd
            else:
                wd = w.double()
                qsum += wd @ qv
                SS += sd.T @ (sd * wd[:, None])
        corr = (self.pair_ph.to(torch.complex128) * qsum[self.q_inv] - SS[self.pair_n, self.pair_m]).to(torch.complex64)
        if weights is None:
            C = C / B
            corr = corr / B
        add = torch.zeros((self.K, self.G * self.G), dtype=torch.complex64, device=bloch.device)
        add.index_add_(1, self.pair_ab, self.pair_coef * corr[None, :])
        C = C + add.view(self.K, self.G, self.G)
        return 0.5 * (C + C.conj().transpose(-1, -2))

    def psd_functional(self, bloch: torch.Tensor, Bk: torch.Tensor, *, per_sample: bool = False):
        """S = Re sum_k sum_ab Bk[k,a,b] M^(k)_ab   (Bk = sum_alpha f conj(v_a) v_b).

        Returns the batch mean (differentiable in ``bloch``) or, with
        ``per_sample=True``, the (B,) single-sample values whose mean is S.
        """
        Bk = Bk.to(torch.complex64)
        Bpair = (Bk.reshape(self.K, -1)[:, self.pair_ab] * self.pair_coef).sum(0)  # (P,)
        # Re sum_p Bpair_p (ph_p Q_p(x) - s_n(x) s_m(x)) = Q(x) . wq - s(x)^T Wss s(x)   (values are real)
        wq = torch.zeros((self.q_uniq.numel(),), dtype=torch.float32, device=Bk.device)
        wq.index_add_(0, self.q_inv, (Bpair * self.pair_ph).real)
        Wss = torch.zeros((self.S, self.S), dtype=torch.float32, device=Bk.device)
        Wss.index_put_((self.pair_n, self.pair_m), Bpair.real, accumulate=True)

        def _vals(bl):
            s, O = self.amplitudes(bl)
            quad = torch.einsum("bka,kac,bkc->b", O.conj(), Bk, O).real  # sum_ab Bk_ab conj(O_a) O_b
            qv = _values(bl, self.q_uniq, self.sp, self.ax)
            val = quad + qv @ wq - ((s @ Wss) * s).sum(1)
            return val

        if not per_sample:
            return _vals(bloch).mean()
        c = self._chunk(4096)
        return torch.cat([_vals(bloch[b0:b0 + c]) for b0 in range(0, bloch.shape[0], c)])

    def psd_functional_grad(self, bloch: torch.Tensor, Bk: torch.Tensor):
        """Gradient of :meth:`psd_functional` (batch mean) with respect to ``bloch``.

        Each sample contributes independently to the mean, so the gradient is
        computed chunk by chunk with bounded memory (the full-batch autograd
        graph holds several (B, n_pairs) tensors, ~30 GB at L=64, B=4000).
        """
        B = bloch.shape[0]
        c = self._chunk(4096)
        grads = []
        for b0 in range(0, B, c):
            leaf = bloch[b0:b0 + c].detach().requires_grad_(True)
            val = self.psd_functional(leaf, Bk, per_sample=True).sum() / B
            (g,) = torch.autograd.grad(val, leaf)
            grads.append(g)
        return torch.cat(grads)

    def _chunk(self, chunk: int, budget: int = 2 ** 27) -> int:
        """Sample-chunk size keeping the (chunk, n_cols) intermediates below ``budget`` elements."""
        return max(16, min(chunk, budget // max(self.n_cols, 1)))

    @staticmethod
    def weights_from_eigs(V: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Bk[k, a, b] = sum_alpha f[k, alpha] conj(V[k, a, alpha]) V[k, b, alpha]."""
        return torch.einsum("kaj,kj,kbj->kab", V.conj(), f.to(V.real.dtype).to(V.dtype), V)
