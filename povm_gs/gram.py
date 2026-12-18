"""Momentum-resolved Gram matrices and the PSD penalty (manuscript Sec. IV B 2-4).

For templates {P_a} (translation orbits of the operator pool) and momenta k,

    O_a(k) = sum_i ph_a[k, i] P_a(x_i),           M^(k)_ab = < O_a(k)^dag O_b(k) >,

and positivity of rho implies M^(k) >= 0 for every k.  M^(k) is assembled from
the expectation values of the products P_n P_m (one table lookup per entry),
so one pass over the buffer samples yields all momenta at once.

Noise handling (Sec. IV B 3): the buffer is split into 'training' and
'validation' halves; eigenvectors v come from M_tr and the eigenvalues used
for the penalty are the validation Rayleigh quotients
lambda_val = v^dag M_val v, which removes the downward bias of the smallest
eigenvalues of a noisy matrix.  |lambda_tr - lambda_val| measures the noise.

Penalty (Eqs. 55-57, with the sign corrected):

    L_PSD = - sum_{k, alpha} f(lambda_val) v^dag M_grad v,
    f(lambda) = 1 / (1 + exp[(lambda + tau_k) / s_k]),
    tau_k = tau * Q_k,  s_k = s * Q_k,  Q_k = 65% quantile of |lambda_tr - lambda_val| at momentum k.

Minimising L_PSD *raises* the Rayleigh quotients of the (nearly) violating
directions.  The manuscript's Eq. (55) is missing the overall minus sign;
the code has always carried it (it multiplies the PSD gradient by
-violation, see :mod:`povm_gs.train`).
"""

from __future__ import annotations

import math

import torch

from .estimators import compute_exps_trainval


def random_translate(onehot: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply an independent random cyclic translation to every sample ``(B, L, K)``.

    The model is not explicitly translation invariant (it sees the site index
    through the parity/Fourier stream); translating the samples makes every
    estimated expectation value that of the translation-averaged state
    rho_bar = (1/L) sum_n T^n rho T^-n, which is translation invariant and has
    the same energy for a translation-invariant H.  Gradients flow through the
    gather unchanged.
    """
    B, L, C = onehot.shape
    shifts = torch.randint(0, L, (B,), device=onehot.device, generator=generator)
    idx = (torch.arange(L, device=onehot.device)[None, :] - shifts[:, None]) % L
    return torch.gather(onehot, 1, idx.unsqueeze(-1).expand(-1, -1, C))


def gram_allk(
    Afull: torch.Tensor,
    idxs_list: list[torch.Tensor],
    PH_list: list[torch.Tensor],
    Icat: torch.Tensor,
    group_id: torch.Tensor,
    PHcat: torch.Tensor,
) -> torch.Tensor:
    """Project the pool Gram matrix ``Afull[n, m] = <P_n P_m>`` onto all momenta.

    Returns ``C`` with shape ``(K, G, G)``: ``C[k, a, b] = <O_a(k)^dag O_b(k)>``.
    One loop over the G templates; everything else is batched.
    """
    K = PHcat.shape[0]
    Gn = len(idxs_list)
    C = torch.empty((K, Gn, Gn), dtype=torch.complex64, device=Afull.device)
    gid = group_id.view(1, -1).expand(K, -1)
    for b in range(Gn):
        Tb = Afull[:, idxs_list[b]] @ PH_list[b].transpose(0, 1)  # (M, K)
        vals = PHcat.conj() * Tb[Icat, :].transpose(0, 1)  # (K, S)
        out = torch.zeros((K, Gn), dtype=torch.complex64, device=Afull.device)
        out.scatter_add_(1, gid, vals)
        C[:, :, b] = out
    return 0.5 * (C + C.conj().transpose(-1, -2))


@torch.no_grad()
def buffer_statistics(bloch: torch.Tensor, tables: dict, orbits: dict, split: float, *, op_block: int, batch_chunk: int):
    """All buffer-side statistics for one chunk of samples.

    Returns a dict with the training/validation Gram matrices ``C_tr, C_val``
    of shape (K, G, G), the energy, H^2 (for the variance), and the XX/YY/ZZ
    correlation matrices; the scalar/vector statistics use the whole chunk.
    """
    B = bloch.shape[0]
    perm = torch.randperm(B, device=bloch.device)
    bloch = bloch[perm].contiguous()
    n_train = int(split * B)
    ex_tr, ex_val = compute_exps_trainval(
        bloch, tables["sites_padded"], tables["axes_padded"], tables["offsets"], n_train,
        op_block=op_block, batch_chunk=batch_chunk,
    )
    ex = split * ex_tr + (1.0 - split) * ex_val
    out = {
        "energy_terms": tables["h_val"] * ex[tables["h_ind"]],
        "H2": torch.sum(tables["hsq_val"] * ex[tables["hsq_ind"]]),
        "xx": ex[tables["xx_ind"]],
        "yy": ex[tables["yy_ind"]],
        "zz": ex[tables["zz_ind"]],
    }
    out["energy"] = out["energy_terms"].sum()
    args = (orbits["idxs_list"], orbits["PH_list"], orbits["Icat"], orbits["group_id"], orbits["PHcat"])
    out["C_tr"] = gram_allk(ex_tr[tables["A2_ind"]] * tables["A2_ph"], *args)
    out["C_val"] = gram_allk(ex_val[tables["A2_ind"]] * tables["A2_ph"], *args)
    return out


def buffer_statistics_fast(bloch: torch.Tensor, tables: dict, fg, split: float, *, batch_chunk: int = 4096, cg=None,
                           grams: bool = True):
    """Same outputs as :func:`buffer_statistics`, with the Gram matrices from :class:`povm_gs.fastgram.FastGram`."""
    from .estimators import exps_for_ids

    B = bloch.shape[0]
    perm = torch.randperm(B, device=bloch.device)
    bloch = bloch[perm].contiguous()
    n_train = int(split * B)
    sp, ax = tables["sites_padded"], tables["axes_padded"]

    def ex(ids, part):
        return exps_for_ids(part, ids, sp, ax, batch_chunk=batch_chunk)

    out = {}
    for key, ids in (("energy_terms", tables["h_ind"]), ("hsq", tables["hsq_ind"]), ("xx", tables["xx_ind"]),
                     ("yy", tables["yy_ind"]), ("zz", tables["zz_ind"])):
        v = split * ex(ids.reshape(-1), bloch[:n_train]) + (1.0 - split) * ex(ids.reshape(-1), bloch[n_train:])
        out[key] = v.view(ids.shape)
    out["energy_terms"] = tables["h_val"] * out["energy_terms"]
    out["energy"] = out["energy_terms"].sum()
    out["H2"] = torch.sum(tables["hsq_val"] * out.pop("hsq"))
    if not grams:  # constraint matrices supplied by another estimator (windowgram)
        return out
    out["C_tr"] = fg.gram(bloch[:n_train], chunk=batch_chunk)
    out["C_val"] = fg.gram(bloch[n_train:], chunk=batch_chunk)
    if cg is not None:  # ground-state condition
        out["CC_tr"] = cg.gram(bloch[:n_train], chunk=batch_chunk)
        out["CC_val"] = cg.gram(bloch[n_train:], chunk=batch_chunk)
    return out


def lowest_eigenpairs(Ck: torch.Tensor, allowed: torch.Tensor, num_eigs: int):
    """Lowest ``num_eigs`` eigenpairs of each momentum block, restricted to the
    templates that exist at that momentum (``allowed[k]``).  Diagonalisation in
    complex128.  Returns ``W (K, num_eigs)`` (NaN-padded) and ``V (K, G, num_eigs)``.
    """
    K, Gn, _ = Ck.shape
    V = torch.zeros((K, Gn, num_eigs), device=Ck.device, dtype=Ck.dtype)
    W = torch.full((K, num_eigs), float("nan"), device=Ck.device, dtype=torch.float32)
    for kk in range(K):
        keep = allowed[kk].nonzero(as_tuple=False).view(-1)
        if keep.numel() == 0:
            continue
        w, v = torch.linalg.eigh(Ck[kk][keep][:, keep].to(torch.complex128))
        n = min(num_eigs, v.shape[1])
        W[kk, :n] = w[:n].real.to(torch.float32)
        V[kk, keep, :n] = v[:, :n].to(torch.complex64)
    return W, V


@torch.no_grad()
def psd_weights(A_ind: torch.Tensor, A_ph: torch.Tensor, alpha: torch.Tensor, num_ops: int) -> torch.Tensor:
    """Per-operator weights w[p] with  sum_a alpha_a^dag M alpha_a = Re sum_p w[p] <Q_p>.

    ``alpha`` is (M, n_vec): the eigenvectors expanded to the full pool and
    already multiplied by sqrt(f).  With these weights the PSD functional is
    *linear* in the expectation values, which is what makes the block-wise
    gradient and the score-function estimator possible.
    """
    A_ind = A_ind.to(alpha.device, torch.long)
    A_ph = A_ph.to(alpha.device, torch.complex64)
    Bmat = alpha.conj() @ alpha.T
    w = torch.zeros((num_ops,), dtype=torch.complex64, device=alpha.device)
    w.index_add_(0, A_ind.reshape(-1), (Bmat * A_ph).reshape(-1))
    return w


class ToleranceTracker:
    """Momentum-dependent tolerances tau_k, s_k of Eq. (57), exactly as used for the paper.

    * Q_k is the ``quantile`` (default 65%) of |lambda_tr - lambda_val| pooled
      over the ``num_eigs`` lowest modes at momentum k and the last ``window``
      steps.
    * tau_k = tau * Q_k and s_k = s * Q_k.
    * Until ``freeze_frac * num_steps`` the tolerances may change by at most
      ``rate`` (4%) per step (larger moves are replaced by a 1% move); after
      that they are frozen.  This damps feedback between the tolerance and the
      state being optimised.
    * The window is initialised with the random-matrix estimate
      3^w sqrt(G) / sqrt(min(split, 1-split) B).
    """

    def __init__(self, cfg, K: int, num_eigs: int, n_templates: int, device, *, init_from_data: bool = False,
                 tau: float | None = None, s: float | None = None):
        self.cfg = cfg
        self.tau = cfg.tau if tau is None else tau  # own tolerance multipliers (ground-state condition)
        self.s = cfg.s if s is None else s
        init = (3 ** cfg.max_weight) * math.sqrt(n_templates) / math.sqrt(min(cfg.split, 1 - cfg.split) * cfg.B)
        self.deltas = init * torch.ones((cfg.tol_window, K, num_eigs), device=device)
        self.prev = None
        self.num_eigs = num_eigs
        # for matrices without a random-matrix estimate (ground-state condition): fill the
        # window with the first measured |lambda_tr - lambda_val| instead.
        self.pending_init = init_from_data

    def update(self, step: int, lam_tr: torch.Tensor, lam_val: torch.Tensor):
        """lam_tr, lam_val: (K, num_eigs).  Returns per-mode (tau_k, s_k) of shape (K*num_eigs,)."""
        cfg = self.cfg
        d = torch.abs(lam_val - lam_tr)
        if self.pending_init:
            self.deltas = d.unsqueeze(0).repeat(self.deltas.shape[0], 1, 1)
            self.pending_init = False
        self.deltas = torch.cat((self.deltas, d.unsqueeze(0)), 0)[1:]
        K = d.shape[0]
        Q = torch.nanquantile(self.deltas.transpose(-2, -1).reshape(-1, K), q=cfg.tol_quantile, dim=0)
        s_k, t_k = self.s * Q, self.tau * Q
        if self.prev is not None:
            t_prev, s_prev = self.prev
            if step < cfg.tol_freeze_frac * cfg.num_steps:
                r = cfg.tol_rate_limit
                t_k = torch.where(t_k > (1 + r) * t_prev, 1.01 * t_prev, t_k)
                t_k = torch.where(t_k < (1 - r) * t_prev, 0.99 * t_prev, t_k)
                s_k = torch.where(s_k > (1 + r) * s_prev, 1.01 * s_prev, s_k)
                s_k = torch.where(s_k < (1 - r) * s_prev, 0.99 * s_prev, s_k)
            else:
                t_k, s_k = t_prev, s_prev
        self.prev = (t_k, s_k)
        return (torch.repeat_interleave(t_k, self.num_eigs), torch.repeat_interleave(s_k, self.num_eigs), Q)

    def state_dict(self):
        return {"deltas": self.deltas, "prev": self.prev}

    def load_state_dict(self, d):
        self.deltas = d["deltas"]
        self.prev = d["prev"]
