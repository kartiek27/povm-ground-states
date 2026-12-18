"""Training loop (manuscript Sec. IV) and command-line entry point.

Usage (single GPU or CPU)::

    python -m povm_gs.train --L 32 --J 0.3 0.3 0.3 --h 0 0 0 --tau 4 --s 1

Multi-GPU (data parallel; batch sizes are global and split over ranks)::

    torchrun --nproc_per_node=4 -m povm_gs.train --L 128 ...

One optimisation step
---------------------
1. Buffer step (no gradients).  Draw B = buffer_batch x buffer_chunks samples,
   translate each by a random lattice vector, and estimate all products
   <P_n P_m>; build the momentum Gram matrices M_tr^(k), M_val^(k), the energy
   and the XX/YY/ZZ correlators.
2. Eigen-analysis.  Lowest ``num_eigs`` eigenvectors v of M_tr^(k), validation
   Rayleigh quotients lambda_val = v^dag M_val v, noise scale Q_k, tolerances
   (tau_k, s_k) and Fermi weights f = 1/(1+exp[(lambda_val + tau_k)/s_k]).
   These fix the PSD functional S = sum f v^dag M v, written as a linear
   combination Re sum_p w_p <Q_p> of operator expectation values.
3. Gradient step.  Draw G = grad_batch x grad_chunks fresh samples and form
       g_E  = grad <H>,        g_P = -P grad S,       P = softmax-max of f (Eq. 60)
   either through the straight-through Gumbel samples ('st', paper) or with the
   score-function estimator ('score').  The PSD weight is
   lambda_PSD = lambda_tgt |g_E| / |g_P| (Eq. 59); conflicting components of g_E
   are projected out with strength P (Eq. 61); AdamW update.
4. Logging / checkpointing.  One JSON line per step in ``metrics.jsonl``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .config import TrainConfig, parse_config
from .estimators import exps_for_ids, leave_one_out_baseline, per_sample_costs, per_sample_energy, st_bloch_gradients
from .fastgram import FastGram
from .commgram import CommGram
from .gram import (ToleranceTracker, buffer_statistics, buffer_statistics_fast, lowest_eigenpairs, psd_weights,
                   random_translate)
from .hamiltonians import heisenberg_terms, reference_data
from .model import build_model
from .paulis import (build_momentum_groups_weight2, build_pauli_pool, build_product_tables,
                     expand_momentum_alphas_allk_cached, prepare_orbit_cache)
from .povm import outcomes_to_bloch


# ------------------------------------------------------------------ distributed

def dist_on() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if dist_on() else 0


def world() -> int:
    return dist.get_world_size() if dist_on() else 1


def allreduce_mean_(t: torch.Tensor) -> torch.Tensor:
    if dist_on():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t.div_(world())
    return t


def init_distributed():
    """(rank, world_size, local_rank) from torchrun / MPICH / OpenMPI environment variables."""
    env = os.environ
    for r, w, lr in (("RANK", "WORLD_SIZE", "LOCAL_RANK"), ("PMI_RANK", "PMI_SIZE", "PMI_LOCAL_RANK"),
                     ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK")):
        if r in env and w in env:
            rk, ws, lrk = int(env[r]), int(env[w]), int(env.get(lr, 0))
            break
    else:
        return 0, 1, 0
    env.setdefault("RANK", str(rk)), env.setdefault("WORLD_SIZE", str(ws)), env.setdefault("LOCAL_RANK", str(lrk))
    if ws > 1 and not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(lrk)
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo", init_method="env://")
    return rk, ws, lrk


def log(*a, **k):
    if rank() == 0:
        print(*a, **k, flush=True)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def git_commit() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        pass
    version_file = os.path.join(os.path.dirname(here), "VERSION")  # written when deploying without .git
    if os.path.isfile(version_file):
        return open(version_file).read().strip()
    return "unknown"


# ------------------------------------------------------------------- set-up

def build_problem(cfg: TrainConfig, device):
    """Hamiltonian, operator pool, product tables and translation orbits."""
    h_terms = heisenberg_terms(cfg.L, cfg.J, cfg.h)
    pool = build_pauli_pool(cfg.L, cfg.max_weight, cfg.max_range, h_terms, cfg.h_terms_only, w3_range=cfg.w3_range)
    groups = build_momentum_groups_weight2(pool, cfg.L, max_weight=cfg.max_weight)
    (A2_ind, A2_ph, h_ind, h_val, xx_ind, yy_ind, zz_ind, hsq_ind, hsq_val,
     sites_padded, axes_padded, offsets) = build_product_tables(cfg.L, pool, h_terms)
    tables = {k: v.to(device) for k, v in dict(
        A2_ind=A2_ind.long(), A2_ph=A2_ph, h_ind=h_ind.long(), h_val=h_val, xx_ind=xx_ind.long(),
        yy_ind=yy_ind.long(), zz_ind=zz_ind.long(), hsq_ind=hsq_ind.long(), hsq_val=hsq_val,
        sites_padded=sites_padded, axes_padded=axes_padded, offsets=offsets).items()}
    momenta = torch.tensor(cfg.momenta, device=device)
    idxs_list, PH_list, Icat, group_id, PHcat, allowed = prepare_orbit_cache(groups, momenta, cfg.L, device=device)
    orbits = dict(idxs_list=idxs_list, PH_list=PH_list, Icat=Icat, group_id=group_id, PHcat=PHcat, allowed=allowed)
    return dict(h_terms=h_terms, pool=pool, groups=groups, tables=tables, orbits=orbits, momenta=momenta)


def betas_from_lambda(lam, lo, hi, b_lo, b_hi):
    """AdamW betas interpolated (in log lambda_tgt) between the initial and final values (Sec. IV C 3)."""
    s = (math.log(max(lam, 1e-30)) - math.log(lo)) / (math.log(max(hi, lo * 1.000001)) - math.log(lo))
    s = min(max(s, 0.0), 1.0)
    return b_lo[0] + s * (b_hi[0] - b_lo[0]), b_lo[1] + s * (b_hi[1] - b_lo[1])


def correlation_errors(ref, xx, yy, zz):
    """Mean/max absolute deviation of the full correlation matrices, and of the
    translation-averaged rows C(r) = (1/L) sum_i <O_i O_{i+r}>."""
    out = {}
    for key, M in (("xx", xx), ("yy", yy), ("zz", zz)):
        R = ref[key]
        out[f"{key}_err_mean"] = float(np.mean(np.abs(R - M)))
        out[f"{key}_err_max"] = float(np.max(np.abs(R - M)))
        L = M.shape[0]
        row = np.mean([np.roll(M[i], -i) for i in range(L)], axis=0)
        out[f"{key}_row"] = row.tolist()
        out[f"{key}_row_err_max"] = float(np.max(np.abs(row - np.mean([np.roll(R[i], -i) for i in range(L)], axis=0))))
    return out


# --------------------------------------------------------------------- train

def train(cfg: TrainConfig):
    rk, ws, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)

    if cfg.B % ws or cfg.G % ws or cfg.buffer_batch % ws or cfg.grad_batch % ws:
        raise ValueError("buffer_batch and grad_batch must be divisible by the number of ranks")
    bb_local, gb_local = cfg.buffer_batch // ws, cfg.grad_batch // ws

    run_dir = os.path.join(cfg.out_dir, cfg.run_name or cfg.default_run_name())
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if rk == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**cfg.to_dict(), "world_size": ws, "git_commit": git_commit(),
                       "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}, f, indent=2)
    log(f"run dir: {run_dir}\nconfig: {cfg.to_json()}\nworld size: {ws}, device: {device}, commit: {git_commit()}")

    t0 = time.perf_counter()
    prob = build_problem(cfg, device)
    tables, orbits = prob["tables"], prob["orbits"]
    n_templates = len(prob["groups"])
    num_eigs = min(cfg.num_eigs, n_templates)
    num_ops = tables["sites_padded"].shape[0]
    K = len(cfg.momenta)
    t_setup = time.perf_counter() - t0
    log(f"pool size {len(prob['pool'])}, templates {n_templates}, operator products {num_ops}, "
        f"momenta {K}, setup {t_setup:.1f}s")

    ref = reference_data(cfg.L, cfg.J, cfg.h, cfg.reference_dir) if rk == 0 else None
    if rk == 0:
        log("reference:", ref["source"] if ref else "none", f"E/L = {ref['energy'] / cfg.L:.6f}" if ref else "")

    model = build_model(cfg).to(device)
    if cfg.init_from:
        sd = torch.load(cfg.init_from, map_location=device, weights_only=False)
        model.load_state_dict(load_model_state(sd))
    if dist_on():
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=cfg.betas_init, weight_decay=cfg.weight_decay)
    sampler = torch.compile(model, mode="reduce-overhead", fullgraph=False) if cfg.compile else model
    params = [p for p in model.parameters() if p.requires_grad]

    fg = FastGram(tables, orbits) if cfg.gram == "fast" else None
    if fg is not None:
        log(f"fast Gram estimator: {fg.n_pairs} overlapping member pairs, uniform orbits: {fg.uniform}")
    tracker = ToleranceTracker(cfg, K, num_eigs, n_templates, device, init_from_data=cfg.tol_init_data)
    cg = tracker_c = lambda_tgt_c = None
    if cfg.gs_condition:  # ground-state condition C^(k) >= 0
        if fg is None:
            raise ValueError("gs_condition requires gram='fast'")
        cg = CommGram(prob["pool"], prob["groups"], prob["h_terms"], prob["momenta"], cfg.L, device,
                      max_range=cfg.gs_range if cfg.gs_range > 0 else None)
        num_eigs_c = min(cfg.num_eigs, cg.G)
        tracker_c = ToleranceTracker(cfg, K, num_eigs_c, cg.G, device, init_from_data=True,
                                     tau=cfg.gs_tau if cfg.gs_tau > 0 else None, s=cfg.gs_s if cfg.gs_s > 0 else None)
        lambda_tgt_c = torch.tensor(cfg.gs_lambda_tgt_init if cfg.gs_lambda_tgt_init > 0 else cfg.lambda_tgt_init, device=device)
        log(f"ground-state condition: {cg.G} templates, {cg.n_pairs} overlapping pairs, weight {cfg.gs_weight}")
    wg = None
    if cfg.buffer_estimator == "window":  # exact-window buffer estimator of the constraint matrices (windowgram.py)
        if fg is None or cfg.dilation != "none":
            raise ValueError("--buffer-estimator window needs gram='fast' and dilation='none'")
        from .windowgram import WindowGram
        t_wg = time.perf_counter()
        wg = WindowGram(model, prob, cfg.L, cfg.J, cfg.h, device, with_comm=cg is not None,
                        cg_max_range=cfg.gs_range if cfg.gs_range > 0 else None, W=cfg.window_W, symmetrize=cfg.window_sym)
        if cg is not None:
            assert wg.Gc == cg.G
        log(f"window estimator: W {cfg.window_W}, {len(wg.patterns)} site patterns, {wg.ny} pattern entries, "
            f"symmetry group {len(wg.group)} x reflection, setup {time.perf_counter() - t_wg:.1f}s")
    lambda_tgt = torch.tensor(cfg.lambda_tgt_init, device=device)
    start_step = 0
    resume = cfg.resume
    if resume == "auto":  # latest checkpoint of this run, if any (for chained jobs)
        cks = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("step_") and f.endswith(".pt")) if os.path.isdir(ckpt_dir) else []
        resume = os.path.join(ckpt_dir, cks[-1]) if cks else ""
        log(f"--resume auto: {resume or 'no checkpoint, starting fresh'}")
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(load_model_state(ck))
        opt.load_state_dict(ck["opt"])
        tracker.load_state_dict(ck["tracker"])
        if tracker_c is not None and ck.get("tracker_c") is not None:
            tracker_c.load_state_dict(ck["tracker_c"])
            tracker_c.pending_init = False
        if lambda_tgt_c is not None and ck.get("lambda_tgt_c") is not None:
            lambda_tgt_c = ck["lambda_tgt_c"].to(device)
        lambda_tgt = ck["lambda_tgt"].to(device)
        start_step = ck["step"] + 1
        log(f"resumed from {resume} at step {start_step}")

    @torch.no_grad()
    def buffer(step, n_chunks, T, seed_offset=0):
        acc = None
        for c in range(n_chunks):
            g = torch.Generator(device=device).manual_seed(cfg.seed + 10_000 * step + 101 * c + rk + seed_offset)
            if wg is not None:
                tok, S = wg.sample(bb_local, generator=g)
                bl = outcomes_to_bloch(random_translate(F.one_hot(tok, 4).float()))
                stats = buffer_statistics_fast(bl, tables, fg, cfg.split, batch_chunk=cfg.batch_chunk, grams=False)
                stats.update(wg.buffer_grams(tok, S, cfg.split))
                del S
            else:
                onehot, _ = model.sample(bb_local, device, T=T, generator=g)
                bl = outcomes_to_bloch(random_translate(onehot))
                if fg is None:
                    stats = buffer_statistics(bl, tables, orbits, cfg.split, op_block=cfg.op_block, batch_chunk=cfg.batch_chunk)
                else:
                    stats = buffer_statistics_fast(bl, tables, fg, cfg.split, batch_chunk=cfg.batch_chunk, cg=cg)
            stats = {k: v / n_chunks for k, v in stats.items()}
            acc = stats if acc is None else {k: acc[k] + stats[k] for k in acc}
        for v in acc.values():
            allreduce_mean_(v)
        return acc

    metrics_f = open(os.path.join(run_dir, "metrics.jsonl"), "a") if rk == 0 else None
    wall0 = time.perf_counter()
    last = {}
    stopped_early = False

    for step in range(start_step, cfg.num_steps):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _sync(device)
        ts = time.perf_counter()

        # ---------------------------------------------------------- 1) buffer
        acc = buffer(step, cfg.buffer_chunks, cfg.gumbel_T(step))
        _sync(device)
        t_buffer = time.perf_counter() - ts

        # -------------------------------------------------- 2) eigen-analysis
        te = time.perf_counter()
        with torch.no_grad():
            W, V = lowest_eigenpairs(acc["C_tr"], orbits["allowed"], num_eigs)
            alpha_k = expand_momentum_alphas_allk_cached(V, len(prob["pool"]), orbits["Icat"], orbits["group_id"], orbits["PHcat"], device=device)
            alphas = alpha_k.permute(1, 0, 2).reshape(len(prob["pool"]), -1)  # (M, K*num_eigs), k-major
            lam_tr = W
            lam_val = torch.einsum("lgk,lgh,lhk->lk", V.conj(), acc["C_val"], V).real
            tau_k, s_k, Q = tracker.update(step, lam_tr, lam_val)
            f = 1.0 / (1.0 + torch.exp((lam_val.reshape(-1) + tau_k) / s_k))
            f = torch.nan_to_num(f, nan=0.0)
            if fg is None:
                w_psd = psd_weights(tables["A2_ind"], tables["A2_ph"], alphas * torch.sqrt(f), num_ops)
            else:
                Bk = FastGram.weights_from_eigs(V, f.view(K, num_eigs))
            f_all = f
            if cg is not None:
                Wc, Vc = lowest_eigenpairs(acc["CC_tr"], cg.allowed, num_eigs_c)
                lam_tr_c = Wc
                lam_val_c = torch.einsum("lgk,lgh,lhk->lk", Vc.conj(), acc["CC_val"], Vc).real
                tau_c, s_c, Qc = tracker_c.update(step, lam_tr_c, lam_val_c)
                f_c = torch.nan_to_num(1.0 / (1.0 + torch.exp((lam_val_c.reshape(-1) + tau_c) / s_c)), nan=0.0)
                Bk_c = cfg.gs_weight * FastGram.weights_from_eigs(Vc, f_c.view(K, num_eigs_c))
                f_all = torch.cat([f, f_c])
                violation_c = (torch.logsumexp(20.0 * f_c, dim=0) / 20.0).clamp(max=0.95)
            # with the ground-state condition, each constraint has its own violation measure and controller
            violation = (torch.logsumexp(20.0 * (f if cg is not None else f_all), dim=0) / 20.0).clamp(max=0.95)
            pf = violation
            pfc = violation_c if cg is not None else None
        _sync(device)
        t_eig = time.perf_counter() - te

        # ---------------------------------------------------- 3) gradient step
        tg = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        legacy_total = None
        lambda_pos = None
        grad_ratio = gnorm_E = gnorm_P = None
        for mb in range(cfg.grad_chunks):
            g = torch.Generator(device=device).manual_seed(cfg.seed + 50_000 * step + 500 * mb + rk)
            if cfg.grad_estimator == "st":
                onehot, _ = sampler.sample(gb_local, device, T=cfg.gumbel_T(step), straight_through=True, generator=g)
                bloch = outcomes_to_bloch(random_translate(onehot))
                if fg is None:
                    gS, gE, _, _ = st_bloch_gradients(bloch, w_psd, tables["h_ind"], tables["h_val"], tables["sites_padded"],
                                                      tables["axes_padded"], tables["offsets"],
                                                      op_block=cfg.op_block_grad, batch_chunk=cfg.batch_chunk_grad)
                else:
                    gS = fg.psd_functional_grad(bloch, Bk)
                    if cg is not None:
                        gPc = -pfc * cg.functional_grad(bloch, Bk_c)
                    leaf = bloch.detach().requires_grad_(True)
                    E_mb = torch.dot(tables["h_val"], exps_for_ids(leaf, tables["h_ind"], tables["sites_padded"], tables["axes_padded"]))
                    (gE,) = torch.autograd.grad(E_mb, leaf)
                gP = -pf * gS
                nE, nP = torch.norm(gE), torch.norm(gP)
                if cg is not None:
                    nPc = torch.norm(gPc)
            else:
                with torch.no_grad():
                    onehot, tokens = sampler.sample(gb_local, device, generator=g)
                    bloch = outcomes_to_bloch(random_translate(onehot))
                    if fg is None:
                        s_x, e_x = per_sample_costs(bloch, w_psd, tables["h_ind"], tables["h_val"], tables["sites_padded"],
                                                    tables["axes_padded"], tables["offsets"],
                                                    op_block=cfg.op_block_grad, batch_chunk=cfg.batch_chunk_grad)
                    else:
                        s_x = fg.psd_functional(bloch, Bk, per_sample=True).double()
                        if cg is not None:
                            sc_x = cg.functional(bloch, Bk_c, per_sample=True).double()
                        e_x = per_sample_energy(bloch, tables["h_ind"], tables["h_val"], tables["sites_padded"], tables["axes_padded"])
                    aE = (e_x - leave_one_out_baseline(e_x)).float()
                    aP = (-pf.double() * (s_x - leave_one_out_baseline(s_x))).float()
                logp = model.log_prob(tokens)
                gE = torch.autograd.grad((aE * logp).mean(), params, retain_graph=True)
                if cg is not None:
                    aPc = (-pfc.double() * (sc_x - leave_one_out_baseline(sc_x))).float()
                    gPc = torch.autograd.grad((aPc * logp).mean(), params, retain_graph=True)
                    nPc = torch.sqrt(sum((x * x).sum() for x in gPc))
                gP = torch.autograd.grad((aP * logp).mean(), params)
                nE = torch.sqrt(sum((x * x).sum() for x in gE))
                nP = torch.sqrt(sum((x * x).sum() for x in gP))

            if mb == 0:  # set lambda_PSD and the optimiser betas from the first chunk (as in the paper)
                ratio = (nP / (nE + 1e-12)).detach().clone()
                allreduce_mean_(ratio)
                err = violation - cfg.violation_target
                lambda_tgt = (lambda_tgt * torch.exp(cfg.lambda_up * torch.relu(err) - cfg.lambda_down * torch.relu(-err))).clamp(max=cfg.lambda_tgt_max)
                lambda_pos = (lambda_tgt / (ratio + 1e-12)).clamp(min=cfg.lambda_min, max=cfg.lambda_max)
                b1, b2 = betas_from_lambda(float(lambda_tgt), cfg.lambda_tgt_init, cfg.lambda_tgt_max, cfg.betas_init, cfg.betas_final)
                for grp in opt.param_groups:
                    grp["betas"] = (b1, b2)
                grad_ratio, gnorm_E, gnorm_P = float(ratio), float(nE), float(nP)
                if cg is not None:  # second controller for the ground-state condition
                    ratio_c = (nPc / (nE + 1e-12)).detach().clone()
                    allreduce_mean_(ratio_c)
                    vt_c = cfg.gs_violation_target if cfg.gs_violation_target > 0 else cfg.violation_target
                    err_c = violation_c - vt_c
                    lambda_tgt_c = (lambda_tgt_c * torch.exp(cfg.lambda_up * torch.relu(err_c) - cfg.lambda_down * torch.relu(-err_c))
                                    ).clamp(max=cfg.gs_lambda_tgt_max)
                    lambda_c = (lambda_tgt_c / (ratio_c + 1e-12)).clamp(min=cfg.lambda_min, max=cfg.lambda_max)
                    grad_ratio_c = float(ratio_c)
            if cfg.grad_estimator == "st" and cg is not None:
                gPt = lambda_pos * gP + lambda_c * gPc
                if cfg.pcgrad and cfg.proj_mode == "combined":  # project gE against the combined penalty direction
                    dot = gE.reshape(-1) @ gPt.reshape(-1)
                    if dot < 0:
                        gE = gE - torch.maximum(pf, pfc) * dot / (torch.norm(gPt) ** 2 + 1e-12) * gPt
                elif cfg.pcgrad and cfg.proj_mode == "separate":  # against each penalty direction in turn
                    for d_, v_ in ((gP, pf), (gPc, pfc)):
                        dot = gE.reshape(-1) @ d_.reshape(-1)
                        if dot < 0:
                            gE = gE - v_ * dot / (torch.norm(d_) ** 2 + 1e-12) * d_
                total = (gE + gPt) / cfg.grad_chunks
                torch.autograd.backward(bloch, total)
            elif cfg.grad_estimator == "st":
                if cfg.pcgrad:
                    dot = gE.reshape(-1) @ gP.reshape(-1)
                    if dot < 0:
                        gE = gE - pf * dot / (nP ** 2 + 1e-12) * gP
                total = (gE + lambda_pos * gP) / cfg.grad_chunks
                if cfg.legacy_accumulation:
                    legacy_total = total if legacy_total is None else legacy_total + total
                    total = legacy_total
                torch.autograd.backward(bloch, total)
            elif cg is not None:
                gPt = [lambda_pos * a + lambda_c * b for a, b in zip(gP, gPc)]
                if cfg.pcgrad and cfg.proj_mode == "combined":
                    dot = sum((a * b).sum() for a, b in zip(gE, gPt))
                    if dot < 0:
                        c = torch.maximum(pf, pfc) * dot / (sum((x * x).sum() for x in gPt) + 1e-12)
                        gE = [a - c * b for a, b in zip(gE, gPt)]
                elif cfg.pcgrad and cfg.proj_mode == "separate":
                    for d_, v_ in ((gP, pf), (gPc, pfc)):
                        dot = sum((a * b).sum() for a, b in zip(gE, d_))
                        if dot < 0:
                            c = v_ * dot / (sum((x * x).sum() for x in d_) + 1e-12)
                            gE = [a - c * b for a, b in zip(gE, d_)]
                for p, a, b in zip(params, gE, gPt):
                    upd = (a + b) / cfg.grad_chunks
                    p.grad = upd if p.grad is None else p.grad + upd
            else:
                if cfg.pcgrad:
                    dot = sum((a * b).sum() for a, b in zip(gE, gP))
                    if dot < 0:
                        c = pf * dot / (nP ** 2 + 1e-12)
                        gE = [a - c * b for a, b in zip(gE, gP)]
                for p, a, b in zip(params, gE, gP):
                    upd = (a + lambda_pos * b) / cfg.grad_chunks
                    p.grad = upd if p.grad is None else p.grad + upd

        if dist_on():
            for p in params:
                if p.grad is not None:
                    allreduce_mean_(p.grad)
        torch.nn.utils.clip_grad_norm_(params, max_norm=cfg.grad_clip)
        opt.step()
        for grp in opt.param_groups:
            grp["lr"] /= cfg.lr_decay
        _sync(device)
        t_grad = time.perf_counter() - tg
        t_step = time.perf_counter() - ts

        # ------------------------------------------------------------ 4) log
        if rk == 0:
            E = float(acc["energy"])
            rec = {
                "step": step, "t_step": t_step, "t_buffer": t_buffer, "t_eig": t_eig, "t_grad": t_grad,
                "wall": time.perf_counter() - wall0,
                "peak_mem_GB": torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == "cuda" else 0.0,
                "E_per_site": E / cfg.L, "varH_per_site": float(acc["H2"] - acc["energy"] ** 2) / cfg.L,
                "lam_val_min": float(torch.nan_to_num(lam_val, nan=1e9).min()), "lam_tr_min": float(torch.nan_to_num(lam_tr, nan=1e9).min()),
                "Q_mean": float(Q.mean()), "violation": float(violation), "f_max": float(f.max()),
                "lambda_tgt": float(lambda_tgt), "lambda_psd": float(lambda_pos), "grad_ratio": grad_ratio,
                "gnorm_E": gnorm_E, "gnorm_P": gnorm_P, "lr": opt.param_groups[0]["lr"], "gumbel_T": cfg.gumbel_T(step),
            }
            if cg is not None:
                rec.update(violation_c=float(violation_c), lambda_tgt_c=float(lambda_tgt_c), lambda_c=float(lambda_c),
                           grad_ratio_c=grad_ratio_c,
                           lamC_val_min=float(torch.nan_to_num(lam_val_c, nan=1e9).min()),
                           lamC_tr_min=float(torch.nan_to_num(lam_tr_c, nan=1e9).min()),
                           QC_mean=float(Qc.mean()), fC_max=float(f_c.max()))
            if ref is not None:
                rec["E_exact_per_site"] = ref["energy"] / cfg.L
                rec["dE_per_site"] = rec["E_per_site"] - rec["E_exact_per_site"]
                errs = correlation_errors(ref, acc["xx"].cpu().numpy(), acc["yy"].cpu().numpy(), acc["zz"].cpu().numpy())
                rec.update({k: v for k, v in errs.items() if not k.endswith("_row")})
                if step % cfg.log_every == 0 or step == cfg.num_steps - 1:  # full correlation profile
                    rec["xx_row"] = [round(v, 5) for v in errs["xx_row"]]
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
            if step % cfg.log_every == 0 or step == cfg.num_steps - 1:
                msg = (f"step {step:5d}  E/L {rec['E_per_site']:+.5f}" + (f"  dE/L {rec['dE_per_site']:+.2e}" if ref else "")
                       + f"  lam_min {rec['lam_val_min']:+.2e}" + (f"  lamC_min {rec['lamC_val_min']:+.2e}" if cg is not None else "")
                       + f"  P {rec['violation']:.3f}  lam_tgt {rec['lambda_tgt']:.3f}"
                       + (f"  PC {rec['violation_c']:.3f}  lam_tgtC {rec['lambda_tgt_c']:.3f}" if cg is not None else "")
                       + (f"  maxerr xx/yy/zz {rec['xx_err_max']:.3f}/{rec['yy_err_max']:.3f}/{rec['zz_err_max']:.3f}" if ref else "")
                       + f"  t {t_step:.2f}s (buf {t_buffer:.2f}, eig {t_eig:.2f}, grad {t_grad:.2f})  mem {rec['peak_mem_GB']:.1f}GB")
                log(msg)
            last = {"acc": acc, "lam_val": lam_val, "lam_tr": lam_tr, "Q": Q}

        out_of_time = cfg.max_minutes > 0 and (time.perf_counter() - wall0) / 60 > cfg.max_minutes
        if dist_on():
            flag = torch.tensor(float(out_of_time), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            out_of_time = bool(flag.item())
        final = step == cfg.num_steps - 1 or out_of_time
        if rk == 0 and ((step + 1) % cfg.ckpt_every == 0 or final):
            save_checkpoint(os.path.join(ckpt_dir, f"step_{step:05d}.pt"), cfg, model, opt, tracker, lambda_tgt, step, last, ref,
                            extra={"tracker_c": tracker_c.state_dict() if tracker_c is not None else None,
                                   "lambda_tgt_c": lambda_tgt_c})
        if out_of_time and step < cfg.num_steps - 1:
            log(f"stopping at step {step}: max_minutes={cfg.max_minutes} reached")
            stopped_early = True
            break

    # ------------------------------------------------------- final evaluation
    # The last iterate, evaluated on eval_chunks fresh buffer chunks (written to final_eval.json).
    if not stopped_early and start_step < cfg.num_steps and cfg.eval_chunks > 0:
        ev = buffer(cfg.num_steps, cfg.eval_chunks, cfg.gumbel_T_final, seed_offset=7_777_777)
        if rk == 0:
            r = {"E_per_site": float(ev["energy"]) / cfg.L, "varH_per_site": float(ev["H2"] - ev["energy"] ** 2) / cfg.L,
                 "lam_min": float(min(torch.linalg.eigvalsh(ev["C_val"][kk]).min() for kk in range(K)))}
            if cg is not None:
                r["lamC_min"] = float(min(torch.linalg.eigvalsh(ev["CC_val"][kk]).min() for kk in range(K)))
            if ref is not None:
                r["dE_per_site"] = r["E_per_site"] - ref["energy"] / cfg.L
                r.update(correlation_errors(ref, ev["xx"].cpu().numpy(), ev["yy"].cpu().numpy(), ev["zz"].cpu().numpy()))
            log(f"final eval: E/L {r['E_per_site']:+.5f}" + (f"  dE/L {r['dE_per_site']:+.2e}  xx err mean/max "
                f"{r['xx_err_mean']:.4f}/{r['xx_err_max']:.4f}" if ref is not None else ""))
            with open(os.path.join(run_dir, "final_eval.json"), "w") as fh:
                json.dump(r, fh, indent=1)

    if metrics_f:
        metrics_f.close()
    if dist_on():
        dist.barrier()
        dist.destroy_process_group()


def load_model_state(ck: dict) -> dict:
    """Model state dict from a new-style checkpoint (key 'model') or a paper-run checkpoint (key 'gen')."""
    sd = ck["model"] if "model" in ck else ck["gen"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    sd.pop("povm_vecs", None)
    return sd


def save_checkpoint(path, cfg, model, opt, tracker, lambda_tgt, step, last, ref, extra=None):
    acc = last.get("acc", {})
    ck = {
        "model": model.state_dict(), "opt": opt.state_dict(), "tracker": tracker.state_dict(),
        "lambda_tgt": lambda_tgt, "step": step, "config": cfg.to_dict(), "git_commit": git_commit(),
        "buffer": {k: v.detach().cpu() for k, v in acc.items()},
        "lam_val": last.get("lam_val").cpu() if "lam_val" in last else None,
        "lam_tr": last.get("lam_tr").cpu() if "lam_tr" in last else None,
        "Q": last.get("Q").cpu() if "Q" in last else None,
        "reference": ref,
        **(extra or {}),
    }
    torch.save(ck, path)
    print(f"saved {path}", flush=True)


def main(argv=None):
    cfg = parse_config(argv)
    train(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
