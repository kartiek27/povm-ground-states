"""Training configuration.

Every knob of the training procedure lives in :class:`TrainConfig`.  The
defaults are the settings of the manuscript (weight-2 constraints, fast Gram
estimator, straight-through gradients, adaptive PSD weight with gradient
projection); optional extensions (weight-3 templates, the ground-state
condition, the exact-window buffer estimator, other architectures) are off by
default.

Each field carries a ``help`` string, and :func:`build_arg_parser` turns the
dataclass into a command-line interface automatically, e.g.::

    python -m povm_gs.train --L 32 --J 0.3 0.3 0.3 --h 0 0 0 --tau 4.0

Notation used throughout (matches the manuscript, Sec. IV):

* ``B``      buffer batch  = ``buffer_batch * buffer_chunks`` samples, used
             (without gradients) to build the Gram matrices M^(k).
* ``G``      gradient batch = ``grad_batch * grad_chunks`` samples, used to
             form the gradients of the loss.
* ``tau, s`` tolerance offset and width of the Fermi-function PSD penalty,
             both in units of the 65% quantile of the train/validation
             eigenvalue differences Delta lambda (Eq. 57).  In the old
             scripts these were called ``K_TOL_FACTOR`` and ``S_TOL_FACTOR``.
* ``T``      Gumbel-softmax temperature (Sec. IV C 2).  In the old scripts this
             was confusingly called ``tau_schedule``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import Any


def _f(default, help: str, **kw):
    """Dataclass field with an attached help string (used for the CLI)."""
    if isinstance(default, (list, tuple, dict)):
        return field(default_factory=lambda d=default: type(d)(d), metadata={"help": help, **kw})
    return field(default=default, metadata={"help": help, **kw})


@dataclass
class TrainConfig:
    # ------------------------------------------------------------------ system
    L: int = _f(32, "Number of qubits (periodic chain).")
    J: tuple = _f((0.3, 0.3, 0.3), "Nearest-neighbour couplings (Jx, Jy, Jz) of sum_i J_a s^a_i s^a_{i+1} (Pauli units).", nargs=3, type=float)
    h: tuple = _f((0.0, 0.0, 0.0), "Uniform fields (hx, hy, hz) of sum_i h_a s^a_i (Pauli units).", nargs=3, type=float)

    # ------------------------------------------------------------- constraints
    max_weight: int = _f(2, "Maximum Pauli weight w of the Gram-matrix templates (1, 2, or 3).")
    max_range: int = _f(2, "Maximum range R: largest separation between the two sites of a weight-2 template. "
                           "R=1 gives 3+9=12 templates, R=2 gives 3+18=21, R=4 gives 3+36=39 (fewer at L=2R).")
    w3_range: int = _f(2, "Maximum ring span of weight-3 templates (max_weight=3); 2 = contiguous triples "
                          "only (R=2 pairs + triples = 48 templates).")
    gs_condition: bool = _f(False, "Also impose the ground-state condition C^(k)_ab = <A_a^dag [H, A_b]> >= 0 "
                                   "on the weight<=2, range<=max_range templates (own eigen-analysis and tolerances).")
    gs_range: int = _f(0, "Range of the weight-2 templates in the ground-state condition (0 = max_range). "
                          "Use 2 with --max-range 3 for the 57-template set (as in the SDP).")
    gs_tau: float = _f(0.0, "Tolerance offset tau for the ground-state condition (0 = tau).")
    gs_s: float = _f(0.0, "Tolerance width s for the ground-state condition (0 = s).")
    gs_lambda_tgt_max: float = _f(1.4, "Upper bound of the ground-state-condition controller's lambda_tgt "
                                       "(its penalty gradient is at most this times the energy gradient).")
    gs_violation_target: float = _f(0.0, "Violation target of the ground-state-condition controller (0 = violation_target).")
    gs_lambda_tgt_init: float = _f(0.0, "Initial lambda_tgt of the ground-state-condition controller (0 = lambda_tgt_init).")
    gs_weight: float = _f(1.0, "Weight of the ground-state-condition penalty relative to the Gram PSD penalty.")
    h_terms_only: bool = _f(False, "If set, the operator pool contains only weight-1 Paulis and the Hamiltonian terms.")
    num_eigs: int = _f(20, "Number of lowest eigenvectors per momentum sector that enter the PSD penalty.")
    tau: float = _f(1.0, "Tolerance offset tau of Eq. (57), in units of the 65%% quantile of Delta lambda.")
    s: float = _f(1.0, "Tolerance width s of Eq. (57), in units of the 65%% quantile of Delta lambda.")
    tol_quantile: float = _f(0.65, "Quantile of |lambda_tr - lambda_val| used as the noise scale (Eq. 57).")
    tol_window: int = _f(10, "Number of past steps pooled when computing the noise quantile.")
    tol_rate_limit: float = _f(0.04, "Before the tolerance freeze, the tolerance may change by at most this fraction per step.")
    tol_freeze_frac: float = _f(0.5, "Tolerances are frozen after this fraction of the training steps.")
    split: float = _f(0.5, "Fraction of the buffer batch used for the 'training' Gram matrix; the rest is 'validation'.")

    # ------------------------------------------------------------------ model
    d_model: int = _f(72, "GRU hidden size.")
    n_layers: int = _f(2, "Number of stacked GRU layers in each stream (N_L in the manuscript).")
    pos_encoding: str = _f("parity", "Site information fed to the second stream: 'none' (single uniform stream), "
                                     "'parity' (paper: (-1)^j), or 'fourier': cos/sin(2 pi m j / L) for "
                                     "m = 1..fourier_modes, which needs no prior knowledge of the ordering wave-vector.",
                           choices=["none", "parity", "fourier"])
    fourier_modes: int = _f(0, "Number of Fourier modes for pos_encoding='fourier' (0 = all, i.e. m=1..L/2).")
    dilation: str = _f("none", "Dilation of the stacked GRU layers: 'none' (paper), or 'exp' (d_l = 2^(l-1)).",
                       choices=["none", "exp"])
    parity_gate_bias: float = _f(0.0, "Initial bias of the gate that mixes the second stream into the first.")

    # ----------------------------------------------------------- optimisation
    num_steps: int = _f(1000, "Number of optimisation steps.")
    buffer_batch: int = _f(16_000, "Samples per buffer chunk (no gradients).")
    buffer_chunks: int = _f(8, "Number of buffer chunks; B = buffer_batch * buffer_chunks.")
    grad_batch: int = _f(4_000, "Samples per gradient chunk.")
    grad_chunks: int = _f(4, "Number of gradient chunks; G = grad_batch * grad_chunks.")
    lr: float = _f(2e-3, "Initial AdamW learning rate.")
    lr_decay: float = _f(1.005, "The learning rate is divided by this factor after every step.")
    weight_decay: float = _f(1e-3, "AdamW weight decay.")
    betas_init: tuple = _f((0.7, 0.9), "AdamW (beta1, beta2) at the start of training.", nargs=2, type=float)
    betas_final: tuple = _f((0.95, 0.99), "AdamW (beta1, beta2) once lambda_tgt reaches lambda_tgt_max.", nargs=2, type=float)
    grad_clip: float = _f(1.0, "Global gradient-norm clip.")
    lambda_tgt_init: float = _f(0.99, "Initial target ratio lambda_tgt of PSD to energy gradient norms (Eq. 59).")
    lambda_tgt_max: float = _f(1.4, "Upper bound of lambda_tgt.")
    lambda_min: float = _f(1e-4, "Lower clamp of the PSD weight lambda_PSD.")
    lambda_max: float = _f(3.0, "Upper clamp of the PSD weight lambda_PSD.")
    proj_mode: str = _f("combined", "With --gs-condition: project the conflicting part of the energy gradient "
                                     "against the 'combined' penalty direction, against each penalty direction in turn "
                                     "('separate'), or not at all ('none').", choices=["combined", "separate", "none"])
    tol_init_data: bool = _f(False, "Initialise the Gram tolerance window from the first measured "
                                    "|lambda_tr - lambda_val| instead of the random-matrix estimate (useful for warm starts).")
    lambda_up: float = _f(0.03, "Log-rate at which lambda_tgt grows per step while P > violation_target (paper: 0.03).")
    lambda_down: float = _f(0.02, "Log-rate at which lambda_tgt shrinks per step while P < violation_target (paper: 0.02).")
    eval_chunks: int = _f(16, "Buffer chunks used for the final evaluation of the averaged model.")
    violation_target: float = _f(0.85, "lambda_tgt grows while the soft-max violation P (Eq. 60) exceeds this value.")
    pcgrad: bool = _f(True, "Project out the part of the energy gradient that conflicts with the PSD gradient (Eq. 61).")
    legacy_accumulation: bool = _f(False, "Reproduce the gradient accumulation of the paper runs: the per-sample Bloch "
                                          "gradients of earlier gradient chunks were (erroneously) added to those of later "
                                          "chunks before back-propagation.  Off = corrected accumulation.")

    grad_estimator: str = _f("st", "Gradient estimator: 'st' (paper: Gumbel-softmax straight-through, biased) or "
                                   "'score': score-function / REINFORCE estimator with a leave-one-out "
                                   "baseline, which is unbiased because the loss is linear in p(x) at fixed "
                                   "eigenvectors.", choices=["st", "score"])
    gram: str = _f("fast", "Gram-matrix estimator: 'direct' (all O(L^2) operator products, as in the paper) or "
                             "'fast': momentum-space amplitudes plus exact local corrections, identical "
                             "results at O(L) cost per sample.", choices=["direct", "fast"])
    buffer_estimator: str = _f("shot", "Estimator of the buffer constraint matrices (C and the ground-state "
                                       "condition): 'shot' (single-shot values, as in the paper) or 'window' (the last "
                                       "window_W sites of every string summed exactly with the network conditionals, "
                                       "plus symmetry averaging; povm_gs/windowgram.py).  Gradients are unchanged.",
                               choices=["shot", "window"])
    window_W: int = _f(3, "Window width of buffer_estimator='window'.")
    window_sym: bool = _f(False, "Symmetry-average the window estimates (spin group of H, time reversal, reflection).")
    gumbel_T_init: float = _f(1.0, "Initial Gumbel-softmax temperature (only used by grad_estimator='st').")
    gumbel_T_final: float = _f(0.1, "Final Gumbel-softmax temperature (only used by grad_estimator='st').")

    # ------------------------------------------------------- engineering knobs
    op_block: int = _f(16_000, "Operators per block when computing buffer expectation values.")
    batch_chunk: int = _f(4_000, "Samples per block when computing buffer expectation values.")
    op_block_grad: int = _f(8_000, "Operators per block in the gradient step.")
    batch_chunk_grad: int = _f(8_000, "Samples per block in the gradient step.")
    compile: bool = _f(False, "Wrap the model in torch.compile.")
    seed: int = _f(12345, "Base random seed.")

    # ---------------------------------------------------------- input/output
    out_dir: str = _f("runs", "Directory under which a run directory is created.")
    run_name: str = _f("", "Run directory name (default: generated from the physical and numerical parameters).")
    reference_dir: str = _f("references", "Directory holding DMRG reference files '(Jx,Jy,Jz,hx,hy,hz)=(...)_L=..npz'.")
    ckpt_every: int = _f(50, "Write a checkpoint every this many steps (and at the end).")
    log_every: int = _f(10, "Print a summary every this many steps.")
    max_minutes: float = _f(0.0, "Stop cleanly (with a checkpoint) after this many minutes of wall time (0 = no limit).")
    resume: str = _f("", "Path of a checkpoint to resume from, or 'auto' for the latest checkpoint of this run (fresh start if none).")
    init_from: str = _f("", "Initialise the model weights from this checkpoint (new optimiser and schedules).")

    # ----------------------------------------------------------------- derived
    @property
    def B(self) -> int:
        return self.buffer_batch * self.buffer_chunks

    @property
    def G(self) -> int:
        return self.grad_batch * self.grad_chunks

    @property
    def momenta(self) -> list[float]:
        return [2.0 * math.pi * m / self.L for m in range(self.L)]

    def gumbel_T(self, step: int) -> float:
        """Gumbel temperature schedule used for the paper: constant, then a cosine
        ramp from ``gumbel_T_init`` to ``gumbel_T_final`` between 10% and 50% of
        the run, then constant.  (Identical to the old ``Config.tau_schedule``.)"""
        n = self.num_steps
        t0, t1 = 0.1 * n, 0.5 * n
        if step < t0:
            return self.gumbel_T_init
        if step >= t1:
            return self.gumbel_T_final
        lo, hi = self.gumbel_T_final, self.gumbel_T_init
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * (step - t0) / max(int(0.4 * n) - 1, 1)))

    def default_run_name(self) -> str:
        J, h = self.J, self.h
        name = (f"J{J[0]:.2f},{J[1]:.2f},{J[2]:.2f}_h{h[0]:.2f},{h[1]:.2f},{h[2]:.2f}_L{self.L}"
                f"_w{self.max_weight}R{self.max_range}{f'r3{self.w3_range}' if self.max_weight >= 3 else ''}"
                f"{('_gs' + (f'R{self.gs_range}' if self.gs_range else '')) if self.gs_condition else ''}_tau{self.tau:g}s{self.s:g}"
                f"_{self.pos_encoding}{'' if self.dilation == 'none' else '-dil'}_NL{self.n_layers}"
                f"_B{self.buffer_batch}x{self.buffer_chunks}_G{self.grad_batch}x{self.grad_chunks}"
                f"_{self.grad_estimator}_seed{self.seed}")
        return name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**kw)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def build_arg_parser() -> argparse.ArgumentParser:
    """Command-line parser with one ``--option`` per :class:`TrainConfig` field."""
    p = argparse.ArgumentParser(
        prog="python -m povm_gs.train",
        description="Train an autoregressive SIC-POVM ground-state model with momentum-resolved PSD constraints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for f in dataclasses.fields(TrainConfig):
        md = dict(f.metadata)
        help_ = md.pop("help", "")
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        flag = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=default, help=help_)
        elif "nargs" in md:
            p.add_argument(flag, dest=f.name, default=default, help=help_, **md)
        else:
            p.add_argument(flag, dest=f.name, type=type(default), default=default, help=help_, **md)
    return p


def parse_config(argv: list[str] | None = None) -> TrainConfig:
    ns = build_arg_parser().parse_args(argv)
    d = vars(ns)
    return TrainConfig.from_dict(d)
