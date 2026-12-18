# Learning quantum ground states in the space of measurement outcomes

Code accompanying

> K. Agarwal, *Learning quantum ground states in the space of measurement outcomes*, submitted to Phys. Rev. A.

The ground state of a spin-1/2 chain is represented by the probability distribution p(x) of the outcomes
x = (x₁ … x_L) of a tetrahedral SIC-POVM measured on every qubit. An autoregressive recurrent network
(a gated, dual-stream GRU) models p(x) and is trained to minimise the energy ⟨H⟩ of the state
ρ̂ = Σₓ p(x) Fₓ, subject to momentum-resolved positivity constraints M⁽ᵏ⁾ ⪰ 0 on Gram matrices of
low-weight Pauli operators. These constraints are what keep ρ̂ close to a physical state. They are
estimated from samples, and a tolerance set by the measured sampling noise decides which apparent
violations are penalised.

The repository contains the training code, the semidefinite relaxation used for the rigorous energy
bound E_R and the correlator ranges, the DMRG benchmark, and the exact references used in the paper.

## Installation

Python ≥ 3.10 and PyTorch ≥ 2.2. A CUDA GPU is strongly recommended for L ≥ 32; small systems run on a
laptop CPU.

```bash
git clone https://github.com/kartiek27/povm-ground-states.git
cd povm-ground-states
pip install -r requirements.txt        # torch, numpy, scipy (+ cvxpy, matplotlib, pytest)
python -m pytest tests/                # 27 tests, about 2 minutes on a laptop CPU
```

The DMRG benchmark additionally needs TeNPy (`pip install physics-tenpy`).

## Quick start

Run all commands from the repository root (reference data are read from `references/`).

```bash
# a short CPU demonstration: Heisenberg chain, L = 16, weight-2 / range-2 constraints
python -m povm_gs.train --L 16 --J 0.3 0.3 0.3 --h 0 0 0 --tau 3 --s 1 \
    --num-steps 300 --buffer-batch 4000 --buffer-chunks 4 --grad-batch 1000 --grad-chunks 4

# the paper's settings (one GPU): critical Heisenberg chain, L = 32
python -m povm_gs.train --L 32 --J 0.3 0.3 0.3 --h 0 0 0 --tau 3 --s 1

# critical transverse-field Ising chain
python -m povm_gs.train --L 32 --J 0.3 0 0 --h 0 0 0.3 --tau 0.85 --s 0.85

# several GPUs (batch sizes are global and split across ranks)
torchrun --nproc_per_node=4 -m povm_gs.train --L 128 --J 0.3 0.3 0.3 --h 0 0 0 --tau 4.5 --s 1

python -m povm_gs.train --help         # every option, with its meaning and default
```

The Hamiltonian is H = Σᵢ Σₐ Jₐ σᵃᵢ σᵃᵢ₊₁ + Σᵢ Σₐ hₐ σᵃᵢ on a periodic chain, with
`--J Jx Jy Jz` and `--h hx hy hz` in Pauli units.

Each run writes to `runs/<name>/`:

| File | Content |
| --- | --- |
| `config.json` | all options of the run |
| `metrics.jsonl` | one JSON record per step: energy, deviation from the reference, constraint statistics, correlation errors, timings, peak GPU memory |
| `checkpoints/step_XXXXX.pt` | model, optimiser and tolerance state; resume with `--resume CKPT` (or `--resume auto`) |
| `final_eval.json` | energy and correlations of the final state from `--eval-chunks` fresh buffer chunks |

`python scripts/summarize_runs.py runs/` tabulates the final accuracy and cost of several runs.

## Repository layout

```
povm_gs/
  config.py        all training options (TrainConfig) and the command-line interface
  train.py         the training loop (buffer step, eigen-analysis, penalised gradient step)
  model.py         dual-stream autoregressive GRU (parity / Fourier site features, stacked or dilated layers)
  povm.py          tetrahedral SIC-POVM, dual frame, single-shot estimators
  paulis.py        operator pools, momentum templates, product tables
  gram.py          Gram matrices from samples, tolerance tracker, PSD weights
  fastgram.py      fast momentum-space Gram estimator, O(L) per sample (default)
  commgram.py      ground-state condition C^(k)_ab = <A_a^dag [H, A_b]> >= 0 (optional)
  windowgram.py    exact-window buffer estimator of the constraint matrices (optional)
  estimators.py    straight-through and score-function gradient estimators
  hamiltonians.py  Hamiltonians and references: exact diagonalisation, free fermions, DMRG files
scripts/
  sdp_lower_bound.py   rigorous energy bound E_R from the Gram constraints (weight 2)
  sdp_corr_range.py    ranges of correlators allowed by the weight-2 constraints near E_R
  sdp_groundstate.py   SDP with weight-3 templates and the ground-state condition; correlator ranges
  dmrg_benchmark.py    periodic DMRG (TeNPy): reference correlations, cost and accuracy
  tau_groundtruth.py   Gram spectra of exact ground states and their sampling noise
  exact_povm.py        exact sampling of POVM outcomes from an exact-diagonalisation state
  summarize_runs.py    summary table of training runs
references/            DMRG reference data for the Heisenberg chains of the paper (L = 32, 64, 128)
tests/                 exact checks against exact diagonalisation and between estimators
```

## Main options

| Option | Meaning (manuscript) | Default |
| --- | --- | --- |
| `--L`, `--J`, `--h` | chain length, couplings, fields | 32, Heisenberg |
| `--max-weight`, `--max-range` | weight w and range R of the operator templates (Sec. IV B) | 2, 2 |
| `--tau`, `--s` | tolerance offset and width, in units of the measured noise scale Q_k (Eq. 57) | 1, 1 |
| `--buffer-batch`, `--buffer-chunks` | buffer B = product of the two, used for the Gram matrices | 16000 × 8 |
| `--grad-batch`, `--grad-chunks` | gradient batch G = product of the two | 4000 × 4 |
| `--num-steps`, `--lr`, `--lr-decay` | optimisation schedule (Sec. IV C) | 1000, 2e-3, 1.005 |
| `--pos-encoding parity` / `none` / `fourier` | site features of the second GRU stream (Sec. IV A, V A) | parity |
| `--n-layers`, `--dilation exp` | stacked or dilated GRU layers | 2, none |
| `--grad-estimator st` / `score` | straight-through (paper) or score-function gradients | st |
| `--gram fast` / `direct` | fast Gram estimator (Appendix B) or the direct O(L²) one; identical results | fast |
| `--max-weight 3 --w3-range 2` | add weight-3 templates (contiguous triples) | off |
| `--gs-condition`, `--gs-range`, `--gs-tau` | ground-state condition ⟨A†[H, A]⟩ ≥ 0 as a second constraint (Sec. V B) | off |
| `--buffer-estimator window` | exact-window estimator of the buffer constraint matrices (see below) | shot |

The tolerance τ is chosen by the SDP bound (Sec. V B, Table I): the largest τ for which the trained energy
stays above E_R. For the Heisenberg chain with w = 2, R = 2 this gives τ ≈ 3.

## Reproducing the paper

DMRG references for the Heisenberg chains are in `references/`. Ising references are exact (free
fermions), and every chain with L ≤ 18 is compared with exact diagonalisation.

| Result | Command(s) |
| --- | --- |
| Fig. 3 (TFIM, L = 32, R = 4, architectures) | `python -m povm_gs.train --L 32 --J 0.3 0 0 --h 0 0 0.3 --max-range 4 --tau 0.75 --s 0.75` with (a) `--pos-encoding none --n-layers 1`, (b) `--pos-encoding none`, (c) default (dual stream) |
| Fig. 4 (Heisenberg, L = 32, R = 2, 4, 8) | `python -m povm_gs.train --L 32 --J 0.3 0.3 0.3 --h 0 0 0 --max-range R --tau T --s 1`; the original runs used τ between 3 and 4.5 (smaller τ for larger R) |
| Fig. 5(a) (Heisenberg, L = 16, 32, 128) | `python -m povm_gs.train --L L --J 0.3 0.3 0.3 --h 0 0 0 --tau 4 --s 1` |
| Fig. 5(b) (Gram spectra of exact ground states) | `python scripts/tau_groundtruth.py --L 8 --J 0.3 0.3 0.3 --h 0 0 0` and `--J 0.3 0 0 --h 0 0 0.6` |
| Table I (choice of τ) | `python -m povm_gs.train --L 32 --J 0.3 0.3 0.3 --h 0 0 0 --tau T --s 1 --seed S` for T = 2, 3, 4, 5 (seeds 1–4 at τ = 3); bound: `python scripts/sdp_lower_bound.py --L 32 --ranges 2` |
| Fig. 6 (Heisenberg, L = 128) | `python -m povm_gs.train --L 128 --J 0.3 0.3 0.3 --h 0 0 0 --tau 4.5 --s 1 --buffer-chunks 32`; reference: `python scripts/dmrg_benchmark.py --L 128 --chi 256 --conserve None --out dmrg.jsonl` |
| Table II (cost compared with DMRG) | training as for Table I at L = 32, 64, 128 (the timings are in `metrics.jsonl`); DMRG: `python scripts/dmrg_benchmark.py --L L --chi CHI --out dmrg.jsonl` for χ = 256, 512 |
| Fig. 7 (batch sizes, gapped TFIM) | `python -m povm_gs.train --L 32 --J 0.3 0 0 --h 0 0 0.6 --tau 1 --s 1` with varied `--buffer-batch/--buffer-chunks` and `--grad-batch/--grad-chunks` |
| Sec. V A (all momenta, dilation) | add `--pos-encoding fourier` or `--dilation exp --n-layers 6` (L = 64 in the paper) |
| Sec. V B (range and weight, E_R) | `python scripts/sdp_lower_bound.py --L 32 --ranges 1 2 3` (Heisenberg and `--J 0.3 0 0 --h 0 0 0.3`); weight 3 with the ground-state condition: `python scripts/sdp_groundstate.py --L 16 --R 2 --gs --m-weight 3 --m-range 3 --w3-span 2`; training: `--max-weight 3 --w3-range 2 --max-range 3 --gs-condition --gs-range 2` |
| Sec. V E (correlator ranges) | `python scripts/sdp_corr_range.py --L 32 --R 2 --dists 1 2 4 8 16` and `python scripts/sdp_groundstate.py --L 12 --R 2 --gs --m-weight 3 --m-range 3 --face-energy exact --dists 2 4 6` |

**Gradient accumulation of the original runs.** The trained states shown in Figs. 3–7 come from the
original version of the code. When the gradient batch was split into chunks, that version back-propagated,
through each chunk, the running sum of the Bloch-vector gradients of all chunks so far. `--legacy-accumulation`
reproduces this exactly (checked against the original code). Tables I and II use the current default,
which averages the chunks.

## Optional: exact-window estimator

`--buffer-estimator window` replaces the single-shot estimate of the buffer constraint matrices.
For every placement of a Pauli string, the last `--window-W` sites (default 3) are summed exactly with the
network's conditional probabilities p(window | sampled prefix). The estimator is unbiased, and for the weight-3 and ground-state-condition
matrices it is about 50–500 times more efficient than the single-shot estimator at equal cost
(variance × CPU time).
`tests/test_windowgram.py` checks it exactly against enumeration.

`--window-sym` additionally averages over the symmetry group of H. That is exact only for a symmetric
state, and in training it lets the network break the symmetry unpenalised, so it is off by default.

## Tests

`python -m pytest tests/` runs exact checks:
- the Gram matrices and the ground-state condition against exact diagonalisation;
- the fast estimator against the direct one;
- the gradient estimators;
- the reference data (exact diagonalisation and free fermions);
- the window estimator.

## License

MIT; see `LICENSE`. If you use this code, please cite the paper above.
