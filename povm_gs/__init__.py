"""povm_gs: variational ground states in the space of SIC-POVM measurement outcomes.

This package accompanies

    K. Agarwal, "Learning quantum ground states in the space of measurement
    outcomes" (submitted to Phys. Rev. A).

An autoregressive recurrent network represents a probability distribution
p(x) over outcomes x = (x_1, ..., x_L) of the tetrahedral SIC-POVM measured on
every qubit of a periodic spin-1/2 chain.  The network is trained to minimise
the energy of the inferred state rho_hat = sum_x p(x) F_x subject to
momentum-resolved positivity (PSD) constraints on Gram matrices of low-weight
Pauli operators.

Module map
----------
config        : `TrainConfig`, every hyper-parameter with its meaning and default.
povm          : SIC-POVM effects, dual frame, outcome -> Bloch-vector estimator.
paulis        : Pauli-string algebra, operator pools, product tables, translation orbits.
estimators    : unbiased sample estimators of Pauli expectation values and their gradients.
gram          : momentum-resolved Gram matrices, eigen-analysis and PSD-penalty weights.
fastgram      : O(L)-per-sample momentum-space Gram estimator (default).
commgram      : ground-state condition <A^dag [H, A]> >= 0 (optional constraint).
windowgram    : exact-window estimator of the buffer constraint matrices (optional).
model         : autoregressive (optionally dual-stream / dilated) GRU generator.
hamiltonians  : model Hamiltonians and exact / reference data (ED, free fermions, DMRG files).
train         : the training loop and command-line interface.
"""

__version__ = "1.0.0"
