"""Check the baseline QUBO against its definition, not against itself.

tests/test_fastbaseline.py compares two simulators that share
baseline._build_qubo, so it cannot detect an error in the model itself. This
test recomputes the slack-register QUBO energy independently,

    E(x, s) = -(phi*P(x) - (1-phi)*C(x))
              + lam_b * (C(x) + S - B)^2 + lam_d * sum_{(i,j) in D} x_j (1 - x_i),

with S = sum_l 2^l s_l, over every decision/slack assignment, and checks
three properties the model must have:

  1. the energy equals the definition for every assignment, every problem;
  2. the budget (or eps) override changes the Hamiltonian;
  3. the order in which dependency pairs are listed does not.

Regression test for a defect in which the dependency loop reused the name of
the budget variable, so the penalty encoded the last dependency index instead
of the budget and ignored the eps override.

Plain script: python tests/test_baseline_qubo.py, exit 0 on pass.
"""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from esdqaoa.baseline import _build_qubo
from esdqaoa.fastbaseline import qubo_diagonal
from esdqaoa.fastsim import _bit_matrix
from esdqaoa.problems import problem_registry
from esdqaoa.simulate import default_alpha, default_beta_dep

TOL = 1e-6
failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)
        print("FAIL:", msg)


def reference_energy(pb, phi, lam_b, lam_d, budget, m):
    """The QUBO energy from its definition, little-endian over x then s."""
    bits = _bit_matrix(pb.N + m).astype(float)
    x, s = bits[:, :pb.N], bits[:, pb.N:]
    C, P = x @ pb.costs, x @ pb.performances
    S = s @ (2.0 ** np.arange(m))
    E = -(phi * P - (1 - phi) * C) + lam_b * (C + S - budget) ** 2
    for (i, j) in pb.dependencies:
        E += lam_d * x[:, j] * (1 - x[:, i])
    return E


registry = problem_registry()

# 1. energy matches the definition on every problem
for name, pb in registry.items():
    lam_b, lam_d = default_alpha(pb), default_beta_dep(pb)
    worst = 0.0
    for phi in (0.0, 0.5, 1.0):
        E, n = qubo_diagonal(pb, phi, lam_b, lam_d)
        ref = reference_energy(pb, phi, lam_b, lam_d, pb.budget, n - pb.N)
        worst = max(worst, float(np.max(np.abs(E - ref))))
    check(worst < TOL, f"{name}: energy differs from the definition by {worst:.3g}")
    print(f"{name:4s} N={pb.N:2d} B={int(pb.budget):3d}  max |E - definition| = {worst:.1e}")

# 1b. the empty design with slack S = B carries no budget penalty
pb = registry["III"]
lam_b, lam_d = default_alpha(pb), default_beta_dep(pb)
Q, coeff, const, n = _build_qubo(pb, 0.5, lam_b, lam_d)
m = n - pb.N
z = np.zeros(n)
z[pb.N:] = [(int(pb.budget) >> l) & 1 for l in range(m)]
e_empty = float(coeff @ z + z @ Q @ z + const)
check(abs(e_empty) < TOL, f"III: empty design with S=B has energy {e_empty}, expected 0")

# 2. the budget / eps override reaches the Hamiltonian
for name, pb in registry.items():
    lam_b, lam_d = default_alpha(pb), default_beta_dep(pb)
    B = int(pb.budget)
    m = int(np.ceil(np.log2(B + 1)))
    lo = max(1, B // 2)
    E_hi, _ = qubo_diagonal(pb, 1.0, lam_b, lam_d, budget=B, slack_bits=m)
    E_lo, _ = qubo_diagonal(pb, 1.0, lam_b, lam_d, budget=lo, slack_bits=m)
    check(not np.allclose(E_hi, E_lo), f"{name}: budget {B} and {lo} give the same Hamiltonian")
    ref = reference_energy(pb, 1.0, lam_b, lam_d, lo, m)
    check(np.allclose(E_lo, ref, atol=TOL), f"{name}: eps override {lo} not encoded as defined")

# 3. listing order of dependency pairs does not matter
for name, pb in registry.items():
    if len(pb.dependencies) < 2:
        continue
    rev = dataclasses.replace(pb, dependencies=list(reversed(pb.dependencies)))
    lam_b, lam_d = default_alpha(pb), default_beta_dep(pb)
    E1, _ = qubo_diagonal(pb, 0.5, lam_b, lam_d)
    E2, _ = qubo_diagonal(rev, 0.5, lam_b, lam_d)
    check(np.allclose(E1, E2, atol=TOL), f"{name}: Hamiltonian depends on dependency order")

print()
print("PASS" if not failures else f"FAIL ({len(failures)} check(s))")
sys.exit(0 if not failures else 1)
