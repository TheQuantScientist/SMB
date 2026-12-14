# One-Sample Forward–Backward Selection

**Reproducible research code for fair online selection with unknown activation probabilities.**

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/) [![NumPy](https://img.shields.io/badge/NumPy-2.5.3-4DABCF)](https://numpy.org/) [![SciPy](https://img.shields.io/badge/SciPy-1.18.1-8CAAE6)](https://scipy.org/) [![SymPy](https://img.shields.io/badge/SymPy-1.13.1-3B7D23)](https://www.sympy.org/)

An online decision maker can select at most one active element. Elements arrive either in a fixed order or its reverse, each with probability one half. Their independent Bernoulli activation probabilities are unknown, but one independent historical sample is available per element.

This repository contains the policy implementations, exact conditional-probability calculations, numerical benchmarks, verification scripts, and selected experiment summaries for that model.

> [!IMPORTANT]
> The exact optimum below is **within the fixed-parameter thinning family**. It is not an optimality claim for all one-sample policies. The equal-direction guarantee assumes mutually independent historical samples and current activations with the same marginals.

## At a glance

| | Result |
|---|---|
| Policy | Accept an active element with probability `1` if its sample is inactive, and `1-r` if its sample is active. |
| Fairness measure | The minimum, over elements, of selection probability conditional on activation. |
| Exact family guarantee | `min(1-r, 1/2+r/4)` for `0 ≤ r ≤ 1`. |
| Best parameter in the family | `r = 2/5`, with a worst-case guarantee of `3/5`. |
| Zero-sample benchmark | The best universal guarantee is `1/2` in the equal-probability forward/reverse model. |
| Known-probability benchmark | The full-information optimum is approximately `0.622459`; this benchmark receives the true probability vector. |

The thinning rule extends the conservative-scaling construction of [Dughmi, Livanos, and Nuti](https://arxiv.org/abs/2611.08673); the forward/backward model is based on [Ma, MacRury, and Stein](https://arxiv.org/abs/2502.09521). See [THEORY.md](THEORY.md) for the model and proof checks.

## Quick start

```bash
# Clone the repository
git clone https://github.com/TheQuantScientist/SMB.git
cd SMB

# Create an environment and install the tested versions
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Avoid oversubscribing CPUs when using worker processes
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Check the principal identities and small-instance calculations
python verify_exact.py
python verify_full_family.py
python verify_exhaustive.py
```

The tested environment uses Python **3.12.3**, NumPy **2.5.3**, SciPy **1.18.1**, and SymPy **1.13.1**. The commands above run from the repository root.

## Verification

| Command | Checks |
|---|---|
| `python verify_exact.py` | Exact symbolic identities used in the `3/5` guarantee. |
| `python verify_full_family.py` | Full-family and activation-mass identities, numerical checks, and extremal examples. |
| `python verify_exhaustive.py` | Independent enumeration of sample and activation masks on small cases. |
| `python verify_theory.py` | Rational Bernstein certificate and additional boundary checks. |

The symbolic and numerical checks support review of the argument; they are not a substitute for an independent proof review.

## Experiments

The experiments report the minimum conditional selection probability for each probability vector and, separately, an activation-weighted selection measure. Comparators include greedy, a first/second-active mixture, a sample-threshold rule, the `r = 1/e` scaling rule, and a known-probability oracle.

### Conditional simulations and stress tests

```bash
python assumption_stress.py
python bias_stress.py
python simulate.py
python stress.py
```

`simulate.py` uses conditional simulations to check calculated probabilities. `stress.py` evaluates 1,000 synthetic probability vectors and runs numerical searches; it uses **12 worker processes**.

### Independent factorial evaluation

```bash
# Choose the worker count to suit your CPU
ALGO4_WORKERS=12 python holdout_factorial.py
python analyze_holdout.py
```

The factorial design covers **1,800 independently seeded synthetic vectors** across five problem sizes, four Dirichlet concentrations, and three activation masses. Its design, seeds, metrics, and stratified bootstrap procedure are recorded in [HOLDOUT_PROTOCOL.md](HOLDOUT_PROTOCOL.md).

| Balanced factorial comparison | Mean worst-element selection |
|---|---:|
| Proposed `r = 2/5` | 0.7597 |
| Existing `r = 1/e` parameter | 0.7614 |
| Greedy | 0.7462 |
| Known-probability oracle | 0.7822 |

The proposed parameter wins 1,047 of 1,800 paired comparisons with `r = 1/e`, while its mean is slightly lower on this synthetic design. These summaries and the exact worst-case guarantee answer different questions. Full comparisons are in [RESULTS.md](RESULTS.md).

### Finite-grid policy bounds

```bash
python sequence_upper.py --n 5 --denominator 6
```

This sequence-form linear program optimizes over history-dependent one-sample stopping rules on a finite grid. Its size grows exponentially in `n`; its floating-point outputs are numerical bounds rather than exact rational certificates. The alternative small-instance implementations are `sampled_upper.py` and `oblivious_upper.py`.

> [!NOTE]
> Experiment commands write to `results/` and may overwrite existing summaries. Selected CSV summaries are included in the repository; the larger instance-level CSVs and LP binary outputs are regenerated by their corresponding scripts. The experiments use synthetic data, not observed demand data.

## Repository guide

```text
├── contention.py              # Policy probabilities and known-p LP
├── stress.py                  # Development instances and adversarial searches
├── holdout_factorial.py       # Independent balanced factorial evaluation
├── analyze_holdout.py         # Summaries and stratified bootstrap intervals
├── simulate.py                # Conditional Monte Carlo checks
├── bias_stress.py             # Unequal forward/reverse probabilities
├── assumption_stress.py       # Assumption-stress examples
├── sequence_upper.py          # Sequence-form finite-grid LP
├── sampled_upper.py           # Small-instance sampled-policy LP
├── oblivious_upper.py         # Zero-sample finite-grid LP
├── verify_*.py                # Algebraic, exhaustive, and numerical checks
├── results/                   # Selected saved summaries and simulations
├── EXPERIMENT_PROTOCOL.md     # Development experiment design
├── HOLDOUT_PROTOCOL.md        # Independent factorial design and seeds
├── THEORY.md                  # Mathematical analysis and verification notes
└── RESULTS.md                 # Results, comparisons, and interpretation
```
