# Convergence Rates for Portfolio Turnpikes in Stochastic Factor Models

Numerical replication of the paper by **Hiroki Yamamichi**, *Convergence Rates for Portfolio
Turnpikes in Stochastic Factor Models*, arXiv:2512.00346v2 [q-fin.PM], 2026
(<https://arxiv.org/abs/2512.00346>).

The paper is theoretical: it proves convergence rates of optimal portfolios of general-utility
investors to those of CRRA investors in complete stochastic factor markets. It reports no
numerical experiments and no parameter values. This repository checks its statements by
simulation on example markets and utilities that satisfy its assumptions. All data are synthetic.

## Experiments

| Script | Content | Paper statements |
|---|---|---|
| `exp.exp1` | Monte Carlo feedback functions against log, Black-Scholes CRRA and Feynman-Kac references; optimal wealth replication | Theorem 2.5, Proposition 2.7, Remark 2.6(ii) |
| `exp.exp2` | Rate of the myopic-portfolio turnpike in a nonlinear one-factor market | Proposition 2.9, Theorems 2.10, 2.12, 2.13 |
| `exp.exp3` | Riccati asymptotics, myopic measures and hedging-demand turnpike in a quadratic term structure model | Theorems 2.15, 2.17, Corollaries 2.16, 2.18, Propositions 3.9-3.12 |
| `exp.exp4` | Collective investment under Pareto-optimal and linear sharing rules | Theorems 2.20, 2.21, Remark 2.22 |

Findings, deviations and items not reproduced are in [results/RESULTS.md](results/RESULTS.md).

## Layout

- `src/` — library modules; all parameters are in `src/config.py`
- `data/generate_synthetic.py` — Brownian increments of the Monte Carlo paths
- `exp/` — experiment scripts
- `tests/` — pytest tests
- `results/` — summary tables (`.csv`) and figures (`.png`)

## Usage

Python 3.12. Run from the repository root:

```bash
pip install -r requirements.txt
python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
```

`bash reproduce.sh` runs the tests and the four experiments in this order. Each experiment
overwrites its files in `results/`. The scripts run the full configuration of `src/config.py`
within 8 GiB of memory.
