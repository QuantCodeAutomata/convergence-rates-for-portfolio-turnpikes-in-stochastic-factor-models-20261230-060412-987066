# Guide to the repository

Numerical replication of Hiroki Yamamichi, *Convergence Rates for Portfolio Turnpikes in
Stochastic Factor Models*, arXiv:2512.00346v2. The paper is theoretical; the experiments check
its statements on example markets with synthetic data only.

## Layout

- `src/` — library modules
  - `config.py`: every experiment parameter
  - `market.py`: factor and quadratic term structure models (2.1), (2.10)-(2.11)
  - `utility.py`: inverse marginal utilities, sharing rules
  - `simulation.py`: Euler-Maruyama paths of `(Y, grad Y, H, L)`
  - `feedback.py`: feedback function of Proposition 2.7
  - `riccati.py`: Riccati system, Gaussian moments under the myopic measures
  - `pde.py`: Feynman-Kac moments in the factor market
  - `myopic.py`: sampling under the myopic and `T`-forward measures
  - `turnpike.py`: feedback differences and proof bounds
  - `rates.py`: exponent estimates and verdicts
  - `wealth.py`: optimal wealth processes
  - `reporting.py`: tables and figures
- `data/generate_synthetic.py` — antithetic Brownian increments
- `exp/exp1.py` … `exp/exp4.py` — experiments
- `tests/` — pytest tests
- `results/` — summary tables, figures and `RESULTS.md`

## Commands

```bash
pip install -r requirements.txt
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # same set: no test needs market data
python -m exp.exp1                      # flow representation (Theorem 2.5, Proposition 2.7)
python -m exp.exp2                      # myopic turnpike, factor market (Theorems 2.10-2.13)
python -m exp.exp3                      # quadratic model (Theorems 2.15, 2.17, Corollaries 2.16, 2.18, Propositions 3.9-3.12)
python -m exp.exp4                      # collective investment (Theorems 2.20-2.21)
bash reproduce.sh                       # tests and all experiments
```

The experiment commands run the full configuration of `src/config.py`; there is no reduced mode.

## Conventions

- Parameters live only in `src/config.py`, as module-level variables with their meaning, unit
  and source.
- Random draws come only from `data/generate_synthetic.py`; the same seed gives common random
  numbers across investors.
- Tests use synthetic inputs with few paths and check properties of the paper.
- No market data and no API keys are used.
- A rerun overwrites the files in `results/`. The numbers and verdicts in `results/RESULTS.md`
  must then be checked against the new files and updated by hand.
