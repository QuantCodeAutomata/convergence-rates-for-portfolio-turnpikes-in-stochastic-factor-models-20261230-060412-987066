# Results

**Paper:** Hiroki Yamamichi, *Convergence Rates for Portfolio Turnpikes in Stochastic Factor
Models*, arXiv:2512.00346v2 [q-fin.PM], 2026 (<https://arxiv.org/abs/2512.00346>).

The paper is theoretical and reports no numerical values, tables or figures. Each of its
statements is compared here with simulations on example markets and utilities. All data are
synthetic; the parameters are in `src/config.py`.

**Verdicts.** For a number with a reference value: *reproduced* within 10% with the same sign,
*not reproduced* if the sign differs or the gap exceeds 50%, *partially reproduced* otherwise.
For a zero reference the error is compared with the Monte Carlo dispersion. For an upper bound
`O(B_T^nu)`: the statement is *reproduced* if the decay exponent between the two longest
horizons is at least `nu` (within 10%); "max ratio" is `max Delta / B_T^nu`, the empirical
constant of the bound. A least-squares exponent fitted over finite horizons is listed
separately and compared with `nu` itself.

## Monte Carlo verification of the stochastic flow representation of optimal feedback functions (Theorem 2.5 / Proposition 2.7)

**Setup.** One stock and one factor, Euler-Maruyama with 200 steps per year, 200,000
antithetic paths. Horizons 0.5, 1, 2, 5, 10, wealth 0.1, 1, 10 and factor values -0.5, 0.1, 1
(45 cases per market and investor). Markets: the factor market with `theta(y) = 0.3 - 0.5 y`
and its Black-Scholes degeneration. Investors: log utility and CRRA with `p = -1, -3`. The
budget equation is solved for the multiplier on the pricing paths and, separately, on
independent paths. In the factor market with `p < 0` the reference is a Feynman-Kac solution.
The optimal wealth process is simulated for `T = 5` with 100,000 paths.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| log utility, factor market: max \|pi^H\| / \|pi\| (Remark 2.6(ii)) | 0 | 1.4988011e-13 | reproduced |
| log utility, factor market: max relative error of pi^M against theta x / sigma | 0 | 3.3710408e-14 | reproduced |
| Black-Scholes p=-1: max relative error of pi^M against theta x / (sigma (1-p)) | 0 | 0.00012505355 | reproduced |
| Black-Scholes p=-1: max \|pi^H\| / \|pi\| | 0 | 0 | reproduced |
| factor market p=-1: max error of pi myopic against Feynman-Kac, relative to \|pi\| | 0 | 0.00090551844 | reproduced |
| factor market p=-1: max error of pi hedging against Feynman-Kac, relative to \|pi\| | 0 | 0.00099727111 | reproduced |
| factor market p=-1: max error of pi against Feynman-Kac, relative to \|pi\| | 0 | 0.0013938599 | reproduced |
| Black-Scholes p=-3: max relative error of pi^M against theta x / (sigma (1-p)) | 0 | 0.00021169526 | reproduced |
| Black-Scholes p=-3: max \|pi^H\| / \|pi\| | 0 | 0 | reproduced |
| factor market p=-3: max error of pi myopic against Feynman-Kac, relative to \|pi\| | 0 | 0.005887436 | reproduced |
| factor market p=-3: max error of pi hedging against Feynman-Kac, relative to \|pi\| | 0 | 0.008204055 | reproduced |
| factor market p=-3: max error of pi against Feynman-Kac, relative to \|pi\| | 0 | 0.0087782749 | reproduced |
| budget equation on independent paths: max relative error | 0 | 0.0061704006 | reproduced |
| budget equation: share of cases inside the 95% interval | 0.95 | 1 | reproduced |
| grad_y H = -H L against central differences: max relative RMS gap | 0 | 3.8618488e-07 | reproduced |
| wealth process p=0: \|E[H_T X_T] / x - 1\| | 0 | 0 | reproduced |
| wealth process p=0: mean \|X_T / I(lam H_T) - 1\| | 0 | 3.2667418e-14 | reproduced |
| wealth process p=0: mean \|X_(T/2) / martingale value - 1\| | 0 | 3.4057684e-13 | reproduced |
| wealth process p=-1: \|E[H_T X_T] / x - 1\| | 0 | 0.00057152926 | reproduced |
| wealth process p=-1: mean \|X_T / I(lam H_T) - 1\| | 0 | 0.00068238552 | reproduced |
| wealth process p=-1: mean \|X_(T/2) / martingale value - 1\| | 0 | 0.00041937238 | reproduced |
| wealth process p=-3: \|E[H_T X_T] / x - 1\| | 0 | 0.0017987998 | reproduced |
| wealth process p=-3: mean \|X_T / I(lam H_T) - 1\| | 0 | 0.0016944966 | reproduced |
| wealth process p=-3: mean \|X_(T/2) / martingale value - 1\| | 0 | 0.00059206205 | reproduced |

The CRRA errors stay below 1% of the portfolio. The flow formula for `grad_y H` agrees with
central differences. Files: `exp1_grid.csv`, `exp1_errors.csv`, `exp1_gradient.csv`,
`exp1_wealth.csv`; figure `exp1_feedback.png`.

## Convergence-rate estimation for myopic-portfolio turnpikes in a nonlinear stochastic factor model (Theorem 2.10, Theorem 2.12, Theorem 2.13)

**Setup.** Model (2.1) with one stock and one factor: `b(y) = 0.5 (0.1 - y) - 0.05 y^3 / (1 + y^2)`,
`a = 0.3`, `r(y) = 0.02 + 0.05 tanh(y)`, `theta(y) = 0.3 - 0.5 y`, stock volatility 0.2,
`x = 1`, `y = 0.1`. Benchmark CRRA `p = -1`; general investors with
`I_1(z) = z^(q-1) + eps z^alpha`, `eps = 0.5`, for `nu = 0.5, 0.25`, and
`I_1(z) = z^(q-1) + eps / (1 + z)` for `nu = 1`; the form `z^(q-1) + eps` is an extra case
("literal eps"). Horizons 2 to 40 with 500,000 antithetic paths and step 0.02; horizons 60 to
600 by sampling under the measure `Q_T^(1+alpha)` with 40,000 paths and Feynman-Kac moments.
The supremum of Theorem 2.13 is attained at `t = T` (the discounted wealth gap is a
submartingale) and is computed as `E[H_T |X^1_T - X^2_T|]`; wealth processes driven by the
feedback functions are simulated up to `T = 40` with 100,000 paths as a check.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| bound: Delta pi_M (Theorem 2.10) <= C B_T^nu, nu=1 | exponent >= 1 | tail exponent 1.173, max ratio 0.0627 | reproduced |
| bound: sup_x proportion difference (Theorem 2.12) <= C B_T^nu, nu=1 | exponent >= 1 | tail exponent 1.132, max ratio 0.146 | reproduced |
| bound: wealth difference (Theorem 2.13) <= C B_T^nu, nu=1 | exponent >= 1 | tail exponent 1.257, max ratio 0.197 | reproduced |
| fitted exponent of Delta pi_M (Theorem 2.10), nu=1, T<=40 | 1 | -7.118 | not reproduced |
| fitted exponent of Delta pi_M (Theorem 2.10), nu=1, long T | 1 | 1.173 | partially reproduced |
| fitted exponent of sup_x proportion difference (Theorem 2.12), nu=1, T<=40 | 1 | 0.797 | partially reproduced |
| fitted exponent of sup_x proportion difference (Theorem 2.12), nu=1, long T | 1 | 1.132 | partially reproduced |
| fitted exponent of wealth difference (Theorem 2.13), nu=1, T<=40 | 1 | -3.706 | not reproduced |
| fitted exponent of wealth difference (Theorem 2.13), nu=1, long T | 1 | 1.257 | partially reproduced |
| bound: Delta pi_M (Theorem 2.10) <= C B_T^nu, nu=0.5 | exponent >= 0.5 | tail exponent 0.955, max ratio 0.122 | reproduced |
| bound: sup_x proportion difference (Theorem 2.12) <= C B_T^nu, nu=0.5 | exponent >= 0.5 | tail exponent 0.954, max ratio 0.249 | reproduced |
| bound: wealth difference (Theorem 2.13) <= C B_T^nu, nu=0.5 | exponent >= 0.5 | tail exponent 0.924, max ratio 0.189 | reproduced |
| fitted exponent of Delta pi_M (Theorem 2.10), nu=0.5, T<=40 | 0.5 | 0.77 | not reproduced |
| fitted exponent of Delta pi_M (Theorem 2.10), nu=0.5, long T | 0.5 | 0.955 | not reproduced |
| fitted exponent of sup_x proportion difference (Theorem 2.12), nu=0.5, T<=40 | 0.5 | 0.462 | reproduced |
| fitted exponent of sup_x proportion difference (Theorem 2.12), nu=0.5, long T | 0.5 | 0.954 | not reproduced |
| fitted exponent of wealth difference (Theorem 2.13), nu=0.5, T<=40 | 0.5 | -2.015 | not reproduced |
| fitted exponent of wealth difference (Theorem 2.13), nu=0.5, long T | 0.5 | 0.924 | not reproduced |
| bound: Delta pi_M (Theorem 2.10) <= C B_T^nu, nu=0.25 | exponent >= 0.25 | tail exponent 0.559, max ratio 0.056 | reproduced |
| bound: sup_x proportion difference (Theorem 2.12) <= C B_T^nu, nu=0.25 | exponent >= 0.25 | tail exponent 0.556, max ratio 0.0808 | reproduced |
| bound: wealth difference (Theorem 2.13) <= C B_T^nu, nu=0.25 | exponent >= 0.25 | tail exponent 0.500, max ratio 0.102 | reproduced |
| fitted exponent of Delta pi_M (Theorem 2.10), nu=0.25, T<=40 | 0.25 | 0.411 | not reproduced |
| fitted exponent of Delta pi_M (Theorem 2.10), nu=0.25, long T | 0.25 | 0.559 | not reproduced |
| fitted exponent of sup_x proportion difference (Theorem 2.12), nu=0.25, T<=40 | 0.25 | 0.334 | partially reproduced |
| fitted exponent of sup_x proportion difference (Theorem 2.12), nu=0.25, long T | 0.25 | 0.556 | not reproduced |
| fitted exponent of wealth difference (Theorem 2.13), nu=0.25, T<=40 | 0.25 | -2.338 | not reproduced |
| fitted exponent of wealth difference (Theorem 2.13), nu=0.25, long T | 0.25 | 0.5 | not reproduced |
| Delta pi_M -> 0, nu=1 | -> 0 | 0.0158 at T=2, 3.06e-06 at the longest T | reproduced |
| Delta pi_M -> 0, nu=0.5 | -> 0 | 0.119 at T=2, 4.14e-05 at the longest T | reproduced |
| Delta pi_M -> 0, nu=0.25 | -> 0 | 0.0554 at T=2, 0.000607 at the longest T | reproduced |
| Delta pi_M -> 0, nu=1 (literal eps) | -> 0 | 0.299 at T=2, 5.48e-05 at the longest T | reproduced |
| Delta pi_M below the explicit bound of the proof of Theorem 2.10 | all cases | 70/70 | reproduced |
| RRA_1(x) - (1-p) exponent, nu=1 (Proposition 2.9) | 1 | 1.0 | reproduced |
| RRA_1(x) - (1-p) exponent, nu=0.5 (Proposition 2.9) | 0.5 | 0.5 | reproduced |
| RRA_1(x) - (1-p) exponent, nu=0.25 (Proposition 2.9) | 0.25 | 0.247 | reproduced |

* **Model-specific exponent.** At long horizons the fitted exponents approach the exponent of
  the bounding term (`sharp_exponent_of_R_T` in `exp2_rates.csv`: 0.955 for `nu = 0.5`, 0.563
  for `nu = 0.25`), which lies above `nu`. When `theta` is scaled by 0.1, so that `H_T` is less
  random, that exponent falls to 0.504 and 0.253, close to `nu` (`exp2_sensitivity.csv`).
* **Drift.** Replacing the saturated drift with the cubic drift `-0.05 y^3` changes the
  long-horizon exponents by less than 0.01 (`exp2_sensitivity.csv`).
* **Short horizons.** The `nu = 1` myopic difference changes sign near `T = 5`, and the wealth
  differences of the utilities with `nu = 1, 0.5, 0.25` still increase with `T` up to `T = 40`,
  so slopes fitted over `T <= 40` are not rates there.
* **Wealth simulation.** The wealth gaps from simulating the feedback strategies agree with the
  direct computation from the optimal terminal wealth within 2.5%, except for the constant-`eps`
  utility at `T = 40` (0.309 against 0.277; `exp2_wealth_processes.csv`).
* **Assumption T2.** `B_T` falls with `T`. Plain Monte Carlo under `P` agrees with the
  Feynman-Kac value within 1.1% up to `T = 20` but is 6% below it at `T = 40`, because `H_T`
  is heavy-tailed (`exp2_bond.csv`). The fitted exponents therefore use the Feynman-Kac value
  of `B_T`.
* **Accuracy of the long-horizon wealth gap.** The gaps in `exp2_long_horizons.csv` average a
  term proportional to `H_T^(q-1-alpha)`, which is heavy-tailed at long horizons, and have no
  standard error. The long-horizon wealth exponents (1.26, 0.92 and 0.50 for `nu = 1, 0.5,
  0.25`) therefore carry Monte Carlo error that has not been quantified.
* Files: `exp2_rra.csv`, `exp2_bond.csv`, `exp2_differences.csv`, `exp2_long_horizons.csv`,
  `exp2_terminal_wealth_gap.csv`, `exp2_wealth_processes.csv`, `exp2_rates.csv`,
  `exp2_sensitivity.csv`; figure `exp2_rates.png`.

## Convergence-rate estimation for excess hedging demands in a quadratic term structure model (Theorem 2.15 / Propositions 3.9-3.12)

**Setup.** Model (2.10)-(2.11) with `n = m = 1`. Benchmark CRRA `p = -1`; general investors
with `I_1(z) = z^(q-1) + eps z^alpha` for `nu = 0.5, 0.25` and
`I_1(z) = z^(q-1) + eps / (1 + z)` for `nu = 1`, `eps = 0.5`. Horizons 5 to 50 with
500,000 antithetic paths and step 0.02; horizons 100 to 400 from closed-form moments
(`nu = 0.5, 0.25`) or by sampling under the forward measure with 100,000 paths (`nu = 1`).
The Riccati system is integrated to `tau = 200`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| algebraic Riccati residual at tau_max (Proposition 3.10) | 0 | 1.0e-12 | reproduced |
| B - gamma Lambda A - Lambda^2 C_inf < 0 (Proposition 3.10) | all gamma | 5/5 | reproduced |
| sup_t E^Q\|Y_t\|^2 bounded in T (Proposition 3.11) | bounded | max 0.0505 | reproduced |
| E^Q\|L_T\| bounded in T (Proposition 3.12) | bounded | max 0.39 | reproduced |
| density dQ^gamma/dP = H^gamma / E[H^gamma] (Proposition 3.9), E\|gap\| at dt/4 | 0 | 4.69e-04 (dt: 9.47e-04) | reproduced |
| B_T decreasing to 0 (Assumption T2) | -> 0 | 0.855 -> 0.212 | reproduced |
| bound: Delta pi_H (Theorem 2.15) = O(B_T^nu), nu=1 | exponent >= 1 | tail exponent 0.970, max ratio 0.0354 | reproduced |
| bound: Delta pi (Corollary 2.16) = O(B_T^nu), nu=1 | exponent >= 1 | tail exponent 0.980, max ratio 0.307 | reproduced |
| bound: sup_x \|Delta pi_H\| / x (Theorem 2.17) = O(B_T^nu), nu=1 | exponent >= 1 | tail exponent 0.924, max ratio 0.276 | reproduced |
| bound: sup_x \|Delta pi\| / x (Corollary 2.18) = O(B_T^nu), nu=1 | exponent >= 1 | tail exponent 0.947, max ratio 2.53 | reproduced |
| fitted exponent of Delta pi_H (Theorem 2.15), nu=1, T<=50 | 1 | 1.954 | not reproduced |
| fitted exponent of Delta pi_H (Theorem 2.15), nu=1, long T | 1 | 0.97 | reproduced |
| fitted exponent of Delta pi (Corollary 2.16), nu=1, T<=50 | 1 | -0.837 | not reproduced |
| fitted exponent of Delta pi (Corollary 2.16), nu=1, long T | 1 | 0.98 | reproduced |
| fitted exponent of sup_x \|Delta pi_H\| / x (Theorem 2.17), nu=1, T<=50 | 1 | 0.521 | partially reproduced |
| fitted exponent of sup_x \|Delta pi_H\| / x (Theorem 2.17), nu=1, long T | 1 | 0.924 | reproduced |
| fitted exponent of sup_x \|Delta pi\| / x (Corollary 2.18), nu=1, T<=50 | 1 | 0.381 | not reproduced |
| fitted exponent of sup_x \|Delta pi\| / x (Corollary 2.18), nu=1, long T | 1 | 0.947 | reproduced |
| bound: Delta pi_H (Theorem 2.15) = O(B_T^nu), nu=0.5 | exponent >= 0.5 | tail exponent 0.621, max ratio 0.00855 | reproduced |
| bound: Delta pi (Corollary 2.16) = O(B_T^nu), nu=0.5 | exponent >= 0.5 | tail exponent 0.621, max ratio 0.131 | reproduced |
| bound: sup_x \|Delta pi_H\| / x (Theorem 2.17) = O(B_T^nu), nu=0.5 | exponent >= 0.5 | tail exponent 0.621, max ratio 0.0202 | reproduced |
| bound: sup_x \|Delta pi\| / x (Corollary 2.18) = O(B_T^nu), nu=0.5 | exponent >= 0.5 | tail exponent 0.621, max ratio 0.324 | reproduced |
| fitted exponent of Delta pi_H (Theorem 2.15), nu=0.5, T<=50 | 0.5 | 0.513 | reproduced |
| fitted exponent of Delta pi_H (Theorem 2.15), nu=0.5, long T | 0.5 | 0.621 | partially reproduced |
| fitted exponent of Delta pi (Corollary 2.16), nu=0.5, T<=50 | 0.5 | 0.53 | reproduced |
| fitted exponent of Delta pi (Corollary 2.16), nu=0.5, long T | 0.5 | 0.621 | partially reproduced |
| fitted exponent of sup_x \|Delta pi_H\| / x (Theorem 2.17), nu=0.5, T<=50 | 0.5 | 0.339 | partially reproduced |
| fitted exponent of sup_x \|Delta pi_H\| / x (Theorem 2.17), nu=0.5, long T | 0.5 | 0.621 | partially reproduced |
| fitted exponent of sup_x \|Delta pi\| / x (Corollary 2.18), nu=0.5, T<=50 | 0.5 | 0.357 | partially reproduced |
| fitted exponent of sup_x \|Delta pi\| / x (Corollary 2.18), nu=0.5, long T | 0.5 | 0.621 | partially reproduced |
| bound: Delta pi_H (Theorem 2.15) = O(B_T^nu), nu=0.25 | exponent >= 0.25 | tail exponent 0.333, max ratio 0.00204 | reproduced |
| bound: Delta pi (Corollary 2.16) = O(B_T^nu), nu=0.25 | exponent >= 0.25 | tail exponent 0.333, max ratio 0.0582 | reproduced |
| bound: sup_x \|Delta pi_H\| / x (Theorem 2.17) = O(B_T^nu), nu=0.25 | exponent >= 0.25 | tail exponent 0.330, max ratio 0.00307 | reproduced |
| bound: sup_x \|Delta pi\| / x (Corollary 2.18) = O(B_T^nu), nu=0.25 | exponent >= 0.25 | tail exponent 0.330, max ratio 0.0887 | reproduced |
| fitted exponent of Delta pi_H (Theorem 2.15), nu=0.25, T<=50 | 0.25 | 0.267 | reproduced |
| fitted exponent of Delta pi_H (Theorem 2.15), nu=0.25, long T | 0.25 | 0.333 | partially reproduced |
| fitted exponent of Delta pi (Corollary 2.16), nu=0.25, T<=50 | 0.25 | 0.258 | reproduced |
| fitted exponent of Delta pi (Corollary 2.16), nu=0.25, long T | 0.25 | 0.333 | partially reproduced |
| fitted exponent of sup_x \|Delta pi_H\| / x (Theorem 2.17), nu=0.25, T<=50 | 0.25 | 0.222 | partially reproduced |
| fitted exponent of sup_x \|Delta pi_H\| / x (Theorem 2.17), nu=0.25, long T | 0.25 | 0.33 | partially reproduced |
| fitted exponent of sup_x \|Delta pi\| / x (Corollary 2.18), nu=0.25, T<=50 | 0.25 | 0.214 | partially reproduced |
| fitted exponent of sup_x \|Delta pi\| / x (Corollary 2.18), nu=0.25, long T | 0.25 | 0.33 | partially reproduced |
| Delta pi_H below the explicit bound of the proof of Theorem 2.15 | all cases | 63/63 | reproduced |

* **Riccati system (Proposition 3.10).** `C_gamma` and `beta_gamma` converge at 0.41-0.46 per
  year, and the limiting drift is negative for every `gamma` (`exp3_riccati.csv`, figure
  `exp3_riccati.png`).
* **Moment bounds.** Simulation under the drift (3.9) agrees with the exact Gaussian law;
  both quantities are flat in `T` up to 500 (`exp3_moment_bounds.csv`).
* **Rates.** For `nu = 0.5, 0.25` the fitted exponents on `T <= 50` are near `nu` for the
  hedging and total differences, while between the two longest horizons they equal 0.621 and
  0.333. These are the values of the model-specific exponent `sharp_exponent_of_R_T`
  (0.621, 0.336; see the first deviation below), which lies above `nu`. Numbers are in
  `exp3_rates.csv`, `exp3_differences.csv`, `exp3_long_horizons.csv`; figure `exp3_rates.png`.
* **nu = 1 on short horizons.** The signed total difference changes sign between `T = 5` and
  `T = 10` and the hedging difference between `T = 30` and `T = 40`, so a log-log fit over
  `T <= 50` does not measure a rate. At long horizons the exponents are 0.92-0.98.

## Collective investment: comparison of turnpike convergence rates under Pareto-optimal and linear sharing rules (Theorems 2.20-2.21, Remark 2.22)

**Setup.** The same quadratic market. Uniform Pareto weights and sharing shares. Exponents
`(p_1, ..., p_N)` as listed below; horizons 5 to 50 with 500,000 antithetic paths, horizons
100 to 400 from closed-form moments (Pareto rule) or by forward-measure sampling with 100,000
paths (linear rule).

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| p=(-3,-1) pareto: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.20) | exponent >= 0.5 | tail exponent 0.621, max ratio 0.228 | reproduced |
| p=(-3,-1) pareto: fitted exponent, T<=50 | 0.5 | 0.443 | partially reproduced |
| p=(-3,-1) pareto: fitted exponent, long T | 0.5 | 0.621 | partially reproduced |
| p=(-3,-1) linear: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.21) | exponent >= 1 | tail exponent 1.106, max ratio 0.4 | reproduced |
| p=(-3,-1) linear: fitted exponent, T<=50 | 1 | 0.949 | reproduced |
| p=(-3,-1) linear: fitted exponent, long T | 1 | 1.106 | partially reproduced |
| p=(-3,-1): linear-rule exponent above Pareto-rule exponent (Remark 2.22) | nu_L > nu_P | 1.106 vs 0.621 (long T) | reproduced |
| p=(-3,-1): Pareto error / linear error at T=400 | > 1 | 389 | reproduced |
| p=(-2,-1) pareto: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.20) | exponent >= 0.3333 | tail exponent 0.434, max ratio 0.136 | reproduced |
| p=(-2,-1) pareto: fitted exponent, T<=50 | 0.3333 | 0.28 | partially reproduced |
| p=(-2,-1) pareto: fitted exponent, long T | 0.3333 | 0.434 | partially reproduced |
| p=(-2,-1) linear: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.21) | exponent >= 1 | tail exponent 0.978, max ratio 0.604 | reproduced |
| p=(-2,-1) linear: fitted exponent, T<=50 | 1 | 0.603 | partially reproduced |
| p=(-2,-1) linear: fitted exponent, long T | 1 | 0.978 | reproduced |
| p=(-2,-1): linear-rule exponent above Pareto-rule exponent (Remark 2.22) | nu_L > nu_P | 0.978 vs 0.434 (long T) | reproduced |
| p=(-2,-1): Pareto error / linear error at T=400 | > 1 | 387 | reproduced |
| p=(-1.5,-0.5) pareto: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.20) | exponent >= 0.4 | tail exponent 0.581, max ratio 0.202 | reproduced |
| p=(-1.5,-0.5) pareto: fitted exponent, T<=50 | 0.4 | 0.399 | reproduced |
| p=(-1.5,-0.5) pareto: fitted exponent, long T | 0.4 | 0.581 | partially reproduced |
| p=(-1.5,-0.5) linear: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.21) | exponent >= 1 | tail exponent 0.988, max ratio 0.64 | reproduced |
| p=(-1.5,-0.5) linear: fitted exponent, T<=50 | 1 | 0.667 | partially reproduced |
| p=(-1.5,-0.5) linear: fitted exponent, long T | 1 | 0.988 | reproduced |
| p=(-1.5,-0.5): linear-rule exponent above Pareto-rule exponent (Remark 2.22) | nu_L > nu_P | 0.988 vs 0.581 (long T) | reproduced |
| p=(-1.5,-0.5): Pareto error / linear error at T=400 | > 1 | 93.1 | reproduced |
| p=(-3,-0.5) pareto: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.20) | exponent >= 0.625 | tail exponent 0.814, max ratio 0.375 | reproduced |
| p=(-3,-0.5) pareto: fitted exponent, T<=50 | 0.625 | 0.641 | reproduced |
| p=(-3,-0.5) pareto: fitted exponent, long T | 0.625 | 0.814 | partially reproduced |
| p=(-3,-0.5) linear: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.21) | exponent >= 1 | tail exponent 1.041, max ratio 0.656 | reproduced |
| p=(-3,-0.5) linear: fitted exponent, T<=50 | 1 | 1.056 | reproduced |
| p=(-3,-0.5) linear: fitted exponent, long T | 1 | 1.041 | reproduced |
| p=(-3,-0.5): linear-rule exponent above Pareto-rule exponent (Remark 2.22) | nu_L > nu_P | 1.041 vs 0.814 (long T) | reproduced |
| p=(-3,-0.5): Pareto error / linear error at T=400 | > 1 | 21.6 | reproduced |
| p=(-1.5,-1) pareto: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.20) | exponent >= 0.2 | tail exponent 0.261, max ratio 0.0758 | reproduced |
| p=(-1.5,-1) pareto: fitted exponent, T<=50 | 0.2 | 0.159 | partially reproduced |
| p=(-1.5,-1) pareto: fitted exponent, long T | 0.2 | 0.261 | partially reproduced |
| p=(-1.5,-1) linear: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.21) | exponent >= 0.5 | tail exponent 0.620, max ratio 0.118 | reproduced |
| p=(-1.5,-1) linear: fitted exponent, T<=50 | 0.5 | 0.333 | partially reproduced |
| p=(-1.5,-1) linear: fitted exponent, long T | 0.5 | 0.62 | partially reproduced |
| p=(-1.5,-1): linear-rule exponent above Pareto-rule exponent (Remark 2.22) | nu_L > nu_P | 0.620 vs 0.261 (long T) | reproduced |
| p=(-1.5,-1): Pareto error / linear error at T=400 | > 1 | 40.9 | reproduced |
| p=(-3,-2.5) pareto: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.20) | exponent >= 0.125 | tail exponent 0.121, max ratio 0.0345 | reproduced |
| p=(-3,-2.5) pareto: fitted exponent, T<=50 | 0.125 | 0.075 | partially reproduced |
| p=(-3,-2.5) pareto: fitted exponent, long T | 0.125 | 0.121 | reproduced |
| p=(-3,-2.5) linear: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.21) | exponent >= 0.5 | tail exponent 0.542, max ratio 0.0578 | reproduced |
| p=(-3,-2.5) linear: fitted exponent, T<=50 | 0.5 | 0.281 | partially reproduced |
| p=(-3,-2.5) linear: fitted exponent, long T | 0.5 | 0.542 | reproduced |
| p=(-3,-2.5): linear-rule exponent above Pareto-rule exponent (Remark 2.22) | nu_L > nu_P | 0.542 vs 0.121 (long T) | reproduced |
| p=(-3,-2.5): Pareto error / linear error at T=400 | > 1 | 76.5 | reproduced |
| p=(-4,-2,-0.5) pareto: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.20) | exponent >= 0.5 | tail exponent 0.725, max ratio 0.528 | reproduced |
| p=(-4,-2,-0.5) pareto: fitted exponent, T<=50 | 0.5 | 0.468 | reproduced |
| p=(-4,-2,-0.5) pareto: fitted exponent, long T | 0.5 | 0.725 | partially reproduced |
| p=(-4,-2,-0.5) linear: \|pi - pi^N\| = O(B_T^nu) (Theorem 2.21) | exponent >= 1 | tail exponent 1.035, max ratio 1.12 | reproduced |
| p=(-4,-2,-0.5) linear: fitted exponent, T<=50 | 1 | 0.656 | partially reproduced |
| p=(-4,-2,-0.5) linear: fitted exponent, long T | 1 | 1.035 | reproduced |
| p=(-4,-2,-0.5): linear-rule exponent above Pareto-rule exponent (Remark 2.22) | nu_L > nu_P | 1.035 vs 0.725 (long T) | reproduced |
| p=(-4,-2,-0.5): Pareto error / linear error at T=400 | > 1 | 33.1 | reproduced |
| RRA excess / leading term at x=1e+08, worst configuration | 1 | 0.9999 | reproduced |
| Assumption T1 for the Pareto aggregate with alpha = q_{N-1} - 1 | finite K | max K 0.93 | reproduced |

* The exponent of the linear rule between the longest horizons exceeds that of the Pareto
  rule in all seven configurations.
* The Pareto exponents at long horizons follow the model-specific exponent of the bounding
  term (`sharp_exponent_of_R_T` in `exp4_rates.csv`), which is larger than `nu_P`. Tail slope
  and that exponent differ by less than 0.003 for `(-3,-1)`, `(-2,-1)`, `(-1.5,-0.5)` and
  `(-3,-0.5)`, and by 0.011-0.031 for `(-1.5,-1)`, `(-3,-2.5)` and `(-4,-2,-0.5)`. The
  linear-rule cases with a risk-aversion gap of 0.5 behave the same way: 0.620 against 0.621
  for `(-1.5,-1)` and 0.542 against 0.546 for `(-3,-2.5)`.
* The linear rule does not have the smaller error at every horizon. The ratio of the Pareto
  error to the linear error for the total difference is below one for `T <= 30` in every
  configuration (the myopic part reaches 1.002 at `T = 30` in one), and both ratios exceed one
  in all configurations from `T = 100` on (`exp4_speed_ratio.csv`).
* Files: `exp4_differences.csv`, `exp4_long_horizons.csv`, `exp4_rra.csv`,
  `exp4_pareto_t1.csv`; figure `exp4_rates.png`.

## Deviations from the paper

* **Fitted exponents versus `nu`.** Theorems 2.10-2.21 give upper bounds `O(B_T^nu)`, not exact
  rates. In the proofs the error is bounded by `B_T + lam^alpha E[H_T^(1+alpha)]`. With
  `Lambda(g) = lim log E[H_T^g] / T` and `lam` of the order of `E[H_T^q]^(1/(1-q))`, this term
  decays like `B_T^s`, `s = [Lambda(1+alpha) - (1-nu) Lambda(q)] / Lambda(1)`. Hoelder's
  inequality gives `s >= nu`, with equality when `nu = 1` or `H_T` is deterministic. A fitted
  exponent above `nu` therefore agrees with the theorem, although it gets the verdict
  *partially* or *not reproduced* when compared with `nu` itself.
* **Finite horizons.** Slopes fitted over `T <= 50` are not yet asymptotic: the signed
  differences can change sign or decay at a pre-asymptotic speed. Longer horizons were added.
  Plain Monte Carlo of `E[H_T .]` degenerates there, so closed-form (or Feynman-Kac) moments
  and sampling under the `T`-forward measure are used.
* **Numerical scheme.** The paper prescribes none. Euler-Maruyama, antithetic paths, common
  random numbers across investors and batch-means standard errors are used. The regressor
  `B_T = E[H_T]` of the rate fits is computed from the Feynman-Kac equation (nonlinear market)
  or in closed form (quadratic market), not as the sample mean of `H_T`.
* **Parameters.** The paper gives no parameter values, utilities beyond its assumptions, or
  horizons; all are examples chosen in `src/config.py`.
* **Collective investment.** Uniform `beta_i` and `alpha_i`. The pairs `(-1.5,-0.5)` and
  `(-3,-0.5)` have risk-aversion gaps 1 and 2.5; `(-1.5,-1)` and `(-3,-2.5)` cover a gap of 0.5.
* **Factor drift of the nonlinear market.** A cubic drift term `-delta y^3` is not Lipschitz
  with bounded derivative, as Assumptions M1(iv) and M3(ii) require. The main results use
  `-delta y^3 / (1 + y^2)`; the cubic term is a sensitivity case.
* **Utility for `nu = 1`.** `I_1(z) = z^(q-1) + eps` does not satisfy `I(inf) = 0` (Inada
  condition, Definition 2.2). The main `nu = 1` utility uses `eps / (1 + z)`, which satisfies
  Assumption T1 with `alpha = 0`, in both markets. In the nonlinear market the constant form
  is reported separately; its optimiser exists only for `x > eps B_T`, and it is the `nu = 1`
  case of the simulated wealth processes. The long-horizon myopic exponent of the main utility
  is 1.17 and that of the constant form is 1.00 (`exp2_rates.csv`): `eps / (1 + z)` vanishes
  for large `z`, so it can decay faster than the bound for `alpha = 0`.

## Not reproduced

* The unspecified constants of the `O(.)` bounds cannot be compared; only exponents, explicit
  bounds from the proofs and error ratios are checked.
* The statements are checked on one-factor, one-stock examples only (`n = m = 1`); multi-asset
  and multi-factor cases are not run.
