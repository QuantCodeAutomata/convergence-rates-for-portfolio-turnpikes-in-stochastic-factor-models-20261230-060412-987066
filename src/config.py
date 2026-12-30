"""Experiment parameters.

The paper states no numerical values; every market and utility parameter below is
an example chosen to satisfy the assumptions cited next to it.
"""

# --- Shared numerics -------------------------------------------------------
SEED = 12345  # base seed of the Brownian increments (-); not specified in the paper
DT = 0.02  # Euler-Maruyama step (years); not specified in the paper
N_BLOCKS = 20  # path blocks for Monte Carlo standard errors (-); not specified in the paper
SIGMA_S = 0.2  # stock volatility sigma (1/sqrt(year)), model (2.1); not specified in the paper

# --- Nonlinear one-factor market, model (2.1) ------------------------------
FACTOR_KAPPA = 0.5  # mean-reversion speed of the factor (1/year); not specified in the paper
FACTOR_THETA_BAR = 0.1  # mean-reversion level (-); not specified in the paper
FACTOR_DELTA = 0.05  # weight of the nonlinear drift term (1/year); not specified in the paper
FACTOR_SIGMA_Y = 0.3  # factor volatility a, bounded per Assumption M1(iv); not specified in the paper
FACTOR_Y0 = 0.1  # initial factor value y (-); not specified in the paper
RATE_BASE = 0.02  # r(y) = RATE_BASE + RATE_TANH * tanh(y) (1/year); not specified in the paper
RATE_TANH = 0.05  # tanh coefficient of the short rate (1/year); not specified in the paper
MPR_CONST = 0.3  # theta(y) = MPR_CONST + MPR_SLOPE * y, linear growth per M1(iii); not specified in the paper
MPR_SLOPE = -0.5  # slope of the market price of risk (-); not specified in the paper

# --- Black-Scholes degeneration of the factor market -----------------------
BS_RATE = 0.03  # constant short rate (1/year); not specified in the paper
BS_MPR = 0.3  # constant market price of risk (-); not specified in the paper
BS_SIGMA_Y = 0.0  # factor volatility, no factor risk (-); not specified in the paper

# --- Quadratic term structure model, (2.10)-(2.11), Assumptions M4-M5 ------
QTSM_DRIFT_CONST = 0.05  # b in dY = (b + B Y) dt + Lambda dW (1/year); not specified in the paper
QTSM_DRIFT_SLOPE = -0.5  # B, stable per Assumption M5(i) (1/year); not specified in the paper
QTSM_LAMBDA = 0.2  # Lambda, factor volatility (-); not specified in the paper
QTSM_SIGMA = 0.2  # Sigma, stock volatility, invertible per M4(i) (-); not specified in the paper
QTSM_MPR_CONST = 0.3  # a in theta(y) = a + A y (-); not specified in the paper
QTSM_MPR_SLOPE = -0.5  # A (-); not specified in the paper
QTSM_R0 = 0.03  # r0 of r(y) = r0 + r1 y + R2 y^2 / 2 (1/year); not specified in the paper
QTSM_R1 = 0.01  # r1 (1/year); not specified in the paper
QTSM_R2 = 0.05  # R2 >= 0 per Assumption M4(ii) (1/year); not specified in the paper
QTSM_Y0 = 0.1  # initial factor value y (-); not specified in the paper

# --- Utilities of the turnpike experiments (Assumption T1) -----------------
CRRA_P = -1.0  # exponent p of the benchmark CRRA utility u_p (-), Section 2.3; value not specified in the paper
UTILITY_EPS = 0.5  # eps in I1(z) = z^(q-1) + eps z^alpha (-); not specified in the paper
# alpha = fraction * (q - 1); nu = 1 - fraction (-), Assumption T1; values not specified in the paper
ALPHA_FRACTIONS = (0.0, 0.5, 0.75)
WEALTH_X = 1.0  # initial wealth x (-); not specified in the paper
UNIFORM_X_GRID = (0.1, 0.2, 1.0)  # wealth levels for sup over x > 0.1 (Theorems 2.12, 2.17); not specified in the paper

# --- Experiment 1: flow representation, Theorem 2.5 / Proposition 2.7 ------
EXP1_TAUS = (0.5, 1.0, 2.0, 5.0, 10.0)  # remaining horizons tau (years); not specified in the paper
EXP1_X_GRID = (0.1, 1.0, 10.0)  # initial wealth levels (-); not specified in the paper
EXP1_Y_GRID = (-0.5, 0.1, 1.0)  # initial factor values (-); not specified in the paper
EXP1_STEPS_PER_YEAR = 200  # Euler-Maruyama steps per year (-); not specified in the paper
EXP1_N_PATHS = 200_000  # antithetic Monte Carlo paths (-); not specified in the paper
EXP1_CRRA_EXPONENTS = (-1.0, -3.0)  # CRRA exponents p of the Black-Scholes benchmark (-); not specified in the paper
EXP1_GRADIENT_BUMP = 1e-3  # bump in y of the finite-difference check of grad_y (-); not specified in the paper
EXP1_WEALTH_HORIZON = 5.0  # horizon T of the wealth-process check (years); not specified in the paper
EXP1_WEALTH_N_PATHS = 100_000  # paths of the wealth-process check (-); not specified in the paper

# --- Experiment 2: myopic turnpike, Theorems 2.10, 2.12, 2.13 --------------
EXP2_HORIZONS = (2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0)  # horizons T (years); not specified in the paper
EXP2_LONG_HORIZONS = (60.0, 100.0, 200.0, 400.0, 600.0)  # extra horizons for the asymptotic slope (years); not specified in the paper
EXP2_N_PATHS = 500_000  # antithetic Monte Carlo paths per horizon (-); not specified in the paper
EXP2_LONG_N_PATHS = 40_000  # paths per sampling measure of the long horizons (-); not specified in the paper
EXP2_RRA_X_RANGE = (10.0, 1e6)  # wealth range of the RRA fit, Proposition 2.9 (-); not specified in the paper
EXP2_WEALTH_HORIZONS = (2.0, 5.0, 10.0, 20.0, 40.0)  # horizons of the wealth simulation (years); not specified in the paper
EXP2_WEALTH_N_PATHS = 100_000  # paths of the wealth simulation (-); not specified in the paper
EXP2_TABLE_Y_RANGE = (-3.0, 3.0)  # factor grid of the feedback tables (-); not specified in the paper
EXP2_TABLE_Y_POINTS = 61  # nodes of the factor grid (-); not specified in the paper
EXP2_TABLE_TAU_STEP = 0.1  # remaining-horizon spacing of the feedback tables (years); not specified in the paper
EXP2_TABLE_N_PATHS = 20_000  # antithetic paths per factor node of the tables (-); not specified in the paper
PDE_Y_BOUND = 4.0  # half-width of the Feynman-Kac grid (-); not specified in the paper
PDE_Y_POINTS = 1601  # nodes of the Feynman-Kac grid (-); not specified in the paper
PDE_DT = 0.02  # Crank-Nicolson step (years); not specified in the paper

# --- Experiment 3: hedging turnpike, Theorem 2.15, Propositions 3.9-3.12 ---
EXP3_HORIZONS = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)  # horizons T (years); not specified in the paper
EXP3_LONG_HORIZONS = (100.0, 150.0, 200.0, 300.0, 400.0)  # horizons of the closed-form values (years); not specified in the paper
EXP3_N_PATHS = 500_000  # antithetic Monte Carlo paths per horizon (-); not specified in the paper
EXP3_MYOPIC_N_PATHS = 200_000  # paths under the myopic measures Q_T^gamma (-); not specified in the paper
EXP3_LONG_N_PATHS = 100_000  # paths of the importance-sampled long horizons (-); not specified in the paper
EXP3_DENSITY_HORIZON = 10.0  # horizon of the density check, Proposition 3.9 (years); not specified in the paper
RICCATI_TAU_MAX = 200.0  # integration horizon of the Riccati system (years); not specified in the paper
RICCATI_RTOL = 1e-11  # relative tolerance of the Riccati integration (-); not specified in the paper
RICCATI_ATOL = 1e-13  # absolute tolerance of the Riccati integration (-); not specified in the paper
MOMENT_BOUND_LONG_HORIZONS = (100.0, 200.0, 500.0)  # horizons of the exact moment check (years); not specified in the paper

# --- Experiment 4: collective investment, Theorems 2.20-2.21 ---------------
# CRRA exponents (p_1, ..., p_N) with p_1 < ... < p_N <= 0, Section 2.5; values not specified in the paper
EXP4_CONFIGS = (
    (-3.0, -1.0),
    (-2.0, -1.0),
    (-1.5, -0.5),
    (-3.0, -0.5),
    (-1.5, -1.0),
    (-3.0, -2.5),
    (-4.0, -2.0, -0.5),
)
EXP4_HORIZONS = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)  # horizons T (years); not specified in the paper
EXP4_LONG_HORIZONS = (100.0, 150.0, 200.0, 300.0, 400.0)  # horizons for the asymptotic slope (years); not specified in the paper
EXP4_N_PATHS = 500_000  # antithetic Monte Carlo paths per horizon (-); not specified in the paper
EXP4_LONG_N_PATHS = 100_000  # paths of the importance-sampled long horizons (-); not specified in the paper
EXP4_RRA_X_GRID = (1e2, 1e4, 1e6, 1e8)  # wealth levels of the RRA expansion check (-); not specified in the paper
