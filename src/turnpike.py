"""Difference between the feedback of a general investor and of its CRRA benchmark."""

from collections.abc import Callable
from functools import partial

import numpy as np

from src import config
from src.feedback import (
    block_indices,
    monte_carlo_se,
    solve_decreasing,
    multiplier,
    path_difference,
    path_moments,
    power_difference,
)
from src.market import Market
from src.myopic import forward_measure_paths
from src.riccati import bond_price, moments
from src.simulation import snapshots
from src.utility import PowerSum, Utility

PARTS = ("myopic", "hedging", "total")


def local_coefficients(market: Market, y0: float) -> tuple[float, float, float]:
    """(theta(y0), a(y0), sigma) entering the feedback function."""
    y = np.array(y0, dtype=float)
    return float(market.theta(y)), float(market.a(y)), market.sigma


def path_based_difference(
    utility: Utility,
    x: float,
    coefficients: tuple[float, float, float],
    log_h: np.ndarray,
    sens: np.ndarray,
) -> dict[str, float]:
    """Signed pi^1 - pi^2 (myopic, hedging, total) from simulated paths."""
    theta, a, sigma = coefficients
    if isinstance(utility, PowerSum):
        moments, slopes = path_moments(utility.gammas, log_h, sens)
        return power_difference(utility, x, theta, a, sigma, moments, slopes)
    result = path_difference(utility, x, theta, a, sigma, log_h, sens)
    return {part: result[f"diff_{part}"] for part in PARTS}


def difference_with_se(
    utility: Utility,
    x: float,
    coefficients: tuple[float, float, float],
    log_h: np.ndarray,
    sens: np.ndarray,
    n_blocks: int = config.N_BLOCKS,
) -> tuple[dict[str, float], dict[str, float], dict[str, np.ndarray]]:
    """Full-sample difference, batch-means standard errors and per-block values."""
    estimator = partial(path_based_difference, utility, x, coefficients)
    value = estimator(log_h, sens)
    blocks: list[dict[str, float]] = []

    def record(block_h: np.ndarray, block_sens: np.ndarray) -> dict[str, float]:
        blocks.append(estimator(block_h, block_sens))
        return blocks[-1]

    se = monte_carlo_se(record, n_blocks, log_h, sens)
    per_block = {part: np.array([b[part] for b in blocks]) for part in PARTS}
    return value, se, per_block


def bound_term(
    utility: Utility,
    x: float,
    q: float,
    alpha: float,
    moment_q: float,
    bond: float,
    moment_1a: float,
) -> float:
    """R_T = B_T + lam^alpha E[H_T^(1+alpha)] of the proofs of Section 2.3.

    ``lam`` is the multiplier of ``utility`` at wealth x; for non-power
    utilities the leading-order value (E[H^q] / x)^(1/(1-q)) is used.
    """
    if isinstance(utility, PowerSum):
        moments = [moment_q if g == q else moment_1a for g in utility.gammas]
        lam = float(multiplier(utility, x, np.array(moments)))
    else:
        lam = (utility.leading()[0] * moment_q / x) ** (1.0 / (1.0 - q))
    return bond + lam**alpha * moment_1a


def proof_bound(
    constant_k: float,
    q: float,
    theta: float,
    a: float,
    sigma: float,
    r_term: float,
    ell: float | None = None,
) -> float:
    """Explicit bounds behind Theorems 2.10 and 2.15.

    Myopic: K (2 - q) |theta / sigma| R_T.  Hedging (``ell`` given):
    K (2 + q) |a / sigma| R_T ell_T with ell_T the largest E^{Q_T^g}|L_T|.
    """
    if ell is None:
        return constant_k * (2.0 - q) * abs(theta / sigma) * r_term
    return constant_k * (2.0 + q) * abs(a / sigma) * r_term * ell


def simulate_differences(
    market: Market,
    utilities: dict[str, Utility],
    x_grid: tuple[float, ...],
    horizons: tuple[float, ...],
    y0: float,
    n_paths: int,
    dt: float,
    seed: int,
    bond_of: Callable[[float], float],
) -> tuple[list[dict], dict[tuple[str, float], dict[str, np.ndarray]]]:
    """Monte Carlo differences for every utility, wealth level and horizon.

    All horizons and investors share the same Brownian paths.  The regressor
    B_T comes from ``bond_of``: the sample mean of the heavy-tailed H_T is
    biased at long horizons.

    Returns:
        ``rows`` with keys utility, T, x, bond, the parts of :data:`PARTS`
        (signed pi^1 - pi^2) and ``se_<part>``; and per ``(utility, x)`` the
        block values ``bond`` (constant across blocks) and the parts, shape
        ``(n_horizons, n_blocks)``.
    """
    coefficients = local_coefficients(market, y0)
    rows: list[dict] = []
    blocks: dict[tuple[str, float], dict[str, list]] = {}
    for horizon, state in snapshots(market, y0, horizons, n_paths, dt, seed):
        h = np.exp(state.log_h)
        ids = block_indices(n_paths, config.N_BLOCKS)
        bond = bond_of(horizon)
        bond_blocks = np.full(len(ids), bond)
        for label, utility in utilities.items():
            for x in x_grid:
                if x <= utility.floor() * h.mean():
                    continue
                value, se, per_block = difference_with_se(
                    utility, x, coefficients, state.log_h, state.sens
                )
                rows.append(
                    {"utility": label, "T": horizon, "x": x, "bond": bond, **value}
                    | {f"se_{part}": se[part] for part in PARTS}
                )
                store = blocks.setdefault((label, x), {k: [] for k in ("bond", *PARTS)})
                store["bond"].append(bond_blocks)
                for part in PARTS:
                    store[part].append(per_block[part])
    return rows, {
        key: {name: np.array(values) for name, values in store.items()}
        for key, store in blocks.items()
    }


def exact_differences(
    utilities: dict[str, PowerSum],
    x_grid: tuple[float, ...],
    horizons: tuple[float, ...],
    coefficients: tuple[float, float, float],
    moments_of: Callable[[tuple[float, ...]], tuple[np.ndarray, np.ndarray]],
) -> list[dict]:
    """Differences of power-sum investors from deterministic M_g and grad_y M_g.

    Args:
        moments_of: maps powers g to arrays ``(n_gamma, n_horizons)`` of M_g and
            its y-derivative, including g = 1 (the bond price).
    """
    rows = []
    for label, utility in utilities.items():
        values, slopes = moments_of(utility.gammas)
        bond = moments_of((1.0,))[0][0]
        for j, horizon in enumerate(horizons):
            for x in x_grid:
                if x <= utility.floor() * bond[j]:
                    continue
                difference = power_difference(
                    utility, x, *coefficients, values[:, j], slopes[:, j]
                )
                rows.append(
                    {"utility": label, "T": horizon, "x": x, "bond": float(bond[j]), **difference}
                )
    return rows


def forward_differences(
    market: Market,
    utilities: dict[str, Utility],
    x: float,
    horizons: tuple[float, ...],
    y0: float,
    n_paths: int,
    dt: float,
    seed: int,
) -> list[dict]:
    """Long-horizon differences in the quadratic model by sampling under Q_T^1.

    Plain Monte Carlo of E[H_T . ] degenerates for large T; under the T-forward
    measure every path carries the weight B_T.
    """
    theta, a, sigma = local_coefficients(market, y0)
    rows = []
    for horizon in horizons:
        log_h, sens, log_weight = forward_measure_paths(market, horizon, y0, n_paths, dt, seed)
        for label, utility in utilities.items():
            _, q = utility.leading()
            moment, slope = moments((q,), horizon, y0)
            result = path_difference(
                utility, x, theta, a, sigma, log_h, sens,
                float(moment[0]), float(slope[0]), log_weight,
            )
            rows.append(
                {"utility": label, "T": horizon, "x": x, "bond": bond_price(horizon, y0)}
                | {part: result[f"diff_{part}"] for part in PARTS}
            )
    return rows


def select(rows: list[dict], label: str, x: float, key: str) -> np.ndarray:
    """Column ``key`` of the rows of one utility and wealth level, ordered by T."""
    chosen = sorted(
        (r for r in rows if r["utility"] == label and r["x"] == x), key=lambda r: r["T"]
    )
    if not chosen:
        raise ValueError(f"no rows for {label}, x={x}")
    return np.array([r[key] for r in chosen])


def myopic_measure_differences(
    utility: Utility,
    x: float,
    theta: float,
    sigma: float,
    log_h: np.ndarray,
    gamma: float,
    gamma_moment: float,
    benchmark_moment: float,
) -> dict[str, float]:
    """Myopic and terminal-wealth differences from paths sampled under Q_T^gamma.

    With I1 = I2 + D the two differences are
    pi1 - pi2 = -theta/sigma E[H ((1-q) D + z D')(lam1 H)] and
    E[H |X1 - X2|] = E[H |D(lam1 H) - E[H D] H^(q-1) / E[H^q]|],
    so neither cancels large terms.  Since E[H F] = E[H^gamma] E^Q[H^(1-gamma) F],
    gamma = 1 + alpha offsets the growth z^alpha of D as z -> 0.

    Args:
        log_h: log H_T sampled under Q_T^gamma.
        gamma: power of the sampling measure.
        gamma_moment: E[H_T^gamma].
        benchmark_moment: E[H_T^q].

    Returns:
        Keys lam, myopic, gap.
    """
    c, q = utility.leading()
    weight = np.exp((1.0 - gamma) * log_h)

    def budget(log_lam: float) -> float:
        remainder, _ = utility.remainder(log_lam + log_h)
        lead = c * np.exp((q - 1.0) * log_lam) * benchmark_moment
        return float(lead + gamma_moment * np.mean(weight * remainder) - x)

    log_lam = solve_decreasing(budget, np.log(c * benchmark_moment / x) / (1.0 - q))
    remainder, z_derivative = utility.remainder(log_lam + log_h)
    myopic = -theta / sigma * gamma_moment * np.mean(
        weight * ((1.0 - q) * remainder + z_derivative)
    )
    expected = gamma_moment * np.mean(weight * remainder)
    residual = weight * remainder - expected / benchmark_moment * np.exp((q - gamma) * log_h)
    return {
        "lam": float(np.exp(log_lam)),
        "myopic": float(myopic),
        "gap": float(gamma_moment * np.mean(np.abs(residual))),
    }
