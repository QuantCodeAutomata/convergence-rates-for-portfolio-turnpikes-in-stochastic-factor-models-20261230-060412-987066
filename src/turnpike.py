"""Difference between the feedback of a general investor and of its CRRA benchmark."""

from functools import partial

import numpy as np

from src import config
from src.feedback import (
    monte_carlo_se,
    multiplier,
    path_difference,
    path_moments,
    power_difference,
)
from src.market import Market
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
