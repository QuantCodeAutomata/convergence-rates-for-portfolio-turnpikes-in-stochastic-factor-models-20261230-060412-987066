"""Convergence-rate regressions against the bond price B_T and their theoretical values."""

from collections.abc import Callable

import numpy as np
from scipy.stats import linregress


def loglog_slope(bond: np.ndarray, difference: np.ndarray) -> tuple[float, float]:
    """OLS slope and standard error of log |difference| on log B_T."""
    bond, difference = np.asarray(bond, float), np.abs(np.asarray(difference, float))
    if bond.size < 2 or bond.shape != difference.shape:
        raise ValueError("need matching arrays with at least two horizons")
    if np.any(bond <= 0) or np.any(difference <= 0):
        raise ValueError("bond prices and differences must be positive")
    fit = linregress(np.log(bond), np.log(difference))
    return float(fit.slope), float(fit.stderr)


def block_slope(bond_blocks: np.ndarray, difference_blocks: np.ndarray) -> float:
    """Monte Carlo standard error of the slope from per-block values.

    Args:
        bond_blocks, difference_blocks: arrays of shape ``(n_horizons, n_blocks)``.
    """
    slopes = [
        loglog_slope(bond_blocks[:, j], difference_blocks[:, j])[0]
        for j in range(bond_blocks.shape[1])
    ]
    return float(np.std(slopes, ddof=1) / np.sqrt(len(slopes)))


def tail_slope(bond: np.ndarray, difference: np.ndarray) -> float:
    """Slope between the two longest horizons, a proxy for the asymptotic rate."""
    return loglog_slope(bond[-2:], np.abs(difference[-2:]))[0]


def fit_rate(
    bond: np.ndarray,
    difference: np.ndarray,
    bond_blocks: np.ndarray | None = None,
    difference_blocks: np.ndarray | None = None,
) -> tuple[float, float]:
    """OLS rate and its standard error (path blocks if given, else regression)."""
    slope, stderr = loglog_slope(bond, difference)
    if bond_blocks is not None:
        stderr = block_slope(bond_blocks, difference_blocks)
    return slope, stderr


def sharp_exponent(yield_exponent: Callable[[float], float], q: float, alpha: float) -> float:
    """Exact rate of lam^alpha E[H^(1+alpha)] in units of log B_T.

    With Lambda(g) = lim log E[H_T^g] / T and lam ~ E[H_T^q]^(1/(1-q)), the term
    that bounds the turnpike error in the proofs of Section 2.3 decays like
    B_T^s with s = [Lambda(1 + alpha) - (1 - nu) Lambda(q)] / Lambda(1).
    Hoelder's inequality gives s >= nu.
    """
    nu = 1.0 - alpha / (q - 1.0)
    return (yield_exponent(1.0 + alpha) - (1.0 - nu) * yield_exponent(q)) / yield_exponent(1.0)


def verdict(value: float, reference: float) -> str:
    """Within 10% of the reference: reproduced; beyond 50% or wrong sign: not reproduced."""
    if reference == 0 or np.sign(value) != np.sign(reference):
        return "not reproduced"
    gap = abs(value - reference) / abs(reference)
    if gap <= 0.10:
        return "reproduced"
    return "not reproduced" if gap > 0.50 else "partially reproduced"


def zero_verdict(value: float, tolerance: float) -> str:
    """Verdict of a quantity that is zero in theory, against its noise or rounding level."""
    gap = abs(value)
    if gap <= tolerance:
        return "reproduced"
    return "partially reproduced" if gap <= 2.0 * tolerance else "not reproduced"


def claim_verdict(holds: list[bool]) -> str:
    """Verdict of a qualitative statement checked over several cases."""
    if not holds:
        raise ValueError("no cases to judge")
    if all(holds):
        return "reproduced"
    return "partially reproduced" if 2 * sum(holds) > len(holds) else "not reproduced"


def metric_row(metric: str, paper: str, value: float | str, verdict_text: str) -> dict:
    """One line of an experiment summary table."""
    return {"metric": metric, "paper": paper, "replication": value, "verdict": verdict_text}


def bound_verdict(tail: float, exponent: float) -> str:
    """Verdict of Delta = O(B_T^exponent): the fitted tail exponent must not fall short.

    Delta / B_T^exponent stays bounded as B_T -> 0 exactly when the asymptotic
    exponent of Delta is at least ``exponent``; faster decay satisfies the bound.
    """
    if not np.isfinite(tail):
        raise ValueError("tail exponent is not finite")
    if tail >= 0.9 * exponent:
        return "reproduced"
    return "partially reproduced" if tail >= 0.5 * exponent else "not reproduced"


def max_ratio(bond: np.ndarray, difference: np.ndarray, exponent: float) -> float:
    """max over the horizons of Delta / B_T^exponent, the empirical constant of the bound."""
    return float(np.max(np.abs(difference) / np.asarray(bond) ** exponent))
