"""Feedback functions of Proposition 2.7 for one factor and one stock.

pi(tau, x, y) = pi^M + pi^H with
    pi^M = -(theta / sigma) E[H lam H I'(lam H)],
    pi^H = (a / sigma) E[grad_y H (I(lam H) + lam H I'(lam H))],
where lam solves x = E[H I(lam H)] and grad_y H = -H L.
"""

from collections.abc import Callable

import numpy as np
from scipy.optimize import brentq

from src.utility import PowerSum, Utility, solve_log_sum


def block_indices(n_paths: int, n_blocks: int) -> list[np.ndarray]:
    """Disjoint path blocks that keep antithetic pairs (i, i + n/2) together."""
    half = n_paths // 2
    if n_blocks < 2 or half < n_blocks:
        raise ValueError("need at least two blocks with one antithetic pair each")
    return [np.concatenate([ids, ids + half]) for ids in np.array_split(np.arange(half), n_blocks)]


def monte_carlo_se(
    estimator: Callable[..., dict[str, float]], n_blocks: int, *arrays: np.ndarray
) -> dict[str, float]:
    """Batch-means standard error of every entry returned by ``estimator(*arrays)``."""
    blocks = [
        estimator(*[a[ids] for a in arrays])
        for ids in block_indices(arrays[0].shape[0], n_blocks)
    ]
    return {
        key: float(np.std([b[key] for b in blocks], ddof=1) / np.sqrt(n_blocks))
        for key in blocks[0]
    }


def path_moments(
    gammas: tuple[float, ...],
    log_h: np.ndarray,
    sens: np.ndarray,
    bond_price: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo M_g = E[H^g] and grad_y M_g = -g E[H^g L].

    Args:
        gammas: powers g.
        log_h: log H per path, shape ``(..., n_paths)``.
        sens: L per path, same shape.
        bond_price: known E[H]; if given, H is used as a control variate for M_g.

    Returns:
        Arrays of shape ``(len(gammas), ...)``.
    """
    moments, slopes = [], []
    for g in gammas:
        power = np.exp(g * log_h)
        mean = power.mean(axis=-1)
        slopes.append(-g * (power * sens).mean(axis=-1))
        if bond_price is not None:
            control = np.exp(log_h)
            centred = control - control.mean()
            variance = np.mean(centred**2)
            if variance > 0:
                beta = np.mean(centred * power) / variance
                mean = mean - beta * (control.mean() - bond_price)
        moments.append(mean)
    return np.stack(moments), np.stack(slopes)


def multiplier(utility: PowerSum, x: np.ndarray | float, moments: np.ndarray) -> np.ndarray:
    """lam solving x = sum_i c_i lam^(g_i - 1) M_i (the budget equation)."""
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        raise ValueError("wealth must be positive")
    log_coeffs = [np.log(c * m) for c, m in zip(utility.coeffs, moments)]
    slopes = [g - 1.0 for g in utility.gammas]
    return np.exp(solve_log_sum(log_coeffs, slopes, np.log(x)))


def power_feedback(
    utility: PowerSum,
    x: np.ndarray | float,
    theta: np.ndarray | float,
    a: np.ndarray | float,
    sigma: float,
    moments: np.ndarray,
    slopes: np.ndarray,
) -> dict[str, np.ndarray]:
    """Feedback of a power-sum utility from M_g and grad_y M_g (any source).

    pi^M = (theta / sigma) sum c (1 - g) lam^(g-1) M_g and
    pi^H = (a / sigma) sum c lam^(g-1) grad_y M_g.

    Returns:
        Keys ``lam``, ``myopic``, ``hedging``, ``total``.
    """
    lam = multiplier(utility, x, moments)
    scale = [c * lam ** (g - 1.0) for c, g in zip(utility.coeffs, utility.gammas)]
    myopic = theta / sigma * sum(
        s * (1.0 - g) * m for s, g, m in zip(scale, utility.gammas, moments)
    )
    hedging = a / sigma * sum(s * d for s, d in zip(scale, slopes))
    return {"lam": lam, "myopic": myopic, "hedging": hedging, "total": myopic + hedging}


def power_difference(
    utility: PowerSum,
    x: float,
    theta: float,
    a: float,
    sigma: float,
    moments: np.ndarray,
    slopes: np.ndarray,
) -> dict[str, float]:
    """pi^1 - pi^2 against the CRRA investor with the leading exponent q of ``utility``.

    Uses the budget equation to cancel the common term analytically:
    pi^1 - pi^2 = (1/sigma) sum_{g != q} c lam^(g-1) M_g
                  [(q - g) theta + a (grad M_g / M_g - grad M_q / M_q)].

    Returns:
        Keys ``myopic``, ``hedging``, ``total`` (signed differences).
    """
    lam = multiplier(utility, x, moments)
    _, q = utility.leading()
    lead = utility.gammas.index(q)
    bench_slope = slopes[lead] / moments[lead]
    myopic, hedging = 0.0, 0.0
    for c, g, m, d in zip(utility.coeffs, utility.gammas, moments, slopes):
        if g == q:
            continue
        weight = c * lam ** (g - 1.0) * m
        myopic += theta / sigma * weight * (q - g)
        hedging += a / sigma * weight * (d / m - bench_slope)
    return {
        "myopic": float(myopic),
        "hedging": float(hedging),
        "total": float(myopic + hedging),
    }


def solve_decreasing(gap: Callable[[float], float], start: float) -> float:
    """Root of a strictly decreasing function of log lam, bracketed from ``start``."""
    low, high = start - 1.0, start + 1.0
    for width in range(1, 200):
        if gap(low) > 0:
            break
        low -= width
    for width in range(1, 200):
        if gap(high) < 0:
            break
        high += width
    return float(brentq(gap, low, high, xtol=1e-12, rtol=1e-14))


def path_difference(
    utility: Utility,
    x: float,
    theta: float,
    a: float,
    sigma: float,
    log_h: np.ndarray,
    sens: np.ndarray,
    bench_moment: float | None = None,
    bench_slope: float | None = None,
    log_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Feedback of any utility and its difference to the CRRA investor with exponent q.

    I(z) = c z^(q-1) + D(z) splits the expectations of Proposition 2.7, so that
    the difference to the CRRA feedback only involves D and needs no cancellation:
    pi - pi^CRRA = (1/sigma) {-d0 [(1-q) theta + a grad M_q / M_q]
                              - theta E[H z D'] + a E[grad H (D + z D')]},
    with z = lam H and d0 = E[H D(lam H)].  The budget equation reads
    x = c lam^(q-1) M_q + d0.

    Args:
        utility: provides ``leading()`` = (c, q) and ``remainder`` = (D, z D').
        x, theta, a, sigma: wealth and coefficients at the current factor value.
        log_h, sens: log H and L per path.
        bench_moment: M_q = E[H^q]; Monte Carlo on the same paths if omitted.
        bench_slope: grad_y M_q, supplied together with ``bench_moment``.
        log_weight: log of the factor turning a path average into E[H . ];
            ``log_h`` (plain Monte Carlo) if omitted.

    Returns:
        ``lam``, ``myopic``, ``hedging``, ``total`` of the investor and
        ``diff_myopic``, ``diff_hedging``, ``diff_total`` against the CRRA investor.
    """
    c, q = utility.leading()
    if bench_moment is None:
        moment, slope = path_moments((q,), log_h, sens)
        bench_moment, bench_slope = float(moment[0]), float(slope[0])
    weight = np.exp(log_h if log_weight is None else log_weight)

    def gap(log_lam: float) -> float:
        lead = c * np.exp((q - 1.0) * log_lam) * bench_moment
        remainder, _ = utility.remainder(log_lam + log_h)
        return float(lead + np.mean(weight * remainder) - x)

    lam_log = solve_decreasing(gap, np.log(c * bench_moment / x) / (1.0 - q))
    remainder, z_derivative = utility.remainder(lam_log + log_h)
    d0 = float(np.mean(weight * remainder))
    log_slope = bench_slope / bench_moment
    diff_myopic = -theta / sigma * (
        (1.0 - q) * d0 + float(np.mean(weight * z_derivative))
    )
    diff_hedging = a / sigma * (
        -float(np.mean(weight * sens * (remainder + z_derivative))) - d0 * log_slope
    )
    myopic = theta / sigma * (1.0 - q) * x + diff_myopic
    hedging = a / sigma * x * log_slope + diff_hedging
    return {
        "lam": float(np.exp(lam_log)),
        "myopic": float(myopic),
        "hedging": float(hedging),
        "total": float(myopic + hedging),
        "diff_myopic": float(diff_myopic),
        "diff_hedging": float(diff_hedging),
        "diff_total": float(diff_myopic + diff_hedging),
    }


def estimate_feedback(
    utility: PowerSum,
    x: float,
    theta: float,
    a: float,
    sigma: float,
    log_h: np.ndarray,
    sens: np.ndarray,
    bond_price: float | None = None,
) -> dict[str, float]:
    """Monte Carlo estimator of Proposition 2.7 for a power-sum utility."""
    moments, slopes = path_moments(utility.gammas, log_h, sens, bond_price)
    result = power_feedback(utility, x, theta, a, sigma, moments, slopes)
    return {key: float(value) for key, value in result.items()}


def direct_feedback(
    utility: Utility,
    x: float,
    theta: float,
    a: float,
    sigma: float,
    log_h: np.ndarray,
    sens: np.ndarray,
    budget_log_h: np.ndarray | None = None,
) -> dict[str, float]:
    """Proposition 2.7 written literally with I and z I'(z) on every path.

    Args:
        budget_log_h: paths on which x = E[H I(lam H)] is solved; the pricing
            paths ``log_h`` if omitted.

    Returns:
        ``lam``, ``myopic``, ``hedging``, ``total`` and ``budget_on_pricing``,
        the value of E[H I(lam H)] on the pricing paths.
    """
    if x <= 0:
        raise ValueError("wealth must be positive")
    budget = log_h if budget_log_h is None else budget_log_h

    def gap(log_lam: float) -> float:
        return float(np.mean(np.exp(budget) * utility.inverse(log_lam + budget)) - x)

    c, q = utility.leading()
    start = np.log(c * np.mean(np.exp(q * budget)) / x) / (1.0 - q)
    log_lam = solve_decreasing(gap, start)
    h = np.exp(log_h)
    wealth_value = utility.inverse(log_lam + log_h)
    z_derivative = utility.z_dinverse(log_lam + log_h)
    myopic = -theta / sigma * float(np.mean(h * z_derivative))
    hedging = a / sigma * float(np.mean(-h * sens * (wealth_value + z_derivative)))
    return {
        "lam": float(np.exp(log_lam)),
        "myopic": myopic,
        "hedging": hedging,
        "total": myopic + hedging,
        "budget_on_pricing": float(np.mean(h * wealth_value)),
    }
