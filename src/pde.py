"""Feynman-Kac solution of f(tau, y) = E^y[H_tau^gamma], a deterministic reference.

f solves f_tau = a^2 f_yy / 2 + (b - gamma a theta) f_y - (gamma r + gamma (1 - gamma) theta^2 / 2) f
with f(0, y) = 1.
"""

from collections.abc import Iterator

import numpy as np
from scipy.linalg import solve_banded

from src import config
from src.market import Market


def feynman_kac(
    market: Market,
    gamma: float,
    horizons: tuple[float, ...],
    y0: float,
    y_bound: float = config.PDE_Y_BOUND,
    points: int = config.PDE_Y_POINTS,
    dt: float = config.PDE_DT,
) -> tuple[np.ndarray, np.ndarray]:
    """Crank-Nicolson values f(T, y0) and f_y(T, y0) for increasing horizons T.

    The boundaries use one-sided differences for the drift and no diffusion,
    which is stable because the factor drift points into the domain.
    """
    if list(horizons) != sorted(set(horizons)) or horizons[0] <= 0:
        raise ValueError("horizons must be positive and strictly increasing")
    steps = [int(round(horizon / dt)) for horizon in horizons]
    y = np.linspace(-y_bound, y_bound, points)
    values, derivatives = [], []
    for step, f in enumerate(march(market, gamma, y, dt, steps[-1]), start=1):
        for _ in range(steps.count(step)):
            values.append(np.interp(y0, y, f))
            derivatives.append(np.interp(y0, y, np.gradient(f, y[1] - y[0])))
    return np.array(values), np.array(derivatives)


def march(
    market: Market, gamma: float, y: np.ndarray, dt: float, steps: int
) -> Iterator[np.ndarray]:
    """Yield f(k dt, .) on the grid ``y`` for k = 1, ..., steps."""
    points = y.size
    h = y[1] - y[0]
    theta = market.theta(y)
    diffusion = 0.5 * market.a(y) ** 2 / h**2
    drift = market.b(y) - gamma * market.a(y) * theta
    potential = gamma * market.r(y) + 0.5 * gamma * (1.0 - gamma) * theta**2

    lower = diffusion - drift / (2 * h)
    upper = diffusion + drift / (2 * h)
    diagonal = -2.0 * diffusion - potential
    diagonal[0] = -drift[0] / h - potential[0]
    upper[0] = drift[0] / h
    diagonal[-1] = drift[-1] / h - potential[-1]
    lower[-1] = -drift[-1] / h

    banded = np.zeros((3, points))
    banded[0, 1:] = -0.5 * dt * upper[:-1]
    banded[1] = 1.0 - 0.5 * dt * diagonal
    banded[2, :-1] = -0.5 * dt * lower[1:]

    f = np.ones(points)
    for _ in range(steps):
        rhs = (1.0 + 0.5 * dt * diagonal) * f
        rhs[:-1] += 0.5 * dt * upper[:-1] * f[1:]
        rhs[1:] += 0.5 * dt * lower[1:] * f[:-1]
        f = solve_banded((1, 1), banded, rhs, check_finite=False)
        yield f


def reference_moments(
    market: Market, gammas: tuple[float, ...], horizons: tuple[float, ...], y0: float
) -> tuple[np.ndarray, np.ndarray]:
    """M_g and grad_y M_g for all powers, shape ``(len(gammas), len(horizons))``."""
    solutions = [feynman_kac(market, g, horizons, y0) for g in gammas]
    return np.stack([s[0] for s in solutions]), np.stack([s[1] for s in solutions])


def yield_exponent(market: Market, gamma: float, horizon: float = 200.0) -> float:
    """Lambda(gamma) = lim log E[H_T^gamma] / T from the slope between T and 3T/2."""
    values, _ = feynman_kac(market, gamma, (horizon, 1.5 * horizon), float(config.FACTOR_Y0))
    return float(np.log(values[1] / values[0]) / (0.5 * horizon))
