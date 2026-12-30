"""Simulation under the myopic measures Q_T^gamma of Section 2.4 (quadratic model)."""

import numpy as np

from src.market import Market
from src.riccati import bond_price, moments, myopic_kernel
from src.simulation import iterate_paths


def density_check(
    market: Market,
    gamma: float,
    horizon: float,
    y0: float,
    n_paths: int,
    dt: float,
    seed: int,
) -> dict[str, float]:
    """Compare H_T^gamma / E[H_T^gamma] with E(-int xi^gamma dW)_T path by path.

    Returns:
        ``mean_density`` = E of the exponential martingale (1 in theory) and
        ``mean_abs_rel_gap`` = E|density - H^gamma/E[H^gamma]| / E[density].
    """
    kernel = myopic_kernel(gamma, horizon, dt)
    log_density = np.zeros(n_paths)
    previous = None
    for state in iterate_paths(market, y0, horizon, n_paths, dt, seed):
        if previous is not None:
            xi = kernel(previous.t, previous.y)
            log_density -= xi * state.dw + 0.5 * xi**2 * dt
        previous = state
    density = np.exp(log_density)
    normaliser = moments((gamma,), horizon, y0)[0][0]
    ratio = np.exp(gamma * previous.log_h) / normaliser
    return {
        "mean_density": float(density.mean()),
        "mean_abs_rel_gap": float(np.mean(np.abs(density - ratio)) / density.mean()),
    }


def moment_bounds(
    market: Market,
    gamma: float,
    horizon: float,
    y0: float,
    n_paths: int,
    dt: float,
    seed: int,
) -> dict[str, float]:
    """sup_{t<=T} E^Q|Y_t|^2 and E^Q|L_T| by simulating Y under the drift (3.9)."""
    kernel = myopic_kernel(gamma, horizon, dt)
    sup_second = 0.0
    for state in iterate_paths(market, y0, horizon, n_paths, dt, seed, kernel=kernel):
        sup_second = max(sup_second, float(np.mean(state.y**2)))
    return {"sup_second_moment": sup_second, "abs_l": float(np.mean(np.abs(state.sens)))}


def forward_measure_paths(
    market: Market,
    horizon: float,
    y0: float,
    n_paths: int,
    dt: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Importance sampling under the T-forward measure Q_T^1.

    E[H_T F] = B_T E^{Q^1}[F], so the log weight of every path is log B_T.

    Returns:
        ``log_h``, ``sens`` (L_T) and ``log_weight`` per path.
    """
    kernel = myopic_kernel(1.0, horizon, dt)
    for state in iterate_paths(market, y0, horizon, n_paths, dt, seed, kernel=kernel):
        pass
    log_weight = np.full(n_paths, np.log(bond_price(horizon, y0)))
    return state.log_h, state.sens, log_weight
