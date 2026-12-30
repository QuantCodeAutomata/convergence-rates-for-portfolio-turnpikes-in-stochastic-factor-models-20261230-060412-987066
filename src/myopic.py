"""Simulation under the myopic measures Q_T^gamma of Section 2.4 (quadratic model)."""

import numpy as np

from src import config
from src.market import Market
from src.pde import march
from src.riccati import bond_price, moments, myopic_kernel
from src.simulation import iterate_paths, step_count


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


def risk_neutral_bond(
    market: Market, y0: float, horizon: float, n_paths: int, dt: float, seed: int
) -> float:
    """B_T = E^Q[exp(-int_0^T r(Y_t) dt)] by simulating under the risk-neutral measure."""
    integral = np.zeros(n_paths)
    previous = None

    def kernel(t: float, y: np.ndarray) -> np.ndarray:
        return market.theta(y)

    for state in iterate_paths(market, y0, horizon, n_paths, dt, seed, kernel=kernel):
        if previous is not None:
            integral += market.r(previous.y) * dt
        previous = state
    return float(np.mean(np.exp(-integral)))


def myopic_measure_paths(
    market: Market,
    gamma: float,
    horizon: float,
    y0: float,
    n_paths: int,
    dt: float,
    seed: int,
) -> np.ndarray:
    """log H_T sampled under the myopic measure Q_T^gamma of a one-factor market.

    Under Q_T^gamma (Proposition 3.9) the Brownian motion is shifted by the kernel
    xi = gamma theta - a d_y log M_gamma(T - t, y), with M_gamma = E[H^gamma] from
    the Feynman-Kac grid, so that E[H_T F] = M_gamma(T) E^Q[H_T^(1 - gamma) F].
    """
    y_grid = np.linspace(-config.PDE_Y_BOUND, config.PDE_Y_BOUND, config.PDE_Y_POINTS)
    steps = step_count(horizon, dt)
    gradients = np.zeros((steps + 1, y_grid.size), dtype=np.float32)
    for k, moment in enumerate(march(market, gamma, y_grid, dt, steps), start=1):
        gradients[k] = np.gradient(np.log(moment), y_grid[1] - y_grid[0])

    def kernel(t: float, y: np.ndarray) -> np.ndarray:
        remaining = steps - int(round(t / dt))
        slope = np.interp(y, y_grid, gradients[remaining])
        return gamma * market.theta(y) - market.a(y) * slope

    for state in iterate_paths(market, y0, horizon, n_paths, dt, seed, kernel=kernel):
        pass
    return state.log_h
