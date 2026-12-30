"""Euler-Maruyama simulation of (Y, H, L) used by Theorem 2.5 and Proposition 2.7."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from data.generate_synthetic import antithetic_increments
from src.market import Market

Kernel = Callable[[float, np.ndarray], np.ndarray]


@dataclass
class PathState:
    """State of all paths at time ``t``.

    Attributes:
        t: elapsed time (years).
        y: factor Y_t.
        flow: first variation grad_y Y_t.
        log_h: log of the state price density H_t.
        sens: L_t of Section 2.2, so that grad_y H_t = -H_t L_t.
        dw: increment of the P-Brownian motion over the step that ended at ``t``.
    """

    t: float
    y: np.ndarray
    flow: np.ndarray
    log_h: np.ndarray
    sens: np.ndarray
    dw: np.ndarray


def step_count(horizon: float, dt: float) -> int:
    """Number of steps of size ``dt`` covering ``horizon``, which must be a multiple."""
    steps = int(round(horizon / dt))
    if steps < 0 or not np.isclose(steps * dt, horizon):
        raise ValueError(f"horizon {horizon} is not a multiple of dt {dt}")
    return steps


def iterate_paths(
    market: Market,
    y0: float | np.ndarray,
    horizon: float,
    n_paths: int,
    dt: float,
    seed: int,
    kernel: Kernel | None = None,
) -> Iterator[PathState]:
    """Yield the joint state of the paths at t = 0, dt, ..., horizon.

    The scheme is the Euler discretisation of model (2.1), of the variational
    equation of grad_y Y and of L_t; its first variation is consistent, so
    -H L is the exact y-derivative of the discrete H.

    Args:
        market: model coefficients.
        y0: initial factor value; an array of shape ``(m,)`` simulates ``m``
            starting points on common increments (state shape ``(m, n_paths)``).
        horizon: final time (years).
        n_paths: number of antithetic paths.
        dt: time step (years).
        seed: seed of the increments.
        kernel: optional Girsanov kernel xi(t, y); the increments are then drawn
            under the new measure and dW = dW_new - xi dt.
    """
    start = np.asarray(y0, dtype=float)
    shape = (n_paths,) if start.ndim == 0 else (start.size, n_paths)
    y = np.broadcast_to(start[..., None], shape).copy()
    flow = np.ones(shape)
    log_h = np.zeros(shape)
    sens = np.zeros(shape)
    yield PathState(0.0, y, flow, log_h, sens, np.zeros(n_paths))
    steps = step_count(horizon, dt)
    increments = antithetic_increments(seed, n_paths, steps, dt)
    for k, dw in enumerate(increments):
        if kernel is not None:
            dw = dw - kernel(k * dt, y) * dt
        theta, dtheta = market.theta(y), market.dtheta(y)
        log_h = log_h - (market.r(y) + 0.5 * theta**2) * dt - theta * dw
        sens = sens + flow * ((market.dr(y) + dtheta * theta) * dt + dtheta * dw)
        flow = flow * (1.0 + market.db(y) * dt + market.da(y) * dw)
        y = y + market.b(y) * dt + market.a(y) * dw
        yield PathState((k + 1) * dt, y, flow, log_h, sens, dw)


def snapshots(
    market: Market,
    y0: float | np.ndarray,
    horizons: tuple[float, ...],
    n_paths: int,
    dt: float,
    seed: int,
    kernel: Kernel | None = None,
) -> Iterator[tuple[float, PathState]]:
    """Yield ``(horizon, state)`` for each requested horizon from one simulation.

    Args:
        horizons: increasing horizons, each a multiple of ``dt``.
        Other arguments as in :func:`iterate_paths`.
    """
    if list(horizons) != sorted(set(horizons)) or not horizons:
        raise ValueError("horizons must be non-empty and strictly increasing")
    wanted = {step_count(t, dt): t for t in horizons}
    paths = iterate_paths(market, y0, horizons[-1], n_paths, dt, seed, kernel)
    for k, state in enumerate(paths):
        if k in wanted:
            yield wanted[k], state
