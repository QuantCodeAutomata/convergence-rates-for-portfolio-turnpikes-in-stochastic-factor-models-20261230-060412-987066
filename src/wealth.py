"""Optimal wealth processes driven by the Monte Carlo feedback function of Theorem 2.5."""

from dataclasses import dataclass

import numpy as np

from src.feedback import path_moments, power_feedback, solve_decreasing
from src.market import Market
from src.simulation import iterate_paths, snapshots, step_count
from src.utility import PowerSum, Utility


@dataclass
class FeedbackTable:
    """Monte Carlo M_g(tau, y) and grad_y M_g / M_g on a regular (tau, y) grid."""

    gammas: tuple[float, ...]
    tau_step: float
    y_grid: np.ndarray
    log_moments: np.ndarray  # (n_gamma, n_tau, n_y)
    log_slopes: np.ndarray  # (n_gamma, n_tau, n_y)

    def moments(
        self, gammas: tuple[float, ...], tau: float, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bilinear interpolation of M_g and grad_y M_g at one tau and many y."""
        position = tau / self.tau_step
        low = int(min(np.floor(position + 1e-9), self.log_moments.shape[1] - 2))
        if low < 0 or position > self.log_moments.shape[1] - 1 + 1e-6:
            raise ValueError(f"tau={tau} is outside the table")
        weight = position - low
        values, slopes = [], []
        for gamma in gammas:
            i = self.gammas.index(gamma)
            log_m = (1 - weight) * self.log_moments[i, low] + weight * self.log_moments[i, low + 1]
            ratio = (1 - weight) * self.log_slopes[i, low] + weight * self.log_slopes[i, low + 1]
            value = np.exp(np.interp(y, self.y_grid, log_m))
            values.append(value)
            slopes.append(value * np.interp(y, self.y_grid, ratio))
        return np.stack(values), np.stack(slopes)


def build_table(
    market: Market,
    gammas: tuple[float, ...],
    horizon: float,
    tau_step: float,
    y_grid: np.ndarray,
    n_paths: int,
    dt: float,
    seed: int,
) -> FeedbackTable:
    """Tabulate the Proposition 2.7 moments by simulating from every factor node."""
    taus = tuple(tau_step * k for k in range(1, step_count(horizon, tau_step) + 1))
    taus = tuple(round(t / dt) * dt for t in taus)
    shape = (len(gammas), len(taus) + 1, y_grid.size)
    log_moments, log_slopes = np.zeros(shape), np.zeros(shape)
    for k, (_, state) in enumerate(snapshots(market, y_grid, taus, n_paths, dt, seed), 1):
        values, slopes = path_moments(gammas, state.log_h, state.sens)
        log_moments[:, k] = np.log(values)
        log_slopes[:, k] = slopes / values
    return FeedbackTable(gammas, tau_step, y_grid, log_moments, log_slopes)


def simulate_wealth(
    market: Market,
    utilities: list[PowerSum],
    table: FeedbackTable,
    x0: float,
    y0: float,
    horizon: float,
    n_paths: int,
    dt: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Euler scheme for the wealth of each investor with feedback at (T - t, X_t, Y_t).

    All investors share the Brownian paths.  A constant term eps of I(z) is a
    floor of eps zero-coupon bonds, F = eps M_1(T - t, Y_t), which is self-financing.
    The wealth equation dX = [r X + pi (mu - r)] dt + pi sigma dW is solved for
    the excess V = X - F in log V, which keeps X above the floor.

    Returns:
        ``wealth`` (n_utilities, n_paths) at T, ``half_wealth`` at T/2 with
        ``half_log_h`` and ``half_y``, terminal ``log_h``, the initial feedback
        ``initial_lam``, and ``gap`` = E[H_t |X^1_t - X^k_t|] per step for the
        last utility k.
    """
    steps = step_count(horizon, dt)
    floors = [u.floor() for u in utilities]
    excess = [_without_floor(u) for u in utilities]
    start = table.moments((1.0,), horizon, np.array(y0))[0][0] if any(floors) else 0.0
    if any(x0 <= f * start for f in floors):
        raise ValueError("initial wealth must exceed the floor I(inf) B_T")
    log_v = np.stack([np.full(n_paths, np.log(x0 - f * start)) for f in floors])
    total = np.full((len(utilities), n_paths), float(x0))
    gap = np.zeros(steps + 1)
    initial_lam = np.zeros(len(utilities))
    out: dict[str, np.ndarray] = {}
    previous = None
    for k, state in enumerate(iterate_paths(market, y0, horizon, n_paths, dt, seed)):
        if previous is not None:
            y = previous.y
            theta = market.theta(y)
            drift_rate, a = market.r(y), market.a(y)
            tau = horizon - previous.t
            for i, utility in enumerate(excess):
                values, slopes = table.moments(utility.gammas, tau, y)
                value = np.exp(log_v[i])
                feedback = power_feedback(
                    utility, value, theta, a, market.sigma, values, slopes
                )
                if k == 1:
                    initial_lam[i] = float(feedback["lam"][0])
                volatility = feedback["total"] / value * market.sigma
                log_v[i] += (
                    drift_rate + volatility * theta - 0.5 * volatility**2
                ) * dt + volatility * state.dw
                total[i] = np.exp(log_v[i])
                if floors[i]:
                    bond = table.moments((1.0,), horizon - state.t, state.y)[0][0]
                    total[i] += floors[i] * bond
            gap[k] = np.mean(np.exp(state.log_h) * np.abs(total[0] - total[-1]))
        if k == steps // 2:
            out.update(half_wealth=total.copy(), half_log_h=state.log_h, half_y=state.y)
        previous = state
    out.update(wealth=total, log_h=previous.log_h, gap=gap, initial_lam=initial_lam)
    return out


def _without_floor(utility: PowerSum) -> PowerSum:
    """The terms of I(z) that vanish as z grows."""
    terms = [(c, g) for c, g in zip(utility.coeffs, utility.gammas) if g < 1.0]
    return PowerSum(tuple(c for c, _ in terms), tuple(g for _, g in terms))


def terminal_wealth(utility: Utility, x: float, log_h: np.ndarray) -> np.ndarray:
    """Optimal terminal wealth I(lam H_T), lam fitted to the budget on the same paths."""
    c, q = utility.leading()
    bench = float(np.mean(np.exp(q * log_h)))

    def gap(log_lam: float) -> float:
        remainder, _ = utility.remainder(log_lam + log_h)
        lead = c * np.exp((q - 1.0) * log_lam) * bench
        return float(lead + np.mean(np.exp(log_h) * remainder) - x)

    log_lam = solve_decreasing(gap, np.log(c * bench / x) / (1.0 - q))
    return utility.inverse(log_lam + log_h)
