"""Riccati system, myopic measures and closed forms of the quadratic term structure model.

For gamma in [0, 1], f(tau, y) = exp(-alpha - beta y - C y^2 / 2) = E^y[H_tau^gamma],
where C and beta solve the equations of Proposition 3.9 (one factor) and alpha is
the normalising term of the function f in its proof.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erf

from src import config


@dataclass(frozen=True)
class Coefficients:
    """Constants of the Riccati system for one gamma."""

    gamma: float
    k: float  # K = B - gamma Lambda A
    q: float  # Q = gamma (1 - gamma) A^2 + gamma R2
    drift: float  # b - gamma Lambda a
    linear: float  # gamma (1 - gamma) A a + gamma r1
    constant: float  # gamma (1 - gamma) a^2 / 2 + gamma r0

    @classmethod
    def of(cls, gamma: float) -> "Coefficients":
        """Coefficients from the quadratic market parameters."""
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        lam, a, big_a = config.QTSM_LAMBDA, config.QTSM_MPR_CONST, config.QTSM_MPR_SLOPE
        spread = gamma * (1.0 - gamma)
        return cls(
            gamma=gamma,
            k=config.QTSM_DRIFT_SLOPE - gamma * lam * big_a,
            q=spread * big_a**2 + gamma * config.QTSM_R2,
            drift=config.QTSM_DRIFT_CONST - gamma * lam * a,
            linear=spread * big_a * a + gamma * config.QTSM_R1,
            constant=0.5 * spread * a**2 + gamma * config.QTSM_R0,
        )

    def rates(self, c: float, beta: float) -> tuple[float, float, float]:
        """Right-hand sides (dC, dbeta, dalpha) / dtau."""
        lam2 = config.QTSM_LAMBDA**2
        dc = -lam2 * c**2 + 2.0 * self.k * c + self.q
        dbeta = (self.k - lam2 * c) * beta + self.drift * c + self.linear
        dalpha = 0.5 * lam2 * (c - beta**2) + self.drift * beta + self.constant
        return dc, dbeta, dalpha

    def limits(self) -> tuple[float, float, float]:
        """(C_inf, beta_inf, lim d alpha / d tau) from the algebraic equations."""
        lam2 = config.QTSM_LAMBDA**2
        c_inf = (self.k + np.sqrt(self.k**2 + lam2 * self.q)) / lam2
        beta_inf = -(self.drift * c_inf + self.linear) / (self.k - lam2 * c_inf)
        return c_inf, beta_inf, self.rates(c_inf, beta_inf)[2]


@lru_cache(maxsize=None)
def solve_riccati(gamma: float, tau_max: float = config.RICCATI_TAU_MAX):
    """Adaptive (DOP853) solution of (C, beta, alpha) on [0, tau_max], dense output."""
    coefficients = Coefficients.of(gamma)
    solution = solve_ivp(
        lambda _, s: coefficients.rates(s[0], s[1]),
        (0.0, tau_max),
        np.zeros(3),
        method="DOP853",
        rtol=config.RICCATI_RTOL,
        atol=config.RICCATI_ATOL,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(f"Riccati integration failed: {solution.message}")
    return solution.sol


def riccati_values(gamma: float, tau: float | np.ndarray) -> np.ndarray:
    """(C, beta, alpha) at remaining horizon(s) tau."""
    tau = np.asarray(tau, dtype=float)
    if np.any(tau < -1e-9):
        raise ValueError("tau must be non-negative")
    tau_max = max(config.RICCATI_TAU_MAX, float(np.max(tau)))
    return solve_riccati(gamma, tau_max)(np.clip(tau, 0.0, None))


def moments(gammas: tuple[float, ...], tau: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form M_g = E[H_tau^g] and grad_y M_g = -(beta + C y) M_g."""
    values, slopes = [], []
    for gamma in gammas:
        c, beta, alpha = riccati_values(gamma, tau)
        value = np.exp(-alpha - beta * y - 0.5 * c * y**2)
        values.append(value)
        slopes.append(-(beta + c * y) * value)
    return np.array(values), np.array(slopes)


def bond_price(tau: float, y: float) -> float:
    """B_tau = E[H_tau], the zero-coupon bond price."""
    return float(moments((1.0,), tau, y)[0][0])


def yield_exponent(gamma: float) -> float:
    """Lambda(gamma) = lim log E[H_T^gamma] / T."""
    return -Coefficients.of(gamma).limits()[2]


def myopic_kernel(gamma: float, horizon: float, dt: float):
    """xi^gamma(T - t, y) = gamma theta(y) + Lambda (beta(T-t) + C(T-t) y)."""
    steps = int(round(horizon / dt))
    c, beta, _ = riccati_values(gamma, horizon - dt * np.arange(steps + 1))
    lam, a, big_a = config.QTSM_LAMBDA, config.QTSM_MPR_CONST, config.QTSM_MPR_SLOPE

    def kernel(t: float, y: np.ndarray) -> np.ndarray:
        k = int(round(t / dt))
        return gamma * (a + big_a * y) + lam * (beta[k] + c[k] * y)

    return kernel


def gaussian_moments(gamma: float, horizon: float, y0: float) -> dict[str, float]:
    """Exact moments of (Y, L_T) under Q_T^gamma, which are jointly Gaussian.

    Integrates the mean and covariance equations of the linear system made of
    (3.9) and L_t of (2.9).

    Returns:
        ``sup_second_moment`` = sup_{t<=T} E|Y_t|^2 and ``abs_l`` = E|L_T|.
    """
    coefficients = Coefficients.of(gamma)
    lam, a, big_a = config.QTSM_LAMBDA, config.QTSM_MPR_CONST, config.QTSM_MPR_SLOPE
    b, r1, r2 = config.QTSM_DRIFT_SLOPE, config.QTSM_R1, config.QTSM_R2
    solution = solve_riccati(gamma, max(config.RICCATI_TAU_MAX, horizon))

    def rhs(t: float, state: np.ndarray) -> list[float]:
        mean_y, _, var_y, cov, _ = state
        c, beta, _ = solution(horizon - t)
        drift_y = coefficients.k - lam**2 * c
        level_y = coefficients.drift - lam**2 * beta
        flow = np.exp(b * t)
        drift_l = flow * (r2 - big_a * ((gamma - 1.0) * big_a + lam * c))
        level_l = flow * (r1 - big_a * ((gamma - 1.0) * a + lam * beta))
        noise_l = big_a * flow
        return [
            level_y + drift_y * mean_y,
            level_l + drift_l * mean_y,
            2.0 * drift_y * var_y + lam**2,
            drift_y * cov + drift_l * var_y + lam * noise_l,
            2.0 * drift_l * cov + noise_l**2,
        ]

    path = solve_ivp(
        rhs, (0.0, horizon), [y0, 0.0, 0.0, 0.0, 0.0],
        method="DOP853", rtol=1e-9, atol=1e-12, max_step=0.5,
    )
    if not path.success:
        raise RuntimeError(f"moment integration failed: {path.message}")
    mean_l, var_l = path.y[1, -1], path.y[4, -1]
    std = np.sqrt(var_l)
    abs_l = std * np.sqrt(2.0 / np.pi) * np.exp(-mean_l**2 / (2.0 * var_l)) + mean_l * erf(
        mean_l / (std * np.sqrt(2.0))
    )
    return {
        "sup_second_moment": float(np.max(path.y[0] ** 2 + path.y[2])),
        "abs_l": float(abs_l),
    }
