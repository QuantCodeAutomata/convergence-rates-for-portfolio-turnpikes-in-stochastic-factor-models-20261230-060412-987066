"""Inverse marginal utilities, evaluated in log z for numerical stability.

Every utility exposes ``inverse(log_z) = I(z)`` and ``z_dinverse(log_z) = z I'(z)``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def solve_log_sum(
    log_coeffs: list[np.ndarray],
    slopes: list[float],
    log_target: np.ndarray,
    tol: float = 1e-12,
) -> np.ndarray:
    """Root u of log sum_i exp(log_coeffs_i + slopes_i u) = log_target, slopes <= 0.

    The left side is convex and decreasing in u, so Newton iterations started at
    a point where one term alone reaches the target increase monotonically.
    """
    starts = [(log_target - lc) / s for lc, s in zip(log_coeffs, slopes) if s < 0]
    u = np.max(np.broadcast_arrays(*starts), axis=0)
    for _ in range(100):
        terms = np.broadcast_arrays(*[lc + s * u for lc, s in zip(log_coeffs, slopes)])
        top = np.max(terms, axis=0)
        shares = [np.exp(t - top) for t in terms]
        total = sum(shares)
        slope = sum(s * w for s, w in zip(slopes, shares)) / total
        if np.any(slope >= 0):
            raise ValueError("no root: the target is below the range of the sum")
        step = (top + np.log(total) - log_target) / slope
        u = u - step
        if np.max(np.abs(step), initial=0.0) < tol:
            return u
    raise RuntimeError("Newton iteration did not converge (target may be out of range)")


@dataclass(frozen=True)
class PowerSum:
    """I(z) = sum_i c_i z^(g_i - 1) with c_i > 0 and g_i in (0, 1].

    Expectations of the Proposition 2.7 integrands reduce to the moments
    E[H^g_i] and E[H^g_i L] for this family.  Covers CRRA, the two-power pair
    of Assumption T1 and the Pareto rule of Lemma 2.19.
    """

    coeffs: tuple[float, ...]
    gammas: tuple[float, ...]

    def inverse(self, log_z: np.ndarray) -> np.ndarray:
        """I(z)."""
        return sum(c * np.exp((g - 1.0) * log_z) for c, g in zip(self.coeffs, self.gammas))

    def z_dinverse(self, log_z: np.ndarray) -> np.ndarray:
        """z I'(z)."""
        return sum(
            c * (g - 1.0) * np.exp((g - 1.0) * log_z)
            for c, g in zip(self.coeffs, self.gammas)
        )

    def floor(self) -> float:
        """I(inf): wealth levels x <= I(inf) E[H] have no optimiser (Inada condition)."""
        return sum(c for c, g in zip(self.coeffs, self.gammas) if g == 1.0)

    def leading(self) -> tuple[float, float]:
        """(c, q) of the term c z^(q-1) that dominates as z -> 0."""
        q = min(self.gammas)
        return sum(c for c, g in zip(self.coeffs, self.gammas) if g == q), q

    def remainder(self, log_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """D(z) = I(z) - c z^(q-1) and z D'(z), without cancellation."""
        _, q = self.leading()
        terms = [
            (c * np.exp((g - 1.0) * log_z), g)
            for c, g in zip(self.coeffs, self.gammas)
            if g != q
        ]
        zeros = np.zeros(np.shape(log_z))
        return sum((t for t, _ in terms), zeros), sum(((g - 1.0) * t for t, g in terms), zeros)


@dataclass(frozen=True)
class ShiftedPower:
    """I(z) = z^(q-1) + eps / (1 + z): Assumption T1 with alpha = 0 and I(inf) = 0."""

    q: float
    eps: float

    def floor(self) -> float:
        """I(inf) = 0."""
        return 0.0

    def inverse(self, log_z: np.ndarray) -> np.ndarray:
        """I(z)."""
        return np.exp((self.q - 1.0) * log_z) + self.eps / (1.0 + np.exp(log_z))

    def z_dinverse(self, log_z: np.ndarray) -> np.ndarray:
        """z I'(z)."""
        z = np.exp(log_z)
        return (self.q - 1.0) * np.exp((self.q - 1.0) * log_z) - self.eps * z / (1.0 + z) ** 2

    def leading(self) -> tuple[float, float]:
        """(c, q) of the term c z^(q-1) that dominates as z -> 0."""
        return 1.0, self.q

    def remainder(self, log_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """D(z) = eps / (1 + z) and z D'(z)."""
        z = np.exp(log_z)
        return self.eps / (1.0 + z), -self.eps * z / (1.0 + z) ** 2


@dataclass(frozen=True)
class LinearSharing:
    """U(x) = sum_i beta_i u_{p_i}(alpha_i x) of Section 2.5.2.

    U'(x) = sum_i w_i x^(p_i - 1) with w_i = beta_i alpha_i^p_i; I = (U')^-1 is
    obtained by Newton iteration on log U'(e^u) = log z, which is convex and
    decreasing in u, so the iterates increase monotonically to the root.
    """

    exponents: tuple[float, ...]
    weights: tuple[float, ...]

    def floor(self) -> float:
        """I(inf) = 0."""
        return 0.0

    @classmethod
    def from_shares(
        cls, exponents: tuple[float, ...], betas: tuple[float, ...], alphas: tuple[float, ...]
    ) -> "LinearSharing":
        """Build w_i = beta_i alpha_i^p_i from the Pareto weights and sharing shares."""
        _validate_shares(exponents, betas, alphas)
        weights = tuple(b * a**p for p, b, a in zip(exponents, betas, alphas))
        return cls(exponents=tuple(exponents), weights=weights)

    def inverse_log_x(self, log_z: np.ndarray) -> np.ndarray:
        """log I(z)."""
        log_z = np.atleast_1d(np.asarray(log_z, dtype=float))
        log_w = [np.full(log_z.shape, np.log(w)) for w in self.weights]
        return solve_log_sum(log_w, [p - 1.0 for p in self.exponents], log_z)

    def inverse(self, log_z: np.ndarray) -> np.ndarray:
        """I(z)."""
        return np.exp(self.inverse_log_x(log_z))

    def rra(self, x: np.ndarray) -> np.ndarray:
        """Relative risk aversion -x U''(x) / U'(x)."""
        log_x = np.log(np.atleast_1d(np.asarray(x, dtype=float)))
        terms = [np.log(w) + (p - 1.0) * log_x for p, w in zip(self.exponents, self.weights)]
        top = np.max(terms, axis=0)
        shares = [np.exp(t - top) for t in terms]
        return sum((1.0 - p) * s for p, s in zip(self.exponents, shares)) / sum(shares)

    def rra_excess(self, x: np.ndarray) -> np.ndarray:
        """RRA(x) - (1 - p_N) without cancellation: sum (p_N - p_i) w_i x^p_i / sum w_i x^p_i."""
        log_x = np.log(np.atleast_1d(np.asarray(x, dtype=float)))
        top = self.exponents[-1]
        terms = np.stack([np.log(w) + (p - top) * log_x for p, w in zip(self.exponents, self.weights)])
        share = np.exp(terms - terms.max(axis=0))
        gaps = np.array([top - p for p in self.exponents])
        return gaps @ share / share.sum(axis=0)

    def inverse_and_z_dinverse(self, log_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """I(z) and z I'(z) = -I(z) / RRA(I(z)) from one Newton inversion."""
        x = self.inverse(log_z)
        return x, -x / self.rra(x)

    def z_dinverse(self, log_z: np.ndarray) -> np.ndarray:
        """z I'(z)."""
        return self.inverse_and_z_dinverse(log_z)[1]

    def leading(self) -> tuple[float, float]:
        """(c, q) with I(z) ~ c z^(q-1) as z -> 0: q from p_N, c = w_N^(1-q)."""
        q = conjugate_exponent(self.exponents[-1])
        return self.weights[-1] ** (1.0 - q), q

    def remainder(self, log_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """D(z) = I(z) - c z^(q-1) and z D'(z)."""
        c, q = self.leading()
        value, z_derivative = self.inverse_and_z_dinverse(log_z)
        power = c * np.exp((q - 1.0) * log_z)
        return value - power, z_derivative - (q - 1.0) * power


Utility = PowerSum | ShiftedPower | LinearSharing


def _validate_shares(
    exponents: tuple[float, ...], betas: tuple[float, ...], alphas: tuple[float, ...]
) -> None:
    if len(exponents) < 2 or not len(exponents) == len(betas) == len(alphas):
        raise ValueError("need N >= 2 exponents, weights and shares of equal length")
    if any(p2 <= p1 for p1, p2 in zip(exponents, exponents[1:])) or exponents[-1] > 0:
        raise ValueError("exponents must satisfy p_1 < ... < p_N <= 0")
    if min(betas) <= 0 or min(alphas) <= 0 or not np.isclose(sum(betas), 1.0):
        raise ValueError("weights must be positive and sum to one")
    if not np.isclose(sum(alphas), 1.0):
        raise ValueError("sharing proportions must sum to one")


def conjugate_exponent(p: float) -> float:
    """q = p / (p - 1) of the CRRA exponent p <= 0."""
    if p > 0:
        raise ValueError("the paper restricts p to (-inf, 0]")
    return p / (p - 1.0)


def crra(p: float) -> PowerSum:
    """Benchmark CRRA investor, I(z) = z^(q-1) (log utility when p = 0)."""
    return PowerSum(coeffs=(1.0,), gammas=(conjugate_exponent(p),))


def t1_exponent(q: float, alpha: float) -> float:
    """nu = 1 - alpha / (q - 1) of Assumption T1."""
    return 1.0 - alpha / (q - 1.0)


def two_power(p: float, eps: float, alpha: float) -> PowerSum:
    """I1(z) = z^(q-1) + eps z^alpha with alpha in (q - 1, 0].

    For alpha = 0 the marginal utility is defined for wealth above eps only, so
    I1(inf) = eps and the Inada condition of Definition 2.2 fails.
    """
    q = conjugate_exponent(p)
    if not q - 1.0 < alpha <= 0.0:
        raise ValueError("Assumption T1 requires alpha in (q - 1, 0]")
    return PowerSum(coeffs=(1.0, eps), gammas=(q, 1.0 + alpha))


def pareto(
    exponents: tuple[float, ...], betas: tuple[float, ...]
) -> PowerSum:
    """Pareto-optimal aggregate inverse marginal utility of Lemma 2.19."""
    _validate_shares(exponents, betas, betas)
    qs = tuple(conjugate_exponent(p) for p in exponents)
    coeffs = tuple(b ** (1.0 - q) for b, q in zip(betas, qs))
    return PowerSum(coeffs=coeffs, gammas=qs)


def marginal_utility(utility: Utility, x: float) -> float:
    """U'(x) = I^-1(x) by root finding in log z."""
    def gap(log_z: float) -> float:
        return float(np.squeeze(utility.inverse(np.array(log_z)))) - x

    low, high = -1.0, 1.0
    while gap(low) < 0:
        low *= 2.0
        if low < -700:
            raise ValueError("x is outside the range of I")
    while gap(high) > 0:
        high *= 2.0
        if high > 700:
            raise ValueError("x is outside the range of I (I(inf) >= x)")
    return float(np.exp(brentq(gap, low, high, xtol=1e-14, rtol=1e-15)))


def utility_value(utility: Utility, x: float, x_ref: float = 1.0) -> float:
    """U(x) - U(x_ref) = integral of U' = I^-1 over [x_ref, x]."""
    value, _ = quad(lambda u: marginal_utility(utility, u), x_ref, x, limit=200)
    return value


def relative_risk_aversion(utility: Utility, x: float) -> float:
    """RRA(x) = -I(z) / (z I'(z)) at z = U'(x)."""
    log_z = np.log(marginal_utility(utility, x))
    return float(np.squeeze(-utility.inverse(np.array(log_z)) / utility.z_dinverse(np.array(log_z))))


def turnpike_investors(
    p: float, eps: float, fractions: tuple[float, ...]
) -> dict[str, tuple[Utility, float]]:
    """Investors 1 of Assumption T1 with alpha = fraction (q - 1), as label -> (utility, alpha).

    alpha = 0 uses the Inada-consistent perturbation :class:`ShiftedPower`.
    """
    q = conjugate_exponent(p)
    investors: dict[str, tuple[Utility, float]] = {}
    for fraction in fractions:
        alpha = fraction * (q - 1.0) + 0.0
        label = f"nu={t1_exponent(q, alpha):g}"
        utility = ShiftedPower(q, eps) if alpha == 0 else two_power(p, eps, alpha)
        investors[label] = (utility, alpha)
    return investors


def assumption_t1_constants(
    utility: Utility, alpha: float, log_z: np.ndarray
) -> tuple[float, float]:
    """Smallest K of both inequalities of Assumption T1 on a grid of log z."""
    remainder, z_derivative = utility.remainder(log_z)
    envelope = 1.0 + np.exp(alpha * log_z)
    return (
        float(np.max(np.abs(remainder) / envelope)),
        float(np.max(np.abs(z_derivative) / envelope)),
    )
