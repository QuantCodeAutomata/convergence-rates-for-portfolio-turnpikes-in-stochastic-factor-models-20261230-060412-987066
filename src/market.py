"""Stochastic factor markets of model (2.1) with one factor and one stock (n = m = 1)."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from src import config

Coefficient = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Market:
    """Coefficients of dY = b(Y) dt + a(Y) dW with r(y), theta(y) and their derivatives."""

    name: str
    r: Coefficient
    theta: Coefficient
    b: Coefficient
    a: Coefficient
    dr: Coefficient
    dtheta: Coefficient
    db: Coefficient
    da: Coefficient
    sigma: float


def _constant(value: float) -> Coefficient:
    return lambda y: np.full(np.shape(y), value)


def factor_market(
    nonlinear: str = "none",
    delta: float = config.FACTOR_DELTA,
    mpr_scale: float = 1.0,
) -> Market:
    """Mean-reverting factor market with r = r0 + r1 tanh(y) and affine theta.

    Args:
        nonlinear: extra drift term. ``"none"`` gives an Ornstein-Uhlenbeck factor;
            ``"saturated"`` subtracts ``delta y^3 / (1 + y^2)``, which keeps b
            Lipschitz with bounded derivative (Assumptions M1(iv), M3(ii));
            ``"cubic"`` subtracts ``delta y^3``, which is not globally Lipschitz.
        delta: weight of the nonlinear term.
        mpr_scale: multiplier of theta, used to probe the role of randomness in H.
    """
    kappa, level = config.FACTOR_KAPPA, config.FACTOR_THETA_BAR
    if nonlinear == "none":
        term, dterm = _constant(0.0), _constant(0.0)
    elif nonlinear == "saturated":
        term = lambda y: delta * y**3 / (1.0 + y**2)
        dterm = lambda y: delta * (y**4 + 3.0 * y**2) / (1.0 + y**2) ** 2
    elif nonlinear == "cubic":
        term = lambda y: delta * y**3
        dterm = lambda y: 3.0 * delta * y**2
    else:
        raise ValueError(f"unknown nonlinear drift: {nonlinear}")
    a0, a1 = mpr_scale * config.MPR_CONST, mpr_scale * config.MPR_SLOPE
    return Market(
        name=f"factor_{nonlinear}",
        r=lambda y: config.RATE_BASE + config.RATE_TANH * np.tanh(y),
        theta=lambda y: a0 + a1 * y,
        b=lambda y: kappa * (level - y) - term(y),
        a=_constant(config.FACTOR_SIGMA_Y),
        dr=lambda y: config.RATE_TANH / np.cosh(y) ** 2,
        dtheta=_constant(a1),
        db=lambda y: -kappa - dterm(y),
        da=_constant(0.0),
        sigma=config.SIGMA_S,
    )


def black_scholes_market() -> Market:
    """Constant-coefficient degeneration of the factor market."""
    base = factor_market()
    return Market(
        name="black_scholes",
        r=_constant(config.BS_RATE),
        theta=_constant(config.BS_MPR),
        b=base.b,
        a=_constant(config.BS_SIGMA_Y),
        dr=_constant(0.0),
        dtheta=_constant(0.0),
        db=base.db,
        da=base.da,
        sigma=config.SIGMA_S,
    )


def quadratic_market() -> Market:
    """Quadratic term structure model (2.10)-(2.11) with a Gaussian factor."""
    r0, r1, r2 = config.QTSM_R0, config.QTSM_R1, config.QTSM_R2
    a0, a1 = config.QTSM_MPR_CONST, config.QTSM_MPR_SLOPE
    b0, b1 = config.QTSM_DRIFT_CONST, config.QTSM_DRIFT_SLOPE
    return Market(
        name="quadratic",
        r=lambda y: r0 + r1 * y + 0.5 * r2 * y**2,
        theta=lambda y: a0 + a1 * y,
        b=lambda y: b0 + b1 * y,
        a=_constant(config.QTSM_LAMBDA),
        dr=lambda y: r1 + r2 * y,
        dtheta=_constant(a1),
        db=_constant(b1),
        da=_constant(0.0),
        sigma=config.QTSM_SIGMA,
    )
