"""Utility families of Sections 2.3 and 2.5."""

import numpy as np
import pytest

from src import utility

LOG_Z = np.linspace(-8.0, 8.0, 41)
LINEAR = utility.LinearSharing.from_shares((-3.0, -1.0), (0.5, 0.5), (0.5, 0.5))
UTILITIES = [
    utility.crra(0.0),
    utility.crra(-1.0),
    utility.two_power(-1.0, 0.5, -0.25),
    utility.ShiftedPower(0.5, 0.5),
    utility.pareto((-4.0, -2.0, -0.5), (0.2, 0.3, 0.5)),
    LINEAR,
]


@pytest.mark.parametrize("u", UTILITIES)
def test_inverse_marginal_is_positive_decreasing_with_correct_derivative(u: utility.Utility) -> None:
    values = u.inverse(LOG_Z)
    assert np.all(values > 0) and np.all(np.diff(values) < 0)
    h = 1e-6
    numeric = (u.inverse(LOG_Z + h) - u.inverse(LOG_Z - h)) / (2 * h)
    np.testing.assert_allclose(u.z_dinverse(LOG_Z), numeric, rtol=1e-6)


@pytest.mark.parametrize("u", UTILITIES[1:])
def test_remainder_splits_inverse_into_leading_power(u: utility.Utility) -> None:
    c, q = u.leading()
    remainder, z_derivative = u.remainder(LOG_Z)
    power = c * np.exp((q - 1.0) * LOG_Z)
    np.testing.assert_allclose(remainder + power, u.inverse(LOG_Z), rtol=1e-10)
    np.testing.assert_allclose(z_derivative + (q - 1.0) * power, u.z_dinverse(LOG_Z), rtol=1e-10)


def test_log_utility_cancels_the_hedging_integrand() -> None:
    u = utility.crra(0.0)
    np.testing.assert_allclose(u.inverse(LOG_Z) + u.z_dinverse(LOG_Z), 0.0, atol=1e-12)


@pytest.mark.parametrize("alpha, nu", [(0.0, 1.0), (-0.25, 0.5), (-0.375, 0.25)])
def test_assumption_t1_exponent_and_rra_expansion(alpha: float, nu: float) -> None:
    assert utility.t1_exponent(0.5, alpha) == pytest.approx(nu)
    u = utility.ShiftedPower(0.5, 0.5) if alpha == 0 else utility.two_power(-1.0, 0.5, alpha)
    x = np.array([1e4, 1e6])
    excess = np.array([utility.relative_risk_aversion(u, v) - 2.0 for v in x])
    slope = np.diff(np.log(excess)) / np.diff(np.log(x))
    assert slope[0] == pytest.approx(-nu, abs=0.03)


def test_literal_alpha_zero_violates_inada() -> None:
    u = utility.two_power(-1.0, 0.5, 0.0)
    assert float(u.inverse(np.array(60.0))) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        utility.marginal_utility(u, 0.4)


def test_utility_function_is_increasing_and_concave() -> None:
    u = utility.two_power(-1.0, 0.5, -0.25)
    values = [utility.utility_value(u, x) for x in (0.5, 1.0, 1.5, 2.0)]
    steps = np.diff(values)
    assert np.all(steps > 0) and np.all(np.diff(steps) < 0)


def test_linear_sharing_inverts_marginal_utility_at_extremes() -> None:
    log_z = np.array([-300.0, -30.0, 0.0, 30.0, 300.0])
    log_x = LINEAR.inverse_log_x(log_z)
    terms = [np.log(w) + (p - 1.0) * log_x for p, w in zip(LINEAR.exponents, LINEAR.weights)]
    np.testing.assert_allclose(np.logaddexp(*terms), log_z, rtol=1e-10, atol=1e-10)


def test_linear_sharing_rra_expansion_of_theorem_221() -> None:
    w_low, w_top = LINEAR.weights
    x = np.array([1e3, 1e4])
    leading = (-1.0 - -3.0) * w_low / w_top * x**-2.0
    np.testing.assert_allclose(LINEAR.rra(x) - 2.0, leading, rtol=1e-2)


def test_pareto_inverse_is_sum_of_investor_inverses() -> None:
    u = utility.pareto((-3.0, -1.0), (0.4, 0.6))
    z = np.exp(LOG_Z)
    expected = (z / 0.4) ** (-1.0 / 4.0) + (z / 0.6) ** (-1.0 / 2.0)
    np.testing.assert_allclose(u.inverse(LOG_Z), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "exponents, betas",
    [((-1.0, -3.0), (0.5, 0.5)), ((-1.0,), (1.0,)), ((-2.0, 0.5), (0.5, 0.5)), ((-2.0, -1.0), (0.5, 0.6))],
)
def test_invalid_collective_inputs_are_rejected(exponents: tuple, betas: tuple) -> None:
    with pytest.raises(ValueError):
        utility.pareto(exponents, betas)
