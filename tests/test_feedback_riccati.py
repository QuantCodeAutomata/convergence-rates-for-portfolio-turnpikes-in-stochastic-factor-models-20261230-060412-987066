"""Feedback estimator, Riccati closed forms, myopic measures and the PDE reference."""

import numpy as np
import pytest

from src import config, feedback, market, myopic, pde, riccati, simulation, turnpike, utility

QUADRATIC = market.quadratic_market()


@pytest.fixture(scope="module")
def paths() -> simulation.PathState:
    return dict(simulation.snapshots(QUADRATIC, 0.1, (5.0,), 100_000, 0.02, seed=11))[5.0]


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.75, 1.0])
def test_riccati_closed_form_solves_feynman_kac(gamma: float) -> None:
    values, slopes = pde.feynman_kac(QUADRATIC, gamma, (5.0,), 0.1)
    exact_value, exact_slope = riccati.moments((gamma,), 5.0, 0.1)
    assert values[0] == pytest.approx(exact_value[0], rel=1e-5)
    assert slopes[0] == pytest.approx(exact_slope[0], abs=1e-5)


@pytest.mark.parametrize("gamma", [0.5, 0.75, 1.0])
def test_riccati_limits_are_stable_solutions(gamma: float) -> None:
    coefficients = riccati.Coefficients.of(gamma)
    c_inf, beta_inf, _ = coefficients.limits()
    assert np.allclose(coefficients.rates(c_inf, beta_inf)[:2], 0.0, atol=1e-12)
    assert coefficients.k - config.QTSM_LAMBDA**2 * c_inf < 0
    np.testing.assert_allclose(riccati.riccati_values(gamma, 200.0)[:2], [c_inf, beta_inf], rtol=1e-8)


def test_riccati_rejects_gamma_outside_unit_interval() -> None:
    with pytest.raises(ValueError):
        riccati.Coefficients.of(1.5)


def test_monte_carlo_moments_match_closed_form(paths: simulation.PathState) -> None:
    moments, slopes = feedback.path_moments((0.5, 1.0), paths.log_h, paths.sens)
    exact, exact_slopes = riccati.moments((0.5, 1.0), 5.0, 0.1)
    np.testing.assert_allclose(moments, exact, rtol=5e-3)
    np.testing.assert_allclose(slopes, exact_slopes, atol=4e-3)  # about three standard errors


def test_log_utility_is_the_merton_rule(paths: simulation.PathState) -> None:
    theta = float(QUADRATIC.theta(np.array(0.1)))
    result = feedback.estimate_feedback(utility.crra(0.0), 3.0, theta, 0.2, 0.2, paths.log_h, paths.sens)
    assert result["myopic"] == pytest.approx(theta * 3.0 / 0.2, rel=1e-12)
    assert result["hedging"] == 0.0
    assert result["lam"] == pytest.approx(1.0 / 3.0, rel=1e-12)


@pytest.mark.parametrize("u", [utility.crra(-1.0), utility.two_power(-1.0, 0.5, -0.25)])
def test_budget_equation_holds(u: utility.PowerSum, paths: simulation.PathState) -> None:
    moments, _ = feedback.path_moments(u.gammas, paths.log_h, paths.sens)
    lam = feedback.multiplier(u, 2.0, moments)
    wealth = u.inverse(np.log(lam) + paths.log_h)
    assert np.mean(np.exp(paths.log_h) * wealth) == pytest.approx(2.0, rel=1e-10)


def test_power_and_path_differences_agree(paths: simulation.PathState) -> None:
    u = utility.two_power(-1.0, 0.5, -0.25)
    coefficients = turnpike.local_coefficients(QUADRATIC, 0.1)
    moments, slopes = feedback.path_moments(u.gammas, paths.log_h, paths.sens)
    fast = feedback.power_difference(u, 1.0, *coefficients, moments, slopes)
    general = feedback.path_difference(u, 1.0, *coefficients, paths.log_h, paths.sens)
    direct = (
        feedback.estimate_feedback(u, 1.0, *coefficients, paths.log_h, paths.sens)["total"]
        - feedback.estimate_feedback(utility.crra(-1.0), 1.0, *coefficients, paths.log_h, paths.sens)["total"]
    )
    for part in turnpike.PARTS:
        assert fast[part] == pytest.approx(general[f"diff_{part}"], rel=1e-9)
    assert fast["total"] == pytest.approx(direct, rel=1e-9)


def test_standard_errors_are_small_and_positive(paths: simulation.PathState) -> None:
    value, se, blocks = turnpike.difference_with_se(
        utility.ShiftedPower(0.5, 0.5), 1.0, (0.25, 0.2, 0.2), paths.log_h, paths.sens
    )
    assert all(0 < se[part] < abs(value[part]) for part in turnpike.PARTS)
    assert blocks["total"].shape == (config.N_BLOCKS,)


def test_block_indices_keep_antithetic_pairs() -> None:
    for block in feedback.block_indices(100, 5):
        first, second = np.split(block, 2)
        np.testing.assert_array_equal(second, first + 50)
    with pytest.raises(ValueError):
        feedback.block_indices(10, 20)


def test_control_variate_uses_known_bond_price(paths: simulation.PathState) -> None:
    bond = riccati.bond_price(5.0, 0.1)
    plain = feedback.path_moments((1.0,), paths.log_h, paths.sens)[0][0]
    controlled = feedback.path_moments((1.0,), paths.log_h, paths.sens, bond_price=bond)[0][0]
    assert abs(plain - bond) > abs(controlled - bond)
    assert controlled == pytest.approx(bond, rel=1e-10)


def test_forward_measure_paths_reproduce_moments() -> None:
    log_h, sens, log_weight = myopic.forward_measure_paths(QUADRATIC, 10.0, 0.1, 100_000, 0.02, 4)
    power = np.exp(log_weight - 0.5 * log_h)
    assert power.mean() == pytest.approx(riccati.moments((0.5,), 10.0, 0.1)[0][0], rel=1e-2)
    gradient = -0.5 * np.mean(power * sens)
    assert gradient == pytest.approx(riccati.moments((0.5,), 10.0, 0.1)[1][0], rel=5e-2)


def test_density_of_myopic_measure_matches_power_of_h() -> None:
    result = myopic.density_check(QUADRATIC, 0.5, 5.0, 0.1, 20_000, 0.01, 2)
    assert result["mean_density"] == pytest.approx(1.0, abs=5e-3)
    assert result["mean_abs_rel_gap"] < 0.01


def test_simulated_moment_bounds_match_gaussian_values() -> None:
    simulated = myopic.moment_bounds(QUADRATIC, 0.5, 10.0, 0.1, 50_000, 0.02, 9)
    exact = riccati.gaussian_moments(0.5, 10.0, 0.1)
    for key, value in exact.items():
        assert simulated[key] == pytest.approx(value, rel=0.03)


def test_moment_bounds_stay_bounded_in_horizon() -> None:
    values = [riccati.gaussian_moments(0.5, t, 0.1) for t in (50.0, 200.0)]
    for key in values[0]:
        assert values[1][key] == pytest.approx(values[0][key], rel=1e-3)


@pytest.mark.parametrize("alpha", [0.0, -0.25, -0.375])
def test_myopic_measure_sampling_matches_pde_differences(alpha: float) -> None:
    model = market.factor_market("saturated")
    horizon, x, q = 60.0, 1.0, 0.5
    investor = utility.two_power(-1.0, 0.5, alpha)
    theta, a, sigma = turnpike.local_coefficients(model, 0.1)
    exact = turnpike.exact_differences(
        {"u": investor}, (x,), (horizon,), (theta, a, sigma),
        lambda gammas: pde.reference_moments(model, gammas, (horizon,), 0.1),
    )[0]
    moment_q = pde.feynman_kac(model, q, (horizon,), 0.1)[0][0]
    moment = pde.feynman_kac(model, 1.0 + alpha, (horizon,), 0.1)[0][0]
    log_h = myopic.myopic_measure_paths(model, 1.0 + alpha, horizon, 0.1, 20_000, 0.02, 4)
    sampled = turnpike.myopic_measure_differences(
        investor, x, theta, sigma, log_h, 1.0 + alpha, float(moment), float(moment_q)
    )
    assert sampled["myopic"] == pytest.approx(exact["myopic"], rel=0.05)
    assert sampled["gap"] >= 0.0
