"""Market coefficients, Brownian increments and the flow representation."""

import numpy as np
import pytest

from data.generate_synthetic import antithetic_increments
from src import market, simulation

MARKETS = [
    market.factor_market(),
    market.factor_market("saturated"),
    market.factor_market("cubic"),
    market.quadratic_market(),
]


def test_increments_are_antithetic_reproducible_and_scaled() -> None:
    first = np.array(list(antithetic_increments(7, 20_000, 3, 0.04)))
    again = np.array(list(antithetic_increments(7, 20_000, 3, 0.04)))
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first[:, :10_000], -first[:, 10_000:])
    assert first.std() == pytest.approx(0.2, rel=0.02)


@pytest.mark.parametrize("n_paths, steps, dt", [(3, 1, 0.1), (0, 1, 0.1), (2, -1, 0.1), (2, 1, 0.0)])
def test_increments_reject_invalid_input(n_paths: int, steps: int, dt: float) -> None:
    with pytest.raises(ValueError):
        list(antithetic_increments(1, n_paths, steps, dt))


@pytest.mark.parametrize("model", MARKETS, ids=lambda m: m.name)
def test_derivatives_match_finite_differences(model: market.Market) -> None:
    y = np.linspace(-1.5, 1.5, 13)
    h = 1e-6
    for function, derivative in ((model.r, model.dr), (model.theta, model.dtheta), (model.b, model.db)):
        numeric = (function(y + h) - function(y - h)) / (2 * h)
        np.testing.assert_allclose(derivative(y), numeric, atol=1e-7)


def test_saturated_drift_is_lipschitz_but_cubic_is_not() -> None:
    far = np.array([10.0, 100.0, 1000.0])
    assert np.all(np.abs(market.factor_market("saturated").db(far)) < 0.6)
    assert np.abs(market.factor_market("cubic").db(far))[-1] > 1e5


@pytest.mark.parametrize("model", MARKETS, ids=lambda m: m.name)
def test_gradient_of_state_price_is_minus_h_times_l(model: market.Market) -> None:
    h = 1e-5
    start = np.array([0.1 - h, 0.1, 0.1 + h])
    for state in simulation.iterate_paths(model, start, 2.0, 200, 0.02, seed=3):
        pass
    numeric = (np.exp(state.log_h[2]) - np.exp(state.log_h[0])) / (2 * h)
    np.testing.assert_allclose(-np.exp(state.log_h[1]) * state.sens[1], numeric, rtol=1e-5, atol=1e-7)


def test_snapshots_return_requested_horizons_without_look_ahead() -> None:
    model = market.quadratic_market()
    short = dict(simulation.snapshots(model, 0.1, (1.0,), 100, 0.02, seed=5))
    long = dict(simulation.snapshots(model, 0.1, (1.0, 2.0), 100, 0.02, seed=5))
    assert list(long) == [1.0, 2.0]
    np.testing.assert_array_equal(short[1.0].log_h, long[1.0].log_h)


def test_snapshots_reject_unsorted_or_off_grid_horizons() -> None:
    model = market.quadratic_market()
    with pytest.raises(ValueError):
        list(simulation.snapshots(model, 0.1, (2.0, 1.0), 10, 0.02, seed=1))
    with pytest.raises(ValueError):
        list(simulation.snapshots(model, 0.1, (0.03,), 10, 0.02, seed=1))
