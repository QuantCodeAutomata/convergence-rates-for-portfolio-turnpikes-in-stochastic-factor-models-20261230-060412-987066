"""Reduced-size runs of the experiment workflows, checked against the paper's statements."""

import numpy as np
import pytest

from exp import exp1, exp2, exp3, exp4
from src import config, market, turnpike
from src.utility import conjugate_exponent


@pytest.fixture
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fewer standard-error blocks for the reduced path counts."""
    monkeypatch.setattr(config, "N_BLOCKS", 10)


def test_flow_representation_recovers_merton_and_crra_rules(
    monkeypatch: pytest.MonkeyPatch, small_blocks: None
) -> None:
    """Remark 2.6(ii): log utility has no hedging demand; Black-Scholes gives x theta/(sigma(1-p))."""
    monkeypatch.setattr(config, "EXP1_Y_GRID", (0.1,))
    monkeypatch.setattr(config, "EXP1_X_GRID", (1.0,))
    monkeypatch.setattr(config, "EXP1_TAUS", (0.5, 1.0))
    monkeypatch.setattr(config, "EXP1_STEPS_PER_YEAR", 50)

    for row in exp1.grid_rows(market.black_scholes_market(), 40_000):
        p = float(row["investor"].split("=")[1])
        closed_form = config.BS_MPR / config.SIGMA_S * row["x"] / (1.0 - p)
        assert row["total_split"] == pytest.approx(closed_form, rel=0.03)
        assert row["hedging_split"] == pytest.approx(0.0, abs=1e-10)

    log_rows = [r for r in exp1.grid_rows(market.factor_market(), 20_000) if r["investor"] == "p=0"]
    theta = config.MPR_CONST + config.MPR_SLOPE * 0.1
    for row in log_rows:
        assert row["hedging_split"] == pytest.approx(0.0, abs=1e-10)
        assert row["myopic_split"] == pytest.approx(theta / config.SIGMA_S, rel=0.03)


@pytest.mark.parametrize("label", ["nu=1", "nu=0.5", "nu=0.25"])
def test_rra_of_general_investor_approaches_crra_at_rate_nu(label: str) -> None:
    """Proposition 2.9: RRA_1(x) - (1 - p) decays like x^(-nu)."""
    investors = exp2.investors_with_literal()
    row = next(r for r in exp2.rra_checks(investors) if r["investor"] == label)
    assert row["rra_slope_top_decade"] == pytest.approx(row["nu"], rel=0.05)


def test_wealth_gap_and_bond_price_respond_to_the_horizon() -> None:
    """B_T decreases in T (Assumption T2) and all investors are compared on common paths."""
    model = market.factor_market("saturated")
    investors = exp2.investors_with_literal()
    rows = exp2.terminal_gap_rows(model, investors, (2.0, 10.0), 20_000)
    for label in investors:
        bond = turnpike.select(rows, label, config.WEALTH_X, "bond")
        assert 0 < bond[1] < bond[0] < 1
        assert np.all(turnpike.select(rows, label, config.WEALTH_X, "gap") > 0)


def test_long_horizon_myopic_differences_vanish() -> None:
    """Theorem 2.10: the myopic difference shrinks as B_T falls."""
    model = market.factor_market("saturated")
    investors = exp2.investors_with_literal()
    rows = exp2.long_horizon_rows(model, investors, (50.0, 100.0), (config.WEALTH_X,))
    for label in ("nu=0.5", "nu=0.25"):
        values = np.abs(turnpike.select(rows, label, config.WEALTH_X, "myopic"))
        assert values[1] < values[0]


def test_riccati_solutions_converge_to_stable_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Proposition 3.10: (C, beta) converge and K - Lambda^2 C_inf is stable."""
    monkeypatch.setattr(config, "RICCATI_TAU_MAX", 60.0)
    gamma = conjugate_exponent(config.CRRA_P)
    table, _ = exp3.riccati_checks((gamma, 1.0))
    for row in table:
        assert row["K_minus_lambda2_C_inf"] < 0
        assert row["riccati_residual_C"] < 1e-8
        assert row["riccati_residual_beta"] < 1e-8
        assert row["C_at_tau_max"] == pytest.approx(row["C_inf"], abs=1e-8)


def test_linear_rule_exponent_dominates_pareto_exponent() -> None:
    """Remark 2.22: nu^P < nu^L for every configuration."""
    for exponents in config.EXP4_CONFIGS:
        theory = exp4.theoretical_exponents(exponents)
        assert theory["pareto"] < theory["linear"] <= 1.0


def test_fund_feedback_approaches_least_risk_averse_investor(small_blocks: None) -> None:
    """Theorems 2.20-2.21: both sharing rules converge and the linear rule decays faster."""
    exponents = (-3.0, -1.0)
    rows = exp4.long_differences(market.quadratic_market(), (exponents,), (100.0, 200.0), 20_000)
    gaps = {
        rule: np.abs(
            turnpike.select(rows, exp4.key(exponents, rule), config.WEALTH_X, "total")
        )
        for rule in ("pareto", "linear")
    }
    assert gaps["pareto"][1] < gaps["pareto"][0]
    assert gaps["linear"][1] < gaps["linear"][0]
    assert np.all(gaps["linear"] < gaps["pareto"])


def test_wealth_with_floor_matches_exact_terminal_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A constant term of I(z) is held as zero-coupon bonds in the wealth simulation."""
    monkeypatch.setattr(config, "EXP2_TABLE_TAU_STEP", 0.5)
    monkeypatch.setattr(config, "EXP2_TABLE_Y_POINTS", 25)
    model = market.factor_market("saturated")
    rows = exp2.wealth_process_rows(model, exp2.investors_with_literal(), (2.0,), 4000, 4000)
    for row in rows:
        assert row["terminal_gap_simulated"] == pytest.approx(row["terminal_gap_exact"], rel=0.05)
