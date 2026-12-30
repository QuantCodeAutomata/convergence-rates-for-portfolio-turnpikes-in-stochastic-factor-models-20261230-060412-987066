"""Experiment 2: myopic-portfolio turnpike in a nonlinear factor market (Theorems 2.10, 2.12, 2.13)."""

import numpy as np

from src import config, market as markets, pde, rates, reporting, turnpike, wealth
from src.myopic import myopic_measure_paths, risk_neutral_bond
from src.simulation import snapshots
from src.utility import (
    Utility,
    assumption_t1_constants,
    conjugate_exponent,
    crra,
    relative_risk_aversion,
    t1_exponent,
    turnpike_investors,
    two_power,
)

LITERAL = "nu=1 (literal eps)"
Investors = dict[str, tuple[Utility, float]]


def investors_with_literal() -> Investors:
    """Investors of the three exponents plus I1 = z^(q-1) + eps as a sensitivity case."""
    investors = turnpike_investors(config.CRRA_P, config.UTILITY_EPS, config.ALPHA_FRACTIONS)
    investors[LITERAL] = (two_power(config.CRRA_P, config.UTILITY_EPS, 0.0), 0.0)
    return investors


def nu_of(alpha: float) -> float:
    """nu of Assumption T1 for the benchmark exponent of the configuration."""
    return t1_exponent(conjugate_exponent(config.CRRA_P), alpha)


def rra_checks(investors: Investors) -> list[dict]:
    """RRA_1(x) - (1 - p) ~ c x^(-nu) (Proposition 2.9) and the constants of Assumption T1."""
    low, high = config.EXP2_RRA_X_RANGE
    wealth_grid = np.logspace(np.log10(low), np.log10(high), 26)
    log_z = np.linspace(-30.0, 30.0, 6001)
    rows = []
    for label, (utility, alpha) in investors.items():
        if label == LITERAL:
            continue
        risk_aversion = np.array([relative_risk_aversion(utility, x) for x in wealth_grid])
        excess = risk_aversion - (1.0 - config.CRRA_P)
        full, _ = rates.loglog_slope(wealth_grid, excess)
        tail, _ = rates.loglog_slope(wealth_grid[-6:], excess[-6:])
        k_value, k_derivative = assumption_t1_constants(utility, alpha, log_z)
        rows.append(
            {
                "investor": label,
                "alpha": alpha,
                "nu": nu_of(alpha),
                "rra_slope_full_range": -full,
                "rra_slope_top_decade": -tail,
                "c_at_x_max": float(excess[-1] * high ** nu_of(alpha)),
                "T1_constant_I": k_value,
                "T1_constant_zI": k_derivative,
            }
        )
    return rows


def myopic_differences(
    model: markets.Market,
    investors: Investors,
    horizons: tuple[float, ...],
    n_paths: int,
    x_grid: tuple[float, ...],
) -> tuple[list[dict], dict]:
    """Delta pi_M(T, x, y) for all investors with common random numbers."""
    utilities = {label: utility for label, (utility, _) in investors.items()}
    return turnpike.simulate_differences(
        model, utilities, x_grid, horizons, config.FACTOR_Y0, n_paths, config.DT, config.SEED,
        bond_prices(model, horizons).__getitem__,
    )


def bond_prices(model: markets.Market, horizons: tuple[float, ...]) -> dict[float, float]:
    """B_T = E[H_T] of every horizon from the Feynman-Kac grid."""
    values = pde.feynman_kac(model, 1.0, horizons, config.FACTOR_Y0)[0]
    return {horizon: float(value) for horizon, value in zip(horizons, values)}


def add_bounds(
    rows: list[dict], model: markets.Market, investors: Investors, horizons: tuple[float, ...]
) -> None:
    """Attach the explicit bound behind Theorem 2.10, with E[H^g] from the PDE."""
    q = conjugate_exponent(config.CRRA_P)
    theta, a, sigma = turnpike.local_coefficients(model, config.FACTOR_Y0)
    for label, (utility, alpha) in investors.items():
        gammas = (q, 1.0 + alpha, 1.0)
        values, _ = pde.reference_moments(model, gammas, horizons, config.FACTOR_Y0)
        nu = nu_of(alpha)
        for row in (r for r in rows if r["utility"] == label):
            j = horizons.index(row["T"])
            term = turnpike.bound_term(
                utility, row["x"], q, alpha, values[0, j], values[2, j], values[1, j]
            )
            row["bound"] = turnpike.proof_bound(config.UTILITY_EPS, q, theta, a, sigma, term)
            rate = values[2, j] + row["x"] ** (1.0 - nu) * values[2, j] ** nu
            row["empirical_constant"] = abs(row["myopic"]) / (abs(theta / sigma) * rate)


def long_horizon_rows(
    model: markets.Market,
    investors: Investors,
    horizons: tuple[float, ...],
    x_grid: tuple[float, ...],
) -> list[dict]:
    """Deterministic differences of the power-sum investors from the Feynman-Kac PDE."""
    utilities = {
        label: utility
        for label, (utility, alpha) in investors.items()
        if label == LITERAL or alpha < 0
    }
    coefficients = turnpike.local_coefficients(model, config.FACTOR_Y0)
    cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def moments_of(gammas: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        for g in gammas:
            if g not in cache:
                cache[g] = pde.feynman_kac(model, g, horizons, config.FACTOR_Y0)
        return np.stack([cache[g][0] for g in gammas]), np.stack([cache[g][1] for g in gammas])

    return turnpike.exact_differences(utilities, x_grid, horizons, coefficients, moments_of)


def sampled_long_rows(
    model: markets.Market,
    investors: Investors,
    horizons: tuple[float, ...],
    x_grid: tuple[float, ...],
    n_paths: int,
) -> list[dict]:
    """Long-horizon differences of every investor, sampled under Q_T^(1 + alpha)."""
    benchmark = crra(config.CRRA_P)
    _, q = benchmark.leading()
    theta, _, sigma = turnpike.local_coefficients(model, config.FACTOR_Y0)
    bonds = pde.feynman_kac(model, 1.0, horizons, config.FACTOR_Y0)[0]
    moments = pde.feynman_kac(model, q, horizons, config.FACTOR_Y0)[0]
    rows = []
    for gamma in sorted({1.0 + alpha for _, alpha in investors.values()}):
        gamma_moments = pde.feynman_kac(model, gamma, horizons, config.FACTOR_Y0)[0]
        for horizon, bond, moment, gamma_moment in zip(horizons, bonds, moments, gamma_moments):
            log_h = myopic_measure_paths(
                model, gamma, horizon, config.FACTOR_Y0, n_paths, config.DT, config.SEED + 4
            )
            for label, (utility, alpha) in investors.items():
                if 1.0 + alpha != gamma:
                    continue
                for x in x_grid:
                    if x <= utility.floor() * bond:
                        continue
                    result = turnpike.myopic_measure_differences(
                        utility, x, theta, sigma, log_h, gamma, float(gamma_moment), float(moment)
                    )
                    rows.append(
                        {"utility": label, "T": horizon, "x": x, "bond": float(bond)}
                        | {"myopic": result["myopic"], "gap": result["gap"]}
                    )
    return rows


def proportion_sup(rows: list[dict], blocks: dict, label: str) -> tuple[np.ndarray, np.ndarray]:
    """sup over x in the wealth grid of |pi^1 / x - pi^2 / x| (Theorem 2.12), with its blocks."""
    grid = config.UNIFORM_X_GRID
    values = np.max([np.abs(turnpike.select(rows, label, x, "myopic")) / x for x in grid], axis=0)
    per_block = np.max([np.abs(blocks[(label, x)]["myopic"]) / x for x in grid], axis=0)
    return values, per_block


def wealth_process_rows(
    model: markets.Market,
    investors: Investors,
    horizons: tuple[float, ...],
    n_paths: int,
    table_paths: int,
) -> list[dict]:
    """sup_t E[H_t |X^1_t - X^2_t|] from wealth processes driven by the feedback (Theorem 2.13).

    The exact terminal value E[H_T |I_1(lam_1 H_T) - I_2(lam_2 H_T)|] is
    reported next to it.  The feedback tables cover power-sum utilities, so
    nu = 1 uses the literal eps form here.
    """
    benchmark = crra(config.CRRA_P)
    chosen = {
        label: utility
        for label, (utility, alpha) in investors.items()
        if label == LITERAL or alpha < 0
    }
    gammas = tuple(sorted({g for u in [benchmark, *chosen.values()] for g in u.gammas}))
    y_grid = np.linspace(*config.EXP2_TABLE_Y_RANGE, config.EXP2_TABLE_Y_POINTS)
    table = wealth.build_table(
        model, gammas, max(horizons), config.EXP2_TABLE_TAU_STEP, y_grid,
        table_paths, config.DT, config.SEED + 1,
    )
    rows = []
    for horizon in horizons:
        for label, utility in chosen.items():
            out = wealth.simulate_wealth(
                model, [utility, benchmark], table, config.WEALTH_X, config.FACTOR_Y0,
                horizon, n_paths, config.DT, config.SEED + 2,
            )
            h = np.exp(out["log_h"])
            own, reference = (
                wealth.terminal_wealth(u, config.WEALTH_X, out["log_h"])
                for u in (utility, benchmark)
            )
            rows.append(
                {
                    "investor": label,
                    "T": horizon,
                    "bond": float(h.mean()),
                    "sup_t_gap_simulated": float(out["gap"].max()),
                    "terminal_gap_simulated": float(out["gap"][-1]),
                    "terminal_gap_exact": float(np.mean(h * np.abs(own - reference))),
                }
            )
    return rows


def terminal_gap_rows(
    model: markets.Market, investors: Investors, horizons: tuple[float, ...], n_paths: int
) -> list[dict]:
    """E[H_T |X^1_T - X^2_T|], the supremum of Theorem 2.13, without discretised wealth."""
    benchmark = crra(config.CRRA_P)
    bonds = bond_prices(model, horizons)
    rows = []
    for horizon, state in snapshots(
        model, config.FACTOR_Y0, horizons, n_paths, config.DT, config.SEED
    ):
        h = np.exp(state.log_h)
        reference = wealth.terminal_wealth(benchmark, config.WEALTH_X, state.log_h)
        for label, (utility, _) in investors.items():
            own = wealth.terminal_wealth(utility, config.WEALTH_X, state.log_h)
            rows.append(
                {"utility": label, "T": horizon, "x": config.WEALTH_X, "bond": bonds[horizon],
                 "gap": float(np.mean(h * np.abs(own - reference)))}
            )
    return rows


def bond_checks(model: markets.Market, horizons: tuple[float, ...], n_paths: int) -> list[dict]:
    """B_T from the P-measure paths, the risk-neutral expectation and the PDE (Assumption T2)."""
    reference = pde.feynman_kac(model, 1.0, horizons, config.FACTOR_Y0)[0]
    plain = {
        t: float(np.exp(s.log_h).mean())
        for t, s in snapshots(model, config.FACTOR_Y0, horizons, n_paths, config.DT, config.SEED)
    }
    return [
        {
            "T": t,
            "B_T_P_paths": plain[t],
            "B_T_Q_paths": risk_neutral_bond(
                model, config.FACTOR_Y0, t, n_paths, config.DT, config.SEED + 3
            ),
            "B_T_pde": float(value),
        }
        for t, value in zip(horizons, reference)
    ]


def rate_rows(
    model: markets.Market,
    investors: Investors,
    rows: list[dict],
    blocks: dict,
    long_rows: list[dict],
    gap_rows: list[dict],
) -> list[dict]:
    """Fitted exponents of the portfolio, proportion and wealth differences.

    ``slope_*`` uses the Monte Carlo horizons, ``tail_*`` the last two long
    horizons; ``ratio_*`` is max Delta / B_T^nu on each set.
    """
    q = conjugate_exponent(config.CRRA_P)
    x = config.WEALTH_X
    table = []
    for label, (_, alpha) in investors.items():
        nu = nu_of(alpha)
        bond = turnpike.select(rows, label, x, "bond")
        long_bond = turnpike.select(long_rows, label, x, "bond")
        store = blocks[(label, x)]
        myopic = np.abs(turnpike.select(rows, label, x, "myopic"))
        long_myopic = np.abs(turnpike.select(long_rows, label, x, "myopic"))
        gap = turnpike.select(gap_rows, label, x, "gap")
        long_gap = turnpike.select(long_rows, label, x, "gap")
        slope, stderr = rates.fit_rate(bond, myopic, store["bond"], np.abs(store["myopic"]))
        series = {"myopic": (myopic, long_myopic), "wealth_gap": (gap, long_gap)}
        entry = {
            "investor": label,
            "nu": nu,
            "sharp_exponent_of_R_T": rates.sharp_exponent(
                lambda g: pde.yield_exponent(model, g), q, alpha
            ),
            "slope_myopic": slope,
            "se_myopic": stderr,
            "slope_sup_proportion": np.nan,
            "se_sup_proportion": np.nan,
            "slope_wealth_gap": rates.loglog_slope(bond, gap)[0],
        }
        if label != LITERAL:  # the literal form has no optimiser for x <= eps B_T
            sup_value, sup_blocks = proportion_sup(rows, blocks, label)
            entry["slope_sup_proportion"], entry["se_sup_proportion"] = rates.fit_rate(
                bond, sup_value, store["bond"], sup_blocks
            )
            long_sup = np.max(
                [np.abs(turnpike.select(long_rows, label, v, "myopic")) / v
                 for v in config.UNIFORM_X_GRID],
                axis=0,
            )
            series["sup_proportion"] = (sup_value, long_sup)
        for name, (main, long) in series.items():
            entry[f"tail_{name}"] = rates.tail_slope(long_bond, long)
            entry[f"ratio_main_{name}"] = rates.max_ratio(bond, main, nu)
            entry[f"ratio_long_{name}"] = rates.max_ratio(long_bond, long, nu)
        table.append(entry)
    return table


def sensitivity_rows(
    horizons: tuple[float, ...], long_horizons: tuple[float, ...]
) -> list[dict]:
    """Exponents under other drifts and smaller market prices of risk (PDE values)."""
    q = conjugate_exponent(config.CRRA_P)
    x = config.WEALTH_X
    cases = [
        ("saturated", 1.0), ("cubic", 1.0), ("none", 1.0), ("saturated", 0.3), ("saturated", 0.1)
    ]
    investors = {
        label: pair
        for label, pair in investors_with_literal().items()
        if label == LITERAL or pair[1] < 0
    }
    rows = []
    for drift, scale in cases:
        model = markets.factor_market(drift, mpr_scale=scale)
        main = long_horizon_rows(model, investors, horizons, (x,))
        tail = long_horizon_rows(model, investors, long_horizons, (x,))
        for label, (_, alpha) in investors.items():
            rows.append(
                {
                    "drift": drift,
                    "mpr_scale": scale,
                    "investor": label,
                    "nu": nu_of(alpha),
                    "sharp_exponent_of_R_T": rates.sharp_exponent(
                        lambda g: pde.yield_exponent(model, g), q, alpha
                    ),
                    "slope_main_horizons": rates.loglog_slope(
                        turnpike.select(main, label, x, "bond"),
                        turnpike.select(main, label, x, "myopic"),
                    )[0],
                    "long_horizon_tail_slope": rates.tail_slope(
                        turnpike.select(tail, label, x, "bond"),
                        turnpike.select(tail, label, x, "myopic"),
                    ),
                }
            )
    return rows


def summarise(
    rate_table: list[dict], rra_table: list[dict], rows: list[dict], long_rows: list[dict],
    investors: Investors,
) -> list[dict]:
    """Verdicts of the paper's O(B_T^nu) statements and of the fitted exponents."""
    names = {
        "myopic": "Delta pi_M (Theorem 2.10)",
        "sup_proportion": "sup_x proportion difference (Theorem 2.12)",
        "wealth_gap": "wealth difference (Theorem 2.13)",
    }
    summary = []
    for entry in rate_table:
        label, nu = entry["investor"], entry["nu"]
        if label == LITERAL:
            continue
        for key, name in names.items():
            summary.append(
                rates.metric_row(
                    f"bound: {name} <= C B_T^nu, {label}",
                    f"exponent >= {nu:g}",
                    f"tail exponent {entry[f'tail_{key}']:.3f}, max ratio "
                    f"{max(entry[f'ratio_main_{key}'], entry[f'ratio_long_{key}']):.3g}",
                    rates.bound_verdict(entry[f"tail_{key}"], nu),
                )
            )
        for key, name in names.items():
            for column, span in ((f"slope_{key}", "T<=40"), (f"tail_{key}", "long T")):
                summary.append(
                    rates.metric_row(
                        f"fitted exponent of {name}, {label}, {span}", f"{nu:g}",
                        round(float(entry[column]), 3), rates.verdict(entry[column], nu),
                    )
                )
    for label in investors:
        values = np.abs(
            np.concatenate(
                [turnpike.select(table, label, config.WEALTH_X, "myopic")
                 for table in (rows, long_rows)]
            )
        )
        summary.append(
            rates.metric_row(
                f"Delta pi_M -> 0, {label}", "-> 0",
                f"{values[0]:.3g} at T=2, {values[-1]:.3g} at the longest T",
                rates.claim_verdict([values[-1] < 0.5 * values.max()]),
            )
        )
    inside = [abs(r["myopic"]) <= r["bound"] for r in rows]
    summary.append(
        rates.metric_row(
            "Delta pi_M below the explicit bound of the proof of Theorem 2.10",
            "all cases", f"{sum(inside)}/{len(inside)}", rates.claim_verdict(inside),
        )
    )
    for entry in rra_table:
        summary.append(
            rates.metric_row(
                f"RRA_1(x) - (1-p) exponent, {entry['investor']} (Proposition 2.9)",
                f"{entry['nu']:g}", round(entry["rra_slope_top_decade"], 3),
                rates.verdict(entry["rra_slope_top_decade"], entry["nu"]),
            )
        )
    return summary


def plot(rows: list[dict], long_rows: list[dict], investors: Investors) -> None:
    """Delta pi_M against B_T with the reference slope nu."""
    panels = []
    x = config.WEALTH_X
    for label, (_, alpha) in investors.items():
        bond = turnpike.select(rows, label, x, "bond")
        values = np.abs(turnpike.select(rows, label, x, "myopic"))
        lines = [("Monte Carlo", bond, values, "o-")]
        if any(r["utility"] == label for r in long_rows):
            lines.append(
                ("long horizons (myopic measure)", turnpike.select(long_rows, label, x, "bond"),
                 np.abs(turnpike.select(long_rows, label, x, "myopic")), "s-")
            )
        anchor = values[-1] * (bond / bond[-1]) ** nu_of(alpha)
        lines.append((f"slope nu={nu_of(alpha):g}", bond, anchor, "k--"))
        panels.append({"title": label, "lines": lines})
    reporting.plot_panels(panels, "exp2_rates", "B_T", "|pi^{1,M} - pi^{2,M}|")


def main() -> None:
    """Run all checks and save tables and the figure to results/."""
    model = markets.factor_market("saturated")
    investors = investors_with_literal()
    horizons = config.EXP2_HORIZONS
    x_grid = tuple(sorted(set(config.UNIFORM_X_GRID) | {config.WEALTH_X}))

    rra_table = rra_checks(investors)
    reporting.save_table(rra_table, "exp2_rra")
    reporting.save_table(bond_checks(model, horizons, config.EXP2_N_PATHS), "exp2_bond")

    rows, blocks = myopic_differences(model, investors, horizons, config.EXP2_N_PATHS, x_grid)
    add_bounds(rows, model, investors, horizons)
    reporting.save_table(rows, "exp2_differences")
    long_rows = sampled_long_rows(
        model, investors, config.EXP2_LONG_HORIZONS, x_grid, config.EXP2_LONG_N_PATHS
    )
    reporting.save_table(long_rows, "exp2_long_horizons")

    gap_rows = terminal_gap_rows(model, investors, horizons, config.EXP2_N_PATHS)
    reporting.save_table(gap_rows, "exp2_terminal_wealth_gap")
    reporting.save_table(
        wealth_process_rows(
            model, investors, config.EXP2_WEALTH_HORIZONS,
            config.EXP2_WEALTH_N_PATHS, config.EXP2_TABLE_N_PATHS,
        ),
        "exp2_wealth_processes",
    )

    rate_table = rate_rows(model, investors, rows, blocks, long_rows, gap_rows)
    reporting.save_table(rate_table, "exp2_rates")
    reporting.save_table(sensitivity_rows(horizons, config.EXP2_LONG_HORIZONS), "exp2_sensitivity")
    reporting.save_table(summarise(rate_table, rra_table, rows, long_rows, investors), "exp2_summary")
    plot(rows, long_rows, investors)


if __name__ == "__main__":
    main()
