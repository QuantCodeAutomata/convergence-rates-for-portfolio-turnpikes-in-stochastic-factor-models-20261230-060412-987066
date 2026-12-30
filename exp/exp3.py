"""Experiment 3: hedging-demand turnpike in a quadratic term structure model.

Riccati asymptotics (Propositions 3.9-3.10), myopic measures and moment bounds
(Propositions 3.11-3.12) and the convergence rates of Theorems 2.15, 2.17 and
Corollaries 2.16, 2.18.
"""

from functools import partial

import numpy as np

from src import config, market as markets, rates, reporting, riccati, turnpike
from src.myopic import density_check, moment_bounds
from src.simulation import snapshots
from src.utility import Utility, conjugate_exponent, t1_exponent, turnpike_investors

Investors = dict[str, tuple[Utility, float]]
PART_NAMES = {
    "hedging": "Delta pi_H (Theorem 2.15)",
    "total": "Delta pi (Corollary 2.16)",
    "sup_hedging": "sup_x |Delta pi_H| / x (Theorem 2.17)",
    "sup_total": "sup_x |Delta pi| / x (Corollary 2.18)",
}


def investor_set() -> Investors:
    """Investors 1 of Assumption T1 against the CRRA investor with exponent CRRA_P."""
    return turnpike_investors(config.CRRA_P, config.UTILITY_EPS, config.ALPHA_FRACTIONS)


def gamma_set() -> dict[str, tuple[float, ...]]:
    """gamma in {q, 1 + alpha, 1} of l_T per investor (Proposition 3.12)."""
    q = conjugate_exponent(config.CRRA_P)
    return {label: (q, 1.0 + alpha, 1.0) for label, (_, alpha) in investor_set().items()}


def all_gammas() -> tuple[float, ...]:
    """0 (the measure P) and every gamma used by the investors."""
    return tuple(sorted({0.0} | {g for values in gamma_set().values() for g in values}))


def riccati_checks(gammas: tuple[float, ...]) -> tuple[list[dict], list[dict]]:
    """Limits, algebraic residuals, stability and bounds of (C, beta) (Proposition 3.10)."""
    tau_fine = np.linspace(0.0, config.RICCATI_TAU_MAX, 2001)
    table, panels = [], []
    lines_c, lines_beta, lines_gap = [], [], []
    for gamma in gammas:
        coefficients = riccati.Coefficients.of(gamma)
        c, beta, _ = riccati.riccati_values(gamma, tau_fine)
        c_inf, beta_inf, _ = coefficients.limits()
        c_end, beta_end = float(c[-1]), float(beta[-1])
        residual_c, residual_beta, _ = coefficients.rates(c_end, beta_end)
        stable = coefficients.k - config.QTSM_LAMBDA**2 * c_end
        gap = np.abs(c - c_inf) + np.abs(beta - beta_inf)
        window = (gap > 1e-8) & (tau_fine > 2.0) & (tau_fine < 60.0)
        # gamma = 0 (the measure P) has C = beta = 0, so there is no rate to fit
        decay = (
            -np.polyfit(tau_fine[window], np.log(gap[window]), 1)[0]
            if window.sum() > 2
            else np.nan
        )
        table.append(
            {
                "gamma": gamma,
                "C_inf": c_inf,
                "beta_inf": beta_inf,
                "C_at_tau_max": c_end,
                "beta_at_tau_max": beta_end,
                "riccati_residual_C": abs(residual_c),
                "riccati_residual_beta": abs(residual_beta),
                "K_minus_lambda2_C_inf": stable,
                "sup_abs_C_plus_abs_beta": float(np.max(np.abs(c) + np.abs(beta))),
                "convergence_rate_per_year": float(decay),
            }
        )
        shown = tau_fine <= 40.0
        label = f"gamma={gamma:g}"
        lines_c.append((label, tau_fine[shown], c[shown], "-"))
        lines_beta.append((label, tau_fine[shown], beta[shown], "-"))
        lines_gap.append((label, tau_fine[shown], np.maximum(gap[shown], 1e-16), "-"))
    panels = [
        {"title": "C^gamma(tau)", "lines": lines_c},
        {"title": "beta^gamma(tau)", "lines": lines_beta},
        {"title": "|C - C_inf| + |beta - beta_inf|", "lines": lines_gap},
    ]
    return table, panels


def density_rows(model: markets.Market, gammas: tuple[float, ...], n_paths: int) -> list[dict]:
    """Proposition 3.9: E(-int xi dW)_T against H_T^gamma / E[H_T^gamma] on the same paths."""
    rows = []
    for gamma in gammas:
        for dt in (config.DT, config.DT / 4.0):
            result = density_check(
                model, gamma, config.EXP3_DENSITY_HORIZON, config.QTSM_Y0, n_paths, dt, config.SEED
            )
            rows.append({"gamma": gamma, "T": config.EXP3_DENSITY_HORIZON, "dt": dt} | result)
    return rows


def moment_rows(
    model: markets.Market,
    gammas: tuple[float, ...],
    horizons: tuple[float, ...],
    long_horizons: tuple[float, ...],
    n_paths: int,
) -> list[dict]:
    """sup_t E^Q|Y_t|^2 and E^Q|L_T| by simulation under (3.9) and from the Gaussian law."""
    rows = []
    for gamma in gammas:
        for horizon in (*horizons, *long_horizons):
            exact = riccati.gaussian_moments(gamma, horizon, config.QTSM_Y0)
            row = {
                "gamma": gamma,
                "T": horizon,
                "sup_EY2_exact": exact["sup_second_moment"],
                "E_abs_L_exact": exact["abs_l"],
                "sup_EY2_mc": np.nan,
                "E_abs_L_mc": np.nan,
            }
            if horizon in horizons:
                mc = moment_bounds(
                    model, gamma, horizon, config.QTSM_Y0, n_paths, config.DT, config.SEED
                )
                row["sup_EY2_mc"] = mc["sup_second_moment"]
                row["E_abs_L_mc"] = mc["abs_l"]
            rows.append(row)
    return rows


def bond_rows(model: markets.Market, horizons: tuple[float, ...], n_paths: int) -> list[dict]:
    """B_T in closed form and by Monte Carlo under P (Assumption T2)."""
    rows = []
    for horizon, state in snapshots(
        model, config.QTSM_Y0, horizons, n_paths, config.DT, config.SEED
    ):
        rows.append(
            {
                "T": horizon,
                "B_T_closed_form": riccati.bond_price(horizon, config.QTSM_Y0),
                "B_T_mc": float(np.exp(state.log_h).mean()),
            }
        )
    return rows


def hedging_differences(
    model: markets.Market,
    investors: Investors,
    horizons: tuple[float, ...],
    n_paths: int,
) -> tuple[list[dict], dict]:
    """Feedback differences pi^1 - pi^2 from paths under P with common random numbers."""
    utilities = {label: utility for label, (utility, _) in investors.items()}
    x_grid = tuple(sorted(set(config.UNIFORM_X_GRID) | {config.WEALTH_X}))
    return turnpike.simulate_differences(
        model, utilities, x_grid, horizons, config.QTSM_Y0, n_paths, config.DT, config.SEED,
        partial(riccati.bond_price, y=config.QTSM_Y0),
    )


def long_rows_exact(
    model: markets.Market,
    investors: Investors,
    horizons: tuple[float, ...],
    n_paths: int,
) -> list[dict]:
    """Long horizons: closed form for power-sum investors, Q_T^1 sampling otherwise."""
    power = {label: u for label, (u, alpha) in investors.items() if alpha < 0}
    other = {label: u for label, (u, alpha) in investors.items() if alpha == 0}
    x_grid = tuple(sorted(set(config.UNIFORM_X_GRID) | {config.WEALTH_X}))
    coefficients = turnpike.local_coefficients(model, config.QTSM_Y0)

    def moments_of(gammas: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        pairs = [riccati.moments(gammas, t, config.QTSM_Y0) for t in horizons]
        return np.stack([p[0] for p in pairs], axis=1), np.stack([p[1] for p in pairs], axis=1)

    rows = turnpike.exact_differences(power, x_grid, horizons, coefficients, moments_of)
    for x in x_grid:
        rows += turnpike.forward_differences(
            model, other, x, horizons, config.QTSM_Y0, n_paths, config.DT, config.SEED + 4
        )
    return rows


def add_bounds(rows: list[dict], model: markets.Market, investors: Investors) -> None:
    """Explicit hedging bound K (2 + q) |a / Sigma| R_T l_T of the proof of Theorem 2.15."""
    q = conjugate_exponent(config.CRRA_P)
    theta, a, sigma = turnpike.local_coefficients(model, config.QTSM_Y0)
    cache: dict[tuple[float, float], float] = {}

    def abs_l(gamma: float, horizon: float) -> float:
        if (gamma, horizon) not in cache:
            moments = riccati.gaussian_moments(gamma, horizon, config.QTSM_Y0)
            cache[(gamma, horizon)] = moments["abs_l"]
        return cache[(gamma, horizon)]

    for row in rows:
        utility, alpha = investors[row["utility"]]
        gammas = (q, 1.0 + alpha, 1.0)
        values, _ = riccati.moments(gammas, row["T"], config.QTSM_Y0)
        term = turnpike.bound_term(utility, row["x"], q, alpha, values[0], values[2], values[1])
        ell = max(abs_l(g, row["T"]) for g in gammas)
        row["ell_T"] = ell
        row["bound_hedging"] = turnpike.proof_bound(
            config.UTILITY_EPS, q, theta, a, sigma, term, ell
        )


def sup_proportion(rows: list[dict], label: str, part: str) -> np.ndarray:
    """sup over the wealth grid of |Delta part| / x, ordered by T."""
    return np.max(
        [np.abs(turnpike.select(rows, label, v, part)) / v for v in config.UNIFORM_X_GRID],
        axis=0,
    )


def series_of(rows: list[dict], label: str) -> dict[str, np.ndarray]:
    """|Delta pi_H|, |Delta pi| at WEALTH_X and their proportion suprema, ordered by T."""
    x = config.WEALTH_X
    return {
        "bond": turnpike.select(rows, label, x, "bond"),
        "hedging": np.abs(turnpike.select(rows, label, x, "hedging")),
        "total": np.abs(turnpike.select(rows, label, x, "total")),
        "sup_hedging": sup_proportion(rows, label, "hedging"),
        "sup_total": sup_proportion(rows, label, "total"),
    }


def rate_rows(
    investors: Investors, rows: list[dict], blocks: dict, long_rows: list[dict]
) -> list[dict]:
    """Fitted exponents on the Monte Carlo horizons and on the long horizons."""
    q = conjugate_exponent(config.CRRA_P)
    table = []
    for label, (_, alpha) in investors.items():
        nu = t1_exponent(q, alpha)
        main, long = series_of(rows, label), series_of(long_rows, label)
        store = blocks[(label, config.WEALTH_X)]
        entry = {
            "investor": label,
            "nu": nu,
            "sharp_exponent_of_R_T": rates.sharp_exponent(riccati.yield_exponent, q, alpha),
        }
        for part in PART_NAMES:
            if part.startswith("sup_"):
                component = part.removeprefix("sup_")
                per_block = np.max(
                    [np.abs(blocks[(label, v)][component]) / v for v in config.UNIFORM_X_GRID],
                    axis=0,
                )
            else:
                per_block = np.abs(store[part])
            entry[f"slope_{part}"], entry[f"se_{part}"] = rates.fit_rate(
                main["bond"], main[part], store["bond"], per_block
            )
            entry[f"tail_{part}"] = rates.tail_slope(long["bond"], long[part])
            entry[f"max_ratio_{part}"] = rates.max_ratio(
                np.concatenate([main["bond"], long["bond"]]),
                np.concatenate([main[part], long[part]]),
                nu,
            )
        table.append(entry)
    return table


def summarise(
    riccati_table: list[dict],
    moment_table: list[dict],
    bond_table: list[dict],
    density_table: list[dict],
    rate_table: list[dict],
    rows: list[dict],
) -> list[dict]:
    """Verdicts of the Riccati, moment-bound and convergence-rate statements."""
    summary = []
    residual = max(
        max(r["riccati_residual_C"], r["riccati_residual_beta"]) for r in riccati_table
    )
    summary.append(
        rates.metric_row(
            "algebraic Riccati residual at tau_max (Proposition 3.10)", "0",
            f"{residual:.1e}", rates.zero_verdict(residual, 1e-8),
        )
    )
    stable = [r["K_minus_lambda2_C_inf"] < 0 for r in riccati_table]
    summary.append(
        rates.metric_row(
            "B - gamma Lambda A - Lambda^2 C_inf < 0 (Proposition 3.10)", "all gamma",
            f"{sum(stable)}/{len(stable)}", rates.claim_verdict(stable),
        )
    )
    for key, name in (
        ("sup_EY2_exact", "sup_t E^Q|Y_t|^2 bounded in T (Proposition 3.11)"),
        ("E_abs_L_exact", "E^Q|L_T| bounded in T (Proposition 3.12)"),
    ):
        holds, largest = [], 0.0
        for gamma in sorted({r["gamma"] for r in moment_table}):
            chosen = sorted(
                (r for r in moment_table if r["gamma"] == gamma), key=lambda r: r["T"]
            )
            holds.append(abs(chosen[-1][key] - chosen[-2][key]) <= 0.01 * abs(chosen[-2][key]))
            largest = max(largest, max(r[key] for r in chosen))
        summary.append(
            rates.metric_row(name, "bounded", f"max {largest:.3g}", rates.claim_verdict(holds))
        )
    gaps = [r["mean_abs_rel_gap"] for r in density_table if r["dt"] < config.DT]
    coarse = [r["mean_abs_rel_gap"] for r in density_table if r["dt"] == config.DT]
    summary.append(
        rates.metric_row(
            "density dQ^gamma/dP = H^gamma / E[H^gamma] (Proposition 3.9), E|gap| at dt/4",
            "0", f"{max(gaps):.2e} (dt: {max(coarse):.2e})", rates.zero_verdict(max(gaps), 1e-2),
        )
    )
    bond = [r["B_T_closed_form"] for r in bond_table]
    summary.append(
        rates.metric_row(
            "B_T decreasing to 0 (Assumption T2)", "-> 0",
            f"{bond[0]:.3g} -> {bond[-1]:.3g}", rates.claim_verdict(list(np.diff(bond) < 0)),
        )
    )
    for entry in rate_table:
        label, nu = entry["investor"], entry["nu"]
        for part, name in PART_NAMES.items():
            summary.append(
                rates.metric_row(
                    f"bound: {name} = O(B_T^nu), {label}", f"exponent >= {nu:g}",
                    f"tail exponent {entry[f'tail_{part}']:.3f}, "
                    f"max ratio {entry[f'max_ratio_{part}']:.3g}",
                    rates.bound_verdict(entry[f"tail_{part}"], nu),
                )
            )
        for part, name in PART_NAMES.items():
            for column, span in ((f"slope_{part}", "T<=50"), (f"tail_{part}", "long T")):
                summary.append(
                    rates.metric_row(
                        f"fitted exponent of {name}, {label}, {span}", f"{nu:g}",
                        round(float(entry[column]), 3), rates.verdict(entry[column], nu),
                    )
                )
    inside = [abs(r["hedging"]) <= r["bound_hedging"] for r in rows]
    summary.append(
        rates.metric_row(
            "Delta pi_H below the explicit bound of the proof of Theorem 2.15", "all cases",
            f"{sum(inside)}/{len(inside)}", rates.claim_verdict(inside),
        )
    )
    return summary


def plot_rates(investors: Investors, rows: list[dict], long_rows: list[dict]) -> None:
    """Delta pi_H and Delta pi against B_T with the reference slope nu."""
    q = conjugate_exponent(config.CRRA_P)
    panels = []
    for label, (_, alpha) in investors.items():
        nu = t1_exponent(q, alpha)
        main, long = series_of(rows, label), series_of(long_rows, label)
        anchor = long["hedging"][0] * (main["bond"] / long["bond"][0]) ** nu
        panels.append(
            {
                "title": label,
                "lines": [
                    ("|Delta pi_H|, Monte Carlo", main["bond"], main["hedging"], "o-"),
                    ("|Delta pi_H|, long horizons", long["bond"], long["hedging"], "s-"),
                    ("|Delta pi|, Monte Carlo", main["bond"], main["total"], "^-"),
                    ("|Delta pi|, long horizons", long["bond"], long["total"], "v-"),
                    (f"slope nu={nu:g}", main["bond"], anchor, "k--"),
                ],
            }
        )
    reporting.plot_panels(panels, "exp3_rates", "B_T", "difference")


def main() -> None:
    """Run all checks and save tables and figures to results/."""
    model = markets.quadratic_market()
    investors = investor_set()
    gammas = all_gammas()
    myopic_gammas = tuple(g for g in gammas if g > 0)

    riccati_table, riccati_panels = riccati_checks(gammas)
    reporting.save_table(riccati_table, "exp3_riccati")
    reporting.plot_panels(riccati_panels, "exp3_riccati", "tau (years)", "value", log=False)

    density_table = density_rows(model, myopic_gammas, config.EXP3_MYOPIC_N_PATHS)
    reporting.save_table(density_table, "exp3_density")
    moment_table = moment_rows(
        model, myopic_gammas, config.EXP3_HORIZONS, config.MOMENT_BOUND_LONG_HORIZONS,
        config.EXP3_MYOPIC_N_PATHS,
    )
    reporting.save_table(moment_table, "exp3_moment_bounds")
    bond_table = bond_rows(model, config.EXP3_HORIZONS, config.EXP3_N_PATHS)
    reporting.save_table(bond_table, "exp3_bond")

    rows, blocks = hedging_differences(model, investors, config.EXP3_HORIZONS, config.EXP3_N_PATHS)
    add_bounds(rows, model, investors)
    reporting.save_table(rows, "exp3_differences")
    long_rows = long_rows_exact(
        model, investors, config.EXP3_LONG_HORIZONS, config.EXP3_LONG_N_PATHS
    )
    reporting.save_table(long_rows, "exp3_long_horizons")

    rate_table = rate_rows(investors, rows, blocks, long_rows)
    reporting.save_table(rate_table, "exp3_rates")
    reporting.save_table(
        summarise(riccati_table, moment_table, bond_table, density_table, rate_table, rows),
        "exp3_summary",
    )
    plot_rates(investors, rows, long_rows)


if __name__ == "__main__":
    main()
