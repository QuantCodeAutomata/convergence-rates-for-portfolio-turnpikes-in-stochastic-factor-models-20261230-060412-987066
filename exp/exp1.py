"""Experiment 1: Monte Carlo verification of the stochastic flow representation.

Feedback functions of Theorem 2.5 and Proposition 2.7 against the Merton rule of
log utility, the closed form of CRRA utility in the Black-Scholes case, a
Feynman-Kac reference in the factor market and the optimal wealth process.
"""

import numpy as np
from scipy import stats

from src import config, market as markets, pde, rates, reporting, wealth
from src.feedback import (
    block_indices,
    direct_feedback,
    monte_carlo_se,
    power_feedback,
)
from src.simulation import snapshots
from src.utility import PowerSum, crra

PARTS = ("myopic", "hedging", "total")


def investors() -> dict[str, PowerSum]:
    """Log utility and the CRRA investors of the benchmarks."""
    out = {"p=0": crra(0.0)}
    out.update({f"p={p:g}": crra(p) for p in config.EXP1_CRRA_EXPONENTS})
    return out


def standard_errors(
    utility: PowerSum,
    x: float,
    coefficients: tuple[float, float, float],
    log_h: np.ndarray,
    sens: np.ndarray,
    budget_log_h: np.ndarray,
) -> dict[str, float]:
    """Batch-means standard errors with independent budget and pricing blocks."""
    def estimator(h_block: np.ndarray, s_block: np.ndarray, b_block: np.ndarray) -> dict:
        return direct_feedback(utility, x, *coefficients, h_block, s_block, b_block)

    return monte_carlo_se(estimator, config.N_BLOCKS, log_h, sens, budget_log_h)


def reference_feedback(
    model: markets.Market,
    utility: PowerSum,
    x: float,
    y: float,
    moments: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Feedback from deterministic M_g and grad_y M_g at (tau, y)."""
    point = np.array(y)
    value = power_feedback(
        utility, x, float(model.theta(point)), float(model.a(point)), model.sigma, *moments
    )
    return {k: float(v) for k, v in value.items()}


def black_scholes_moments(gamma: float, tau: float) -> tuple[float, float]:
    """Closed form E[H^g] for constant r and theta; the y-derivative vanishes."""
    r, theta = config.BS_RATE, config.BS_MPR
    return float(np.exp((-gamma * r + 0.5 * gamma * (gamma - 1.0) * theta**2) * tau)), 0.0


def grid_rows(model: markets.Market, n_paths: int) -> list[dict]:
    """Estimates on the (tau, x, y) grid next to the reference portfolios.

    ``same`` estimates solve the budget equation on the pricing paths;
    ``split`` estimates solve it on an independent sample.
    """
    dt = 1.0 / config.EXP1_STEPS_PER_YEAR
    taus = config.EXP1_TAUS
    is_black_scholes = model.name == "black_scholes"
    rows = []
    for y in config.EXP1_Y_GRID:
        point = np.array(y)
        coefficients = (float(model.theta(point)), float(model.a(point)), model.sigma)
        references = {}
        for label, utility in investors().items():
            if is_black_scholes:
                values = np.array(
                    [[black_scholes_moments(g, t)[0] for t in taus] for g in utility.gammas]
                )
                references[label] = (values, np.zeros_like(values))
            else:
                references[label] = pde.reference_moments(model, utility.gammas, taus, y)
        pricing = snapshots(model, y, taus, n_paths, dt, config.SEED)
        budget = snapshots(model, y, taus, n_paths, dt, config.SEED + 1)
        for j, ((tau, state), (_, other)) in enumerate(zip(pricing, budget)):
            for label, utility in investors().items():
                for x in config.EXP1_X_GRID:
                    same = direct_feedback(
                        utility, x, *coefficients, state.log_h, state.sens
                    )
                    split = direct_feedback(
                        utility, x, *coefficients, state.log_h, state.sens, other.log_h
                    )
                    se = standard_errors(
                        utility, x, coefficients, state.log_h, state.sens, other.log_h
                    )
                    values, slopes = references[label]
                    reference = reference_feedback(
                        model, utility, x, y, (values[:, j], slopes[:, j])
                    )
                    row = {"market": model.name, "investor": label, "tau": tau, "x": x, "y": y}
                    for part in PARTS:
                        row[f"{part}_same"] = same[part]
                        row[f"{part}_split"] = split[part]
                        row[f"{part}_se"] = se[part]
                        row[f"{part}_reference"] = reference[part]
                    row["budget_error"] = split["budget_on_pricing"] / x - 1.0
                    row["budget_se"] = se["budget_on_pricing"] / x
                    rows.append(row)
    return rows


def error_rows(rows: list[dict]) -> list[dict]:
    """Largest errors and confidence-interval coverage by market and investor."""
    critical = stats.t.ppf(0.975, config.N_BLOCKS - 1)
    out = []
    groups = dict.fromkeys((r["market"], r["investor"]) for r in rows)
    for market_name, investor in groups:
        chosen = [r for r in rows if (r["market"], r["investor"]) == (market_name, investor)]
        entry = {"market": market_name, "investor": investor, "cases": len(chosen)}
        reference = np.array([r["total_reference"] for r in chosen])
        scale = np.abs(reference)
        for kind in ("same", "split"):
            for part in PARTS:
                gap = np.array([r[f"{part}_{kind}"] - r[f"{part}_reference"] for r in chosen])
                entry[f"max_rel_error_{part}_{kind}"] = float(np.max(np.abs(gap) / scale))
        for part in PARTS:
            gap = np.array([r[f"{part}_split"] - r[f"{part}_reference"] for r in chosen])
            se = np.array([r[f"{part}_se"] for r in chosen])
            rounding = 1e-10 * scale
            entry[f"ci95_coverage_{part}"] = float(
                np.mean(np.abs(gap) <= critical * se + rounding)
            )
        entry["max_abs_budget_error"] = max(abs(r["budget_error"]) for r in chosen)
        entry["ci95_coverage_budget"] = float(
            np.mean(
                [abs(r["budget_error"]) <= critical * r["budget_se"] + 1e-10 for r in chosen]
            )
        )
        out.append(entry)
    return out


def gradient_rows(model: markets.Market, n_paths: int) -> list[dict]:
    """grad_y H = -H L against central differences on common increments."""
    dt = 1.0 / config.EXP1_STEPS_PER_YEAR
    bump = config.EXP1_GRADIENT_BUMP
    taus = config.EXP1_TAUS
    rows = []
    for y in config.EXP1_Y_GRID:
        starts = np.array([y - bump, y, y + bump])
        for tau, state in snapshots(model, starts, taus, n_paths, dt, config.SEED):
            h = np.exp(state.log_h)
            flow = -h[1] * state.sens[1]
            central = (h[2] - h[0]) / (2.0 * bump)
            rows.append(
                {
                    "tau": tau,
                    "y": y,
                    "relative_rms_gap": float(
                        np.sqrt(np.mean((flow - central) ** 2) / np.mean(central**2))
                    ),
                    "mean_flow": float(flow.mean()),
                    "mean_central_difference": float(central.mean()),
                }
            )
    return rows


def wealth_rows(model: markets.Market, n_paths: int) -> list[dict]:
    """Optimal wealth under the estimated feedback against the martingale solution."""
    utilities = investors()
    horizon, x0, y0 = config.EXP1_WEALTH_HORIZON, config.WEALTH_X, config.FACTOR_Y0
    dt = 1.0 / config.EXP1_STEPS_PER_YEAR
    gammas = tuple(dict.fromkeys(g for u in utilities.values() for g in u.gammas))
    y_grid = np.linspace(*config.EXP2_TABLE_Y_RANGE, config.EXP2_TABLE_Y_POINTS)
    table = wealth.build_table(
        model, gammas, horizon, config.EXP2_TABLE_TAU_STEP, y_grid,
        config.EXP2_TABLE_N_PATHS, dt, config.SEED + 2,
    )
    paths = wealth.simulate_wealth(
        model, list(utilities.values()), table, x0, y0, horizon, n_paths, dt, config.SEED + 3
    )
    grid = np.linspace(-config.PDE_Y_BOUND, config.PDE_Y_BOUND, config.PDE_Y_POINTS)
    half_steps = round(0.5 * horizon / config.PDE_DT)
    half_values = {}
    for gamma in gammas:
        for values in pde.march(model, gamma, grid, config.PDE_DT, half_steps):
            half_values[gamma] = values
    reference_moments = pde.reference_moments(model, gammas, (horizon,), y0)[0][:, 0]
    rows = []
    for i, (label, utility) in enumerate(utilities.items()):
        terminal = paths["wealth"][i]
        target = wealth.terminal_wealth(utility, x0, paths["log_h"])
        priced = np.exp(paths["log_h"]) * terminal
        blocks = [priced[ids].mean() for ids in block_indices(n_paths, config.N_BLOCKS)]
        moments = np.array([reference_moments[gammas.index(g)] for g in utility.gammas])
        lam = float(
            power_feedback(
                utility, x0, 0.0, 0.0, model.sigma, moments, np.zeros_like(moments)
            )["lam"]
        )
        half_h = np.exp(paths["half_log_h"])
        martingale = sum(
            c
            * lam ** (g - 1.0)
            * half_h ** (g - 1.0)
            * np.interp(paths["half_y"], grid, half_values[g])
            for c, g in zip(utility.coeffs, utility.gammas)
        )
        rows.append(
            {
                "investor": label,
                "budget_E_H_X": float(priced.mean()),
                "budget_se": float(np.std(blocks, ddof=1) / np.sqrt(config.N_BLOCKS)),
                "mean_abs_rel_gap_terminal": float(np.mean(np.abs(terminal / target - 1.0))),
                "p99_abs_rel_gap_terminal": float(
                    np.quantile(np.abs(terminal / target - 1.0), 0.99)
                ),
                "ks_statistic": float(stats.ks_2samp(terminal, target).statistic),
                "mean_abs_rel_gap_half_horizon": float(
                    np.mean(np.abs(paths["half_wealth"][i] / martingale - 1.0))
                ),
            }
        )
    return rows


def summarise(
    errors: list[dict], gradient: list[dict], wealth_table: list[dict]
) -> list[dict]:
    """Verdicts for the objectives of the experiment."""
    by_key = {(r["market"], r["investor"]): r for r in errors}
    factor, black_scholes = markets.factor_market().name, "black_scholes"
    log_row = by_key[(factor, "p=0")]
    crra_labels = [k for k in investors() if k != "p=0"]
    rows = [
        rates.metric_row(
            "log utility, factor market: max |pi^H| / |pi| (Remark 2.6(ii))", "0",
            float(log_row["max_rel_error_hedging_split"]),
            rates.zero_verdict(log_row["max_rel_error_hedging_split"], 1e-10),
        ),
        rates.metric_row(
            "log utility, factor market: max relative error of pi^M against theta x / sigma",
            "0", float(log_row["max_rel_error_myopic_split"]),
            rates.zero_verdict(log_row["max_rel_error_myopic_split"], 0.01),
        ),
    ]
    for label in crra_labels:
        entry = by_key[(black_scholes, label)]
        rows.append(
            rates.metric_row(
                f"Black-Scholes {label}: max relative error of pi^M against theta x / (sigma (1-p))",
                "0", float(entry["max_rel_error_myopic_split"]),
                rates.zero_verdict(entry["max_rel_error_myopic_split"], 0.01),
            )
        )
        rows.append(
            rates.metric_row(
                f"Black-Scholes {label}: max |pi^H| / |pi|", "0",
                float(entry["max_rel_error_hedging_split"]),
                rates.zero_verdict(entry["max_rel_error_hedging_split"], 1e-10),
            )
        )
        entry = by_key[(factor, label)]
        for part in PARTS:
            rows.append(
                rates.metric_row(
                    f"factor market {label}: max error of pi{'' if part == 'total' else ' ' + part}"
                    " against Feynman-Kac, relative to |pi|",
                    "0", float(entry[f"max_rel_error_{part}_split"]),
                    rates.zero_verdict(entry[f"max_rel_error_{part}_split"], 0.01),
                )
            )
    coverage = float(np.mean([r["ci95_coverage_budget"] for r in errors]))
    worst_budget = max(r["max_abs_budget_error"] for r in errors)
    rows.append(
        rates.metric_row(
            "budget equation on independent paths: max relative error", "0",
            float(worst_budget), rates.zero_verdict(worst_budget, 0.01),
        )
    )
    rows.append(
        rates.metric_row(
            "budget equation: share of cases inside the 95% interval", "0.95", coverage,
            rates.verdict(coverage, 0.95),
        )
    )
    worst_gradient = max(r["relative_rms_gap"] for r in gradient)
    rows.append(
        rates.metric_row(
            "grad_y H = -H L against central differences: max relative RMS gap", "0",
            float(worst_gradient), rates.zero_verdict(worst_gradient, 0.01),
        )
    )
    for entry in wealth_table:
        label = entry["investor"]
        gap = abs(entry["budget_E_H_X"] / config.WEALTH_X - 1.0)
        rows.append(
            rates.metric_row(
                f"wealth process {label}: |E[H_T X_T] / x - 1|", "0", float(gap),
                rates.zero_verdict(gap, 0.01),
            )
        )
        rows.append(
            rates.metric_row(
                f"wealth process {label}: mean |X_T / I(lam H_T) - 1|", "0",
                float(entry["mean_abs_rel_gap_terminal"]),
                rates.zero_verdict(entry["mean_abs_rel_gap_terminal"], 0.01),
            )
        )
        rows.append(
            rates.metric_row(
                f"wealth process {label}: mean |X_(T/2) / martingale value - 1|", "0",
                float(entry["mean_abs_rel_gap_half_horizon"]),
                rates.zero_verdict(entry["mean_abs_rel_gap_half_horizon"], 0.01),
            )
        )
    return rows


def plot(rows: list[dict]) -> None:
    """Total portfolio proportion pi/x against tau, estimate and reference."""
    x = config.WEALTH_X
    panels = []
    for market_name in dict.fromkeys(r["market"] for r in rows):
        for y in config.EXP1_Y_GRID:
            lines = []
            for label in investors():
                chosen = [
                    r for r in rows
                    if (r["market"], r["investor"], r["y"], r["x"]) == (market_name, label, y, x)
                ]
                taus = [r["tau"] for r in chosen]
                lines.append((f"{label} MC", taus, [r["total_split"] / x for r in chosen], "o"))
                lines.append(
                    (f"{label} reference", taus, [r["total_reference"] / x for r in chosen], "-")
                )
            panels.append({"title": f"{market_name}, y={y:g}", "lines": lines})
    reporting.plot_panels(panels, "exp1_feedback", "tau", "pi / x", log=False)


def main() -> None:
    """Run the verification and save tables and figures to results/."""
    factor, black_scholes = markets.factor_market(), markets.black_scholes_market()
    rows = grid_rows(factor, config.EXP1_N_PATHS) + grid_rows(black_scholes, config.EXP1_N_PATHS)
    reporting.save_table(rows, "exp1_grid")
    errors = error_rows(rows)
    reporting.save_table(errors, "exp1_errors")
    gradient = gradient_rows(factor, config.EXP1_N_PATHS)
    reporting.save_table(gradient, "exp1_gradient")
    wealth_table = wealth_rows(factor, config.EXP1_WEALTH_N_PATHS)
    reporting.save_table(wealth_table, "exp1_wealth")
    reporting.save_table(summarise(errors, gradient, wealth_table), "exp1_summary")
    plot(rows)


if __name__ == "__main__":
    main()
