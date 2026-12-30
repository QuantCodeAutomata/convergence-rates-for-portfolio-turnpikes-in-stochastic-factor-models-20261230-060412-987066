"""Experiment 4: collective investment under Pareto-optimal and linear sharing rules.

Turnpike rates of the fund manager's feedback function towards that of the least
risk-averse investor (Theorems 2.20-2.21, Remark 2.22) in the quadratic term
structure model (2.10)-(2.11).
"""

from functools import partial

import numpy as np

from src import config, market as markets, rates, reporting, riccati, turnpike
from src.utility import (
    LinearSharing,
    PowerSum,
    assumption_t1_constants,
    conjugate_exponent,
    pareto,
)

RULES = ("pareto", "linear")
PARTS = ("total", "myopic", "hedging")


def label_of(exponents: tuple[float, ...]) -> str:
    """Readable name of an investor configuration."""
    return "p=(" + ",".join(f"{p:g}" for p in exponents) + ")"


def shares(n: int) -> tuple[float, ...]:
    """Uniform Pareto weights beta_i and sharing proportions alpha_i."""
    return (1.0 / n,) * n


def fund_utilities(exponents: tuple[float, ...]) -> dict[str, PowerSum | LinearSharing]:
    """Aggregate utilities of the fund manager under the two sharing rules."""
    even = shares(len(exponents))
    return {
        "pareto": pareto(exponents, even),
        "linear": LinearSharing.from_shares(exponents, even, even),
    }


def theoretical_exponents(exponents: tuple[float, ...]) -> dict[str, float]:
    """nu^P = (gamma_{N-1} - gamma_N) / gamma_{N-1} and nu^L = min(gamma_{N-1} - gamma_N, 1)."""
    gamma_prev, gamma_last = 1.0 - exponents[-2], 1.0 - exponents[-1]
    return {
        "pareto": (gamma_prev - gamma_last) / gamma_prev,
        "linear": min(gamma_prev - gamma_last, 1.0),
    }


def rra_rows(configs: tuple[tuple[float, ...], ...], x_grid: tuple[float, ...]) -> list[dict]:
    """RRA(x) - (1 - p_N) against its leading term (proof of Theorem 2.21)."""
    rows = []
    for exponents in configs:
        utility = fund_utilities(exponents)["linear"]
        p_prev, p_last = exponents[-2], exponents[-1]
        coefficient = (p_last - p_prev) * utility.weights[-2] / utility.weights[-1]
        excess = utility.rra_excess(np.array(x_grid))
        for x, value in zip(x_grid, excess):
            leading = coefficient * x ** (p_prev - p_last)
            rows.append(
                {
                    "config": label_of(exponents),
                    "x": x,
                    "rra_excess": value,
                    "leading_term": leading,
                    "ratio": value / leading,
                }
            )
    return rows


def pareto_t1_rows(configs: tuple[tuple[float, ...], ...]) -> list[dict]:
    """Smallest K of Assumption T1 for Ĩ against beta_N^(1-q_N) z^(q_N-1) (Theorem 2.20)."""
    log_z = np.linspace(-30.0, 30.0, 1201)
    rows = []
    for exponents in configs:
        alpha = conjugate_exponent(exponents[-2]) - 1.0
        utility = fund_utilities(exponents)["pareto"]
        k_value, k_derivative = assumption_t1_constants(utility, alpha, log_z)
        rows.append(
            {
                "config": label_of(exponents),
                "C": utility.leading()[0],
                "alpha": alpha,
                "K_of_I": k_value,
                "K_of_zI_prime": k_derivative,
            }
        )
    return rows


def key(exponents: tuple[float, ...], rule: str) -> str:
    """Row label of one configuration and sharing rule."""
    return f"{label_of(exponents)} {rule}"


def all_utilities(
    configs: tuple[tuple[float, ...], ...], rule: str
) -> dict[str, PowerSum | LinearSharing]:
    """Aggregate utilities of one sharing rule for every configuration."""
    return {key(exponents, rule): fund_utilities(exponents)[rule] for exponents in configs}


def differences(
    model: markets.Market,
    configs: tuple[tuple[float, ...], ...],
    horizons: tuple[float, ...],
    n_paths: int,
) -> tuple[list[dict], dict]:
    """pi^P - pi^N and pi^L - pi^N from paths under P, common to all configurations."""
    return turnpike.simulate_differences(
        model,
        all_utilities(configs, "pareto") | all_utilities(configs, "linear"),
        (config.WEALTH_X,),
        horizons,
        config.QTSM_Y0,
        n_paths,
        config.DT,
        config.SEED,
        partial(riccati.bond_price, y=config.QTSM_Y0),
    )


def long_differences(
    model: markets.Market,
    configs: tuple[tuple[float, ...], ...],
    horizons: tuple[float, ...],
    n_paths: int,
) -> list[dict]:
    """Long horizons: closed form for the Pareto rule, Q_T^1 sampling for the linear one."""
    coefficients = turnpike.local_coefficients(model, config.QTSM_Y0)

    def moments_of(gammas: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        pairs = [riccati.moments(gammas, t, config.QTSM_Y0) for t in horizons]
        return np.stack([p[0] for p in pairs], axis=1), np.stack([p[1] for p in pairs], axis=1)

    rows = turnpike.exact_differences(
        all_utilities(configs, "pareto"), (config.WEALTH_X,), horizons, coefficients, moments_of
    )
    rows += turnpike.forward_differences(
        model,
        all_utilities(configs, "linear"),
        config.WEALTH_X,
        horizons,
        config.QTSM_Y0,
        n_paths,
        config.DT,
        config.SEED + 4,
    )
    return rows


def sharp_exponent(exponents: tuple[float, ...], rule: str) -> float:
    """Model-specific rate of the bounding term; NaN if it needs moments above order one."""
    q_last, q_prev = (conjugate_exponent(p) for p in (exponents[-1], exponents[-2]))
    if rule == "pareto":
        alpha = q_prev - 1.0
    else:
        alpha = (1.0 - theoretical_exponents(exponents)["linear"]) * (q_last - 1.0)
        if exponents[-1] - exponents[-2] > 1.0:
            return float("nan")
    return rates.sharp_exponent(riccati.yield_exponent, q_last, alpha)


def rate_rows(
    exponents: tuple[float, ...], rows: list[dict], blocks: dict, long_rows: list[dict]
) -> list[dict]:
    """Fitted exponents of both rules on the Monte Carlo and the long horizons."""
    table = []
    x = config.WEALTH_X
    for rule in RULES:
        nu = theoretical_exponents(exponents)[rule]
        name = key(exponents, rule)
        bond = turnpike.select(rows, name, x, "bond")
        long_bond = turnpike.select(long_rows, name, x, "bond")
        entry = {
            "config": label_of(exponents),
            "rule": rule,
            "nu": nu,
            "sharp_exponent_of_R_T": sharp_exponent(exponents, rule),
        }
        for part in PARTS:
            main = np.abs(turnpike.select(rows, name, x, part))
            long = np.abs(turnpike.select(long_rows, name, x, part))
            store = blocks[(name, x)]
            entry[f"slope_{part}"], entry[f"se_{part}"] = rates.fit_rate(
                bond, main, store["bond"], np.abs(store[part])
            )
            entry[f"tail_{part}"] = rates.tail_slope(long_bond, long)
        total = np.abs(turnpike.select(rows, name, x, "total"))
        long_total = np.abs(turnpike.select(long_rows, name, x, "total"))
        entry["error_at_longest_mc_T"] = float(total[-1])
        entry["error_at_longest_T"] = float(long_total[-1])
        entry["max_ratio_total"] = rates.max_ratio(
            np.concatenate([bond, long_bond]), np.concatenate([total, long_total]), nu
        )
        table.append(entry)
    return table


def speed_rows(exponents: tuple[float, ...], rows: list[dict], long_rows: list[dict]) -> list[dict]:
    """|pi^P - pi^N| / |pi^L - pi^N| at every horizon."""
    x = config.WEALTH_X
    out = []
    for source, table in (("monte_carlo", rows), ("long_horizon", long_rows)):
        horizons = turnpike.select(table, key(exponents, "pareto"), x, "T")
        for part in ("total", "myopic"):
            ratio = np.abs(turnpike.select(table, key(exponents, "pareto"), x, part)) / np.abs(
                turnpike.select(table, key(exponents, "linear"), x, part)
            )
            for horizon, value in zip(horizons, ratio):
                out.append(
                    {
                        "config": label_of(exponents),
                        "source": source,
                        "part": part,
                        "T": horizon,
                        "pareto_over_linear": value,
                    }
                )
    return out


def summarise(
    configs: tuple[tuple[float, ...], ...],
    rate_table: list[dict],
    speed_table: list[dict],
    rra_table: list[dict],
    t1_table: list[dict],
) -> list[dict]:
    """Verdicts per configuration for Theorems 2.20-2.21 and Remark 2.22."""
    summary = []
    names = {"pareto": "Theorem 2.20", "linear": "Theorem 2.21"}
    for exponents in configs:
        label = label_of(exponents)
        entries = {r["rule"]: r for r in rate_table if r["config"] == label}
        for rule in RULES:
            entry, nu = entries[rule], entries[rule]["nu"]
            summary.append(
                rates.metric_row(
                    f"{label} {rule}: |pi - pi^N| = O(B_T^nu) ({names[rule]})",
                    f"exponent >= {nu:.4g}",
                    f"tail exponent {entry['tail_total']:.3f}, "
                    f"max ratio {entry['max_ratio_total']:.3g}",
                    rates.bound_verdict(entry["tail_total"], nu),
                )
            )
            for column, span in (("slope_total", "T<=50"), ("tail_total", "long T")):
                summary.append(
                    rates.metric_row(
                        f"{label} {rule}: fitted exponent, {span}", f"{nu:.4g}",
                        round(float(entry[column]), 3), rates.verdict(entry[column], nu),
                    )
                )
        summary.append(
            rates.metric_row(
                f"{label}: linear-rule exponent above Pareto-rule exponent (Remark 2.22)",
                "nu_L > nu_P",
                f"{entries['linear']['tail_total']:.3f} vs {entries['pareto']['tail_total']:.3f}"
                " (long T)",
                rates.claim_verdict(
                    [entries["linear"]["tail_total"] > entries["pareto"]["tail_total"]]
                ),
            )
        )
        chosen = sorted(
            (
                r for r in speed_table
                if r["config"] == label and r["source"] == "long_horizon" and r["part"] == "total"
            ),
            key=lambda r: r["T"],
        )
        ratio = chosen[-1]["pareto_over_linear"]
        summary.append(
            rates.metric_row(
                f"{label}: Pareto error / linear error at T={chosen[-1]['T']:g}", "> 1",
                f"{ratio:.3g}", rates.claim_verdict([ratio > 1.0]),
            )
        )
    largest = max(r["x"] for r in rra_table)
    ratios = [r["ratio"] for r in rra_table if r["x"] == largest]
    worst = max(ratios, key=lambda v: abs(v - 1.0))
    summary.append(
        rates.metric_row(
            f"RRA excess / leading term at x={largest:g}, worst configuration", "1",
            round(float(worst), 4), rates.verdict(worst, 1.0),
        )
    )
    holds = [np.isfinite(r["K_of_I"]) and r["K_of_I"] < 1e3 for r in t1_table]
    summary.append(
        rates.metric_row(
            "Assumption T1 for the Pareto aggregate with alpha = q_{N-1} - 1", "finite K",
            f"max K {max(r['K_of_I'] for r in t1_table):.3g}", rates.claim_verdict(holds),
        )
    )
    return summary


def plot_rates(configs: tuple, rows: list[dict], long_rows: list[dict]) -> None:
    """|pi - pi^N| against B_T for both rules, one panel per configuration."""
    x = config.WEALTH_X
    panels = []
    for exponents in configs:
        label = label_of(exponents)
        lines = []
        for rule, style in zip(RULES, ("o-", "s-")):
            for source, table, line in (
                ("Monte Carlo", rows, style),
                ("long T", long_rows, style[0] + "--"),
            ):
                lines.append(
                    (
                        f"{rule}, {source}",
                        turnpike.select(table, key(exponents, rule), x, "bond"),
                        np.abs(turnpike.select(table, key(exponents, rule), x, "total")),
                        line,
                    )
                )
        nu = theoretical_exponents(exponents)
        panels.append(
            {"title": f"{label}: nu_P={nu['pareto']:.3g}, nu_L={nu['linear']:.3g}", "lines": lines}
        )
    reporting.plot_panels(panels, "exp4_rates", "B_T", "|pi - pi^N|")


def main() -> None:
    """Run all configurations and save tables and figures to results/."""
    model = markets.quadratic_market()
    configs = config.EXP4_CONFIGS
    rra_table = rra_rows(configs, config.EXP4_RRA_X_GRID)
    reporting.save_table(rra_table, "exp4_rra")
    t1_table = pareto_t1_rows(configs)
    reporting.save_table(t1_table, "exp4_pareto_t1")

    rows, blocks = differences(model, configs, config.EXP4_HORIZONS, config.EXP4_N_PATHS)
    reporting.save_table(rows, "exp4_differences")
    long_rows = long_differences(
        model, configs, config.EXP4_LONG_HORIZONS, config.EXP4_LONG_N_PATHS
    )
    reporting.save_table(long_rows, "exp4_long_horizons")
    rate_table, speed_table = [], []
    for exponents in configs:
        rate_table += rate_rows(exponents, rows, blocks, long_rows)
        speed_table += speed_rows(exponents, rows, long_rows)

    reporting.save_table(rate_table, "exp4_rates")
    reporting.save_table(speed_table, "exp4_speed_ratio")
    reporting.save_table(
        summarise(configs, rate_table, speed_table, rra_table, t1_table), "exp4_summary"
    )
    plot_rates(configs, rows, long_rows)


if __name__ == "__main__":
    main()
