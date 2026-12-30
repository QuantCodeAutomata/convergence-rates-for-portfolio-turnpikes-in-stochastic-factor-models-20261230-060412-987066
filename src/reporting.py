"""Saving of aggregate result tables and static figures to results/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def save_table(rows: list[dict], name: str) -> pd.DataFrame:
    """Write rows to results/<name>.csv and print them."""
    if not rows:
        raise ValueError(f"no rows for {name}")
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.8g")
    print(f"\n== {name} ==\n{table.to_string(index=False, max_rows=60)}")
    return table


def plot_panels(
    panels: list[dict], name: str, xlabel: str, ylabel: str, log: bool = True
) -> None:
    """One axes per panel; each panel has ``title`` and ``lines`` of (label, x, y, style)."""
    columns = min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.8 * rows), squeeze=False)
    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    for axis, panel in zip(axes.flat, panels):
        for label, x, y, style in panel["lines"]:
            axis.plot(x, y, style, label=label, markersize=4)
        if log:
            axis.set_xscale("log")
            axis.set_yscale("log")
        axis.set_title(panel["title"])
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.legend(fontsize=7)
    figure.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    figure.savefig(RESULTS_DIR / f"{name}.png", dpi=130)
    plt.close(figure)
