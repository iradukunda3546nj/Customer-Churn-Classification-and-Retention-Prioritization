"""Shared matplotlib styling and the report figures.

Palette: validated reference categorical order (blue, orange, aqua, yellow), applied in fixed
order and keyed to the entity (model name), never to rank.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, GRID, NEUTRAL = "#191919", "#666666", "#e5e5e5", "#9c9c9c"

MODEL_COLORS = {
    "logreg_full": SERIES[0],
    "logreg_l1": SERIES[0],  # final model; never drawn together with logreg_full
    "gradient_boosting": SERIES[1],
    "random_forest": SERIES[2],
    "logreg_3feature": SERIES[3],
}
MODEL_LABELS = {
    "logreg_full": "Logistic regression (all features)",
    "logreg_l1": "Logistic regression, L1 / lasso (final)",
    "gradient_boosting": "Gradient boosting",
    "random_forest": "Random forest",
    "logreg_3feature": "Logistic regression (3-feature baseline)",
    "majority": "Majority class",
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "axes.edgecolor": GRID, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "lines.linewidth": 2,
        "legend.frameon": False,
    })


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], title: str,
              base_rate: float, path: Path,
              points: dict[str, tuple[float, float]] | None = None) -> None:
    """Precision-recall curves; `points` marks each model's operating point (recall, precision)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for name, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=MODEL_COLORS.get(name, TEXT), label=MODEL_LABELS.get(name, name))
        if points and name in points:
            ax.plot(*points[name], "o", ms=8, color=MODEL_COLORS.get(name, TEXT),
                    mec="white", mew=2, zorder=5)
    ax.axhline(base_rate, color=NEUTRAL, lw=1, ls="--")
    ax.text(0.99, base_rate + 0.015, f"churn base rate {base_rate:.1%}", ha="right",
            color=TEXT_2, fontsize=8, transform=ax.get_yaxis_transform())
    ax.set(xlabel="Recall (share of churners found)", ylabel="Precision", xlim=(0, 1),
           ylim=(0, 1.02), title=title)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, path)


def roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], title: str, path: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=MODEL_COLORS.get(name, TEXT), label=MODEL_LABELS.get(name, name))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title,
           xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", fontsize=8)
    save(fig, path)


def calibration_plot(table: pd.DataFrame, title: str, path: Path, color: str = SERIES[0]) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.text(0.97, 0.90, "perfect calibration", rotation=0, ha="right", color=TEXT_2, fontsize=8)
    ax.plot(table["mean_predicted"], table["observed_rate"], "-o", color=color, ms=8,
            mec="white", mew=2)
    ax.set(xlabel="Mean predicted churn risk (decile bin)", ylabel="Observed churn rate",
           xlim=(0, 1), ylim=(0, 1), title=title)
    save(fig, path)


def confusion_plot(cm: dict[str, int], title: str, path: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    grid = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax.imshow(grid, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "seq", ["#cce3fd", "#1757ac"]))
    ax.grid(False)
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13, fontweight="bold",
                color="white" if v > grid.max() / 2 else TEXT)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actual stay", "Actual churn"])
    ax.set_title(title)
    save(fig, path)


def rate_bars(rates: pd.Series, counts: pd.Series, title: str, path: Path,
              base_rate: float) -> None:
    """Horizontal bars of churn rate by category, labelled with rate and group size."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 0.45 * len(rates) + 1.2))
    ypos = np.arange(len(rates))[::-1]
    ax.barh(ypos, rates.values, color=SERIES[0], height=0.6)
    for y, r, n in zip(ypos, rates.values, counts.values):
        ax.text(r + 0.01, y, f"{r:.1%}  (n={n:,})", va="center", fontsize=8, color=TEXT_2)
    ax.axvline(base_rate, color=NEUTRAL, lw=1, ls="--")
    ax.set_yticks(ypos, rates.index)
    ax.set_xlim(0, max(0.6, rates.max() + 0.2))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Churn rate (dashed = overall)", title=title)
    save(fig, path)
