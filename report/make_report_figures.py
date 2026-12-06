"""Figures for the technical report (run from the project root: python report/make_report_figures.py).

Both figures use the TRAINING split only (5,634 customers); the test split is discarded on load.
Nothing is refitted or saved to models/: the frozen model and its metadata are only read.

  fig_eda.pdf        observed churn rate by contract and by tenure group (development data)
  fig_threshold.pdf  precision / recall / F1 vs threshold from 5-fold out-of-fold scores of the
                     FINAL v1.2 configuration (same folds as training), marking the frozen threshold

Every plotted number is also written to figure_numbers.json so the text can be checked against it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

from src import config  # noqa: E402
from src.data import TARGET_COL, load_split  # noqa: E402
from src.evaluation import best_f1_threshold, classification_metrics  # noqa: E402
from src.features import FeatureBuilder, TENURE_LABELS  # noqa: E402
from src.models import build_pipeline  # noqa: E402
from src.train import cv_folds  # noqa: E402

OUT = Path(__file__).resolve().parent / "overleaf" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10.5, "axes.titlesize": 11, "axes.labelsize": 10.5,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.8, "xtick.color": "#333333",
    "ytick.color": "#333333", "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
# Palette validated with the dataviz validator (blue/orange pass CVD separation; orange is
# relieved by direct labels and markers). Every series also differs by line style or marker,
# and the two bar shades differ strongly in lightness, so the figures read in grayscale.
BLUE, BLUE_LIGHT, ORANGE, INK, GREY = "#257de0", "#9dc8f7", "#f47230", "#191919", "#666666"

train, _ = load_split()  # test split discarded immediately
del _
y = train[TARGET_COL].to_numpy()
base = float(y.mean())
numbers: dict = {"train_rows": int(len(train)), "train_churn_rate": base}

# ---- Figure 1: churn rate by contract and tenure group (training split) ----------------
fb = FeatureBuilder(add_engineered=True, engineered=["tenure_group"]).transform(train)
fb[TARGET_COL] = y
panels = [("Contract", ["Month-to-month", "One year", "Two year"],
           ["Month-to-\nmonth", "One\nyear", "Two\nyear"], "(a) By contract type", "Contract"),
          ("tenure_group", list(TENURE_LABELS), list(TENURE_LABELS), "(b) By tenure",
           "Tenure (months with the company)")]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"wspace": 0.28,
                                                                 "width_ratios": [3, 4]})
for ax, (col, order, ticks, title, xlabel) in zip(axes, panels):
    g = fb.groupby(col)[TARGET_COL].agg(["mean", "size", "sum"]).loc[order]
    numbers[col] = {lvl: {"n": int(r["size"]), "churners": int(r["sum"]), "rate": float(r["mean"])}
                    for lvl, r in g.iterrows()}
    x = np.arange(len(order))
    colors = [BLUE if r > base else BLUE_LIGHT for r in g["mean"]]
    ax.bar(x, g["mean"], width=0.62, color=colors, edgecolor=INK, linewidth=0.6, zorder=3)
    for xx, r, n in zip(x, g["mean"], g["size"]):
        ax.text(xx, r + 0.015, f"{r:.1%}", ha="center", va="bottom", fontsize=10.5,
                fontweight="bold", color=INK, zorder=4)
        ax.text(xx, -0.012, f"n = {n:,}", ha="center", va="top", fontsize=8.5, color=GREY)
    ax.axhline(base, color=INK, lw=1.0, ls="--", zorder=5)
    ax.text(len(order) - 0.5, base + 0.012, f"overall {base:.1%}", ha="right", va="bottom",
            fontsize=9, color=INK, zorder=5)
    ax.set_xticks(x, ticks)
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_ylim(0, 0.56)
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold")
axes[0].set_ylabel("Share of customers who churned")
from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(facecolor=BLUE, edgecolor=INK, lw=0.6, label="Above the overall rate"),
                    Patch(facecolor=BLUE_LIGHT, edgecolor=INK, lw=0.6, label="Below the overall rate")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.savefig(OUT / "fig_eda.pdf")
plt.close(fig)

# ---- Figure 2: threshold trade-off, OOF scores of the final configuration ---------------
meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
pipe = build_pipeline(meta["selected_model"]).set_params(**meta["best_params"])
folds = cv_folds(train)  # StratifiedKFold(5, shuffle=True, random_state=42), as in training
scores = cross_val_predict(pipe, train, y, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]
thr, f1_best = best_f1_threshold(y, scores)
frozen = float(meta["threshold"])
if not np.isclose(thr, frozen, rtol=0, atol=1e-9):
    raise SystemExit(f"recomputed OOF threshold {thr} differs from frozen {frozen}: not plotting")
ids = train["customerID"].to_numpy()
at_frozen = classification_metrics(y, scores, ids, frozen)
numbers["threshold"] = {"frozen": frozen, "recomputed": thr, "oof_f1": at_frozen["f1"],
                        "oof_precision": at_frozen["precision"], "oof_recall": at_frozen["recall"],
                        "oof_n_flagged": at_frozen["n_flagged"], "oof_roc_auc": at_frozen["roc_auc"],
                        "oof_average_precision": at_frozen["average_precision"],
                        "oof_confusion_matrix": at_frozen["confusion_matrix"]}

sweep = np.round(np.arange(0.05, 0.7001, 0.005), 3)
rows = [classification_metrics(y, scores, ids, t) for t in sweep]
prec = np.array([r["precision"] for r in rows])
rec = np.array([r["recall"] for r in rows])
f1 = np.array([r["f1"] for r in rows])
share = np.array([r["n_flagged"] / r["n"] for r in rows])
numbers["threshold"]["sweep_examples"] = {
    str(t): {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
             "share_flagged": float(share[i])}
    for i, t in enumerate(sweep) if t in (0.2, 0.3, 0.5, 0.6)}

fig, ax = plt.subplots(figsize=(6.5, 3.6))
mk = dict(markevery=12, markersize=6, markeredgewidth=1.2, markerfacecolor="white")
ax.plot(sweep, prec, color=BLUE, lw=2, ls="-", marker="o", label="Precision", zorder=4, **mk)
ax.plot(sweep, rec, color=ORANGE, lw=2, ls="--", marker="s", label="Recall", zorder=4, **mk)
ax.plot(sweep, f1, color=INK, lw=3, ls="-", label="F1 (churn class)", zorder=5)
ax.plot(sweep, share, color=GREY, lw=1.6, ls=":", label="Share of customers flagged", zorder=3)
ax.axvline(frozen, color=INK, lw=1.0, ls="-.", zorder=2)
share_frozen = at_frozen["n_flagged"] / len(y)
numbers["threshold"]["oof_share_flagged"] = share_frozen
for val, c, m in [(at_frozen["precision"], BLUE, "o"), (at_frozen["recall"], ORANGE, "s"),
                  (at_frozen["f1"], INK, "o"), (share_frozen, GREY, "D")]:
    ax.plot(frozen, val, marker=m, color=c, markersize=7.5, markeredgecolor="white",
            markeredgewidth=1.2, zorder=6, ls="none")
ax.text(0.068, 0.035,
        f"Selected threshold {frozen:.3f}\n(highest out-of-fold F1)\n"
        f"F1 {at_frozen['f1']:.3f}  ·  precision {at_frozen['precision']:.3f}\n"
        f"recall {at_frozen['recall']:.3f}  ·  flagged {share_frozen:.1%}",
        ha="left", va="bottom", fontsize=9.5, color=INK, linespacing=1.35, zorder=7,
        bbox=dict(facecolor="white", edgecolor="#999999", lw=0.6, boxstyle="round,pad=0.4"))
ax.set(xlabel=r"Threshold on predicted churn risk (a customer is flagged if risk $\geq$ threshold)",
       ylabel="Metric value", xlim=(0.05, 0.70), ylim=(0, 1.02))
ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
ax.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
ax.legend(loc="upper center", frameon=False, ncol=4, bbox_to_anchor=(0.5, 1.13),
          handlelength=2.6, columnspacing=1.2, fontsize=9.5)
fig.savefig(OUT / "fig_threshold.pdf")
plt.close(fig)

# ---- Figure 3: test confusion matrices, from the STORED one-shot test evaluation -------------
# Reads the counts recorded by src.evaluate_test (reports/test_evaluation.json); no test labels
# or predictions are recomputed here.
test_eval = json.loads((ROOT / "reports" / "test_evaluation.json").read_text(encoding="utf-8"))
mats = [("(a) Final model, L1 logistic (v1.2)", test_eval["selected"]),
        ("(b) Baseline, 3-feature logistic", test_eval["baseline_3feature"])]
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
cmap = LinearSegmentedColormap.from_list("blues", ["#eef5fe", BLUE, "#0e3d7e"])
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={"wspace": 0.45})
numbers["test_confusion"] = {}
for ax, (title, res) in zip(axes, mats):
    cm = res["confusion_matrix"]
    grid = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    acc = (cm["tn"] + cm["tp"]) / grid.sum()
    numbers["test_confusion"][title] = {**cm, "accuracy": acc}
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=grid.max() * 1.5)
    labels = [["true negative", "false positive"], ["false negative", "true positive"]]
    for i in range(2):
        for j in range(2):
            dark = grid[i, j] / (grid.max() * 1.5) > 0.5
            ax.text(j, i - 0.08, f"{grid[i, j]:,}", ha="center", va="center", fontsize=13,
                    fontweight="bold", color="white" if dark else INK)
            ax.text(j, i + 0.22, labels[i][j], ha="center", va="center", fontsize=8.5,
                    color="white" if dark else INK)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actual stay", "Actual churn"])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{title}\nthreshold {res['threshold']:.3f}, accuracy {acc:.1%}",
                 loc="left", fontsize=10, fontweight="bold")
fig.savefig(OUT / "fig_confusion.pdf")
plt.close(fig)

(Path(__file__).resolve().parent / "figure_numbers.json").write_text(
    json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
print(json.dumps(numbers, indent=1))
