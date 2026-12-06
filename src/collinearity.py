"""Collinearity, feature-information and penalty diagnostics for the logistic model.

Run:  python -m src.collinearity
Training split and the same 5 CV folds only. The test split is not touched, and the frozen
model is NOT changed: this is a diagnostic. Writes reports/collinearity.{json,md}.

Sections
 A. Exact linear dependencies in the frozen model's design matrix.
 B. Variance inflation factors (VIF) on a non-redundant, reference-coded design.
 C. Information test: CV loss when a field / concept group is removed from the frozen config.
 D. Penalties: L2 (current) vs L1 vs elastic net, with CV AP, OOF F1 and #non-zero weights.
 E. Decision threshold: what each cut-off on the score means (OOF, frozen config).
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.data import FEATURE_COLUMNS, INTERNET_ADDONS, TARGET_COL, ID_COL, load_split
from src.evaluation import best_f1_threshold, classification_metrics
from src.features import FeatureBuilder
from src.inference import EXPLANATION_GROUPS, _source_columns
from src.models import build_pipeline, make_preprocessor
from src.train import cv_folds

ENGINEERED = ["n_services", "tenure_group", "avg_monthly_charge", "charge_change"]


def threshold_figure(sweep: np.ndarray, curve: pd.DataFrame, frozen_thr: float, name: str) -> None:
    from src import plotting
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(7.0, 4.4))
    share = curve["n_flagged"] / curve["n"]
    for col, label, color in (("precision", "Precision", plotting.SERIES[0]),
                              ("recall", "Recall", plotting.SERIES[1]),
                              ("f1", "F1", plotting.SERIES[2])):
        ax.plot(sweep, curve[col], color=color, label=label)
    ax.plot(sweep, share, color=plotting.NEUTRAL, lw=1.5, ls=":", label="Share of customers flagged")
    ax.axvline(frozen_thr, color=plotting.TEXT_2, lw=1, ls="--")
    ax.text(frozen_thr + 0.01, 0.04, f"chosen {frozen_thr:.3f} (max F1)", fontsize=8,
            color=plotting.TEXT_2)
    ax.set(xlabel="Threshold on predicted churn risk (flag if risk ≥ threshold)", ylabel="Value",
           xlim=(0.05, 0.70), ylim=(0, 1.02),
           title=f"Threshold trade-off, 5-fold OOF (training): {plotting.MODEL_LABELS[name]}")
    ax.legend(loc="upper right", fontsize=8)
    plotting.save(fig, config.FIGURES_DIR / "threshold_tradeoff.png")


class DropColumns(BaseEstimator, TransformerMixin):
    """Remove named columns after feature construction (used only for the information test)."""

    def __init__(self, columns: tuple[str, ...] = ()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[c for c in self.columns if c in X.columns])


def frozen_config() -> dict:
    """The L2 logistic configuration selected by the family comparison (the v1.0 model)."""
    exp = json.loads((config.REPORTS_DIR / "experiments.json").read_text(encoding="utf-8"))
    return exp["candidates"]["logreg_full"]["best_params"]


def final_pipeline() -> tuple[Pipeline, float, str]:
    """The deployed model's configuration (unfitted) and its frozen threshold."""
    meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    return (build_pipeline(meta["selected_model"]).set_params(**meta["best_params"]),
            meta["threshold"], meta["selected_model"])


def lr_pipeline(drop: tuple[str, ...] = (), C: float | None = None, l1_ratio: float = 0.0) -> Pipeline:
    p = frozen_config()
    fb = FeatureBuilder(**{k.split("__", 1)[1]: v for k, v in p.items() if k.startswith("features__")})
    solver = "lbfgs" if l1_ratio == 0 else "saga"
    model = LogisticRegression(C=C if C is not None else p["model__C"], l1_ratio=l1_ratio,
                               class_weight=p["model__class_weight"], solver=solver,
                               max_iter=20000, random_state=config.RANDOM_SEED)
    return Pipeline([("features", fb), ("drop", DropColumns(tuple(drop))),
                     ("preprocess", make_preprocessor()), ("model", model)])


# ---------------------------------------------------------------------------------------------
def _rank_info(pipe, X: pd.DataFrame) -> tuple[np.ndarray, list[str], int]:
    T = np.asarray(pipe.transform(X), dtype=float)
    names = list(pipe.named_steps["preprocess"].get_feature_names_out())
    return T, names, int(np.linalg.matrix_rank(np.column_stack([np.ones(len(T)), T])))


def exact_dependencies(X: pd.DataFrame) -> dict:
    """Dependencies in the 47-input design (v1.0/v1.1), plus the final model's input design."""
    T, names, rank = _rank_info(lr_pipeline()[:-1].fit(X), X)
    final = joblib.load(config.MODEL_PATH)["pipeline"][:-1]
    _, final_names, final_rank = _rank_info(final, X)

    # Identical columns.
    dup_groups: dict[bytes, list[str]] = {}
    for j, n in enumerate(names):
        dup_groups.setdefault(np.round(T[:, j], 10).tobytes(), []).append(n)
    identical = [g for g in dup_groups.values() if len(g) > 1]

    def r2(target: str, predictors: list[str]) -> float:
        A = np.column_stack([np.ones(len(T))] + [T[:, names.index(p)] for p in predictors])
        y = T[:, names.index(target)]
        resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        return float(1 - resid.var() / y.var())

    service_dummies = [n for n in names if n.startswith("cat__") and
                       any(n.startswith(f"cat__{c}_") for c in
                           ("PhoneService", "MultipleLines", "InternetService", *INTERNET_ADDONS))]
    charge_inputs = service_dummies
    return {
        "n_model_inputs": len(names),
        "design_rank_with_intercept": rank,
        "rank_deficiency": len(names) + 1 - rank,
        "identical_column_groups": identical,
        "r2_n_services_from_service_dummies": r2("num__n_services", service_dummies),
        "r2_MonthlyCharges_from_service_dummies": r2("num__MonthlyCharges", charge_inputs),
        "r2_avg_monthly_charge_from_MonthlyCharges": r2("num__avg_monthly_charge", ["num__MonthlyCharges"]),
        "r2_TotalCharges_from_tenure_and_MonthlyCharges_and_product": None,  # filled below
        "final_model_inputs": len(final_names),
        "final_rank_deficiency": len(final_names) + 1 - final_rank,
    }


def vif_table(train: pd.DataFrame) -> pd.DataFrame:
    """VIF_j = 1 / (1 - R^2_j), regressing each column on all others (+ intercept).

    Design: the 19 inputs + avg_monthly_charge / charge_change / tenure_group, with
    'No internet/phone service' merged into 'No' and one reference level dropped per category,
    i.e. the exact dependencies removed so VIFs are finite. Left out because they are exact
    linear combinations of other columns (infinite VIF by construction): n_services (sum of
    service dummies) and charge_change (= MonthlyCharges - avg_monthly_charge).
    """
    fb = (FeatureBuilder(add_engineered=True, merge_no_service=True).transform(train)
          .drop(columns=["n_services", "charge_change"]))
    num = fb.select_dtypes("number")
    cat = pd.get_dummies(fb.select_dtypes(exclude="number"), drop_first=True, dtype=float)
    D = pd.concat([num, cat], axis=1)
    D = (D - D.mean()) / D.std()
    A = D.to_numpy()
    rows = []
    for j, col in enumerate(D.columns):
        others = np.column_stack([np.ones(len(A)), np.delete(A, j, axis=1)])
        resid = A[:, j] - others @ np.linalg.lstsq(others, A[:, j], rcond=None)[0]
        r2 = 1 - resid.var() / A[:, j].var()
        rows.append({"column": col, "r2_from_others": r2, "vif": 1 / max(1 - r2, 1e-12)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def information_test(X, y, folds) -> pd.DataFrame:
    """Paired per-fold change in AP / ROC-AUC when a unit is removed from the frozen config."""
    def run(drop: tuple[str, ...]) -> pd.DataFrame:
        r = cross_validate(lr_pipeline(drop), X, y, cv=folds, scoring=["average_precision", "roc_auc"],
                           n_jobs=-1)
        return pd.DataFrame({"ap": r["test_average_precision"], "auc": r["test_roc_auc"]})

    full = run(())
    units = {f"field: {c}": (c,) for c in FEATURE_COLUMNS}
    units |= {f"engineered: {c}": (c,) for c in ENGINEERED}
    units |= {f"GROUP: {g}": tuple(cols) for g, cols in EXPLANATION_GROUPS.items()}
    rows = []
    for label, cols in units.items():
        d = run(cols) - full
        rows.append({"removed": label, "delta_ap": d["ap"].mean(), "delta_ap_fold_sd": d["ap"].std(ddof=1),
                     "delta_auc": d["auc"].mean(), "delta_auc_fold_sd": d["auc"].std(ddof=1)})
    out = pd.DataFrame(rows).sort_values("delta_ap").reset_index(drop=True)
    out.attrs["full_ap"], out.attrs["full_auc"] = float(full["ap"].mean()), float(full["auc"].mean())
    return out


def penalty_comparison(X, y, ids, folds) -> pd.DataFrame:
    rows = []
    settings = [("L2 (v1.0 config)", None, 0.0)]
    settings += [("L1", c, 1.0) for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0)]
    settings += [("Elastic net 0.5", c, 0.5) for c in (0.01, 0.03, 0.1, 1.0)]
    y_arr = y.to_numpy()
    for label, C, l1 in settings:
        pipe = lr_pipeline(C=C, l1_ratio=l1)
        scores = cross_val_predict(pipe, X, y, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]
        thr, _ = best_f1_threshold(y_arr, scores)
        m = classification_metrics(y_arr, scores, ids, thr)
        fitted = pipe.fit(X, y)
        coef = fitted.named_steps["model"].coef_[0]
        names = fitted.named_steps["preprocess"].get_feature_names_out()
        fields = sorted({f for f, w in zip(_source_columns(names), coef) if abs(w) > 1e-8})
        rows.append({"penalty": label, "C": C if C is not None else frozen_config()["model__C"],
                     "nonzero_weights": int((np.abs(coef) > 1e-8).sum()), "n_weights": len(coef),
                     "fields_used": len(fields), "dropped_fields": sorted(
                         (set(FEATURE_COLUMNS) | set(ENGINEERED)) - set(fields)),
                     "oof_ap": m["average_precision"], "oof_auc": m["roc_auc"], "oof_f1": m["f1"],
                     "threshold": thr, "oof_brier": m["brier"]})
    return pd.DataFrame(rows)


def threshold_table(X, y, ids, folds) -> tuple[pd.DataFrame, float]:
    """Precision / recall / F1 of the FINAL model at several cut-offs, on its OOF scores.

    Only the frozen threshold was selected (F1-maximising over every distinct OOF score);
    the other rows are round illustrative values, plus a fine sweep for the figure.
    """
    pipe, frozen_thr, name = final_pipeline()
    scores = cross_val_predict(pipe, X, y, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]
    sweep = np.round(np.arange(0.05, 0.71, 0.01), 2)
    curve = pd.DataFrame([classification_metrics(y.to_numpy(), scores, ids, t) for t in sweep])
    threshold_figure(sweep, curve, frozen_thr, name)
    rows = []
    for t in (0.20, 0.30, frozen_thr, 0.40, 0.50, 0.60):
        m = classification_metrics(y.to_numpy(), scores, ids, t)
        rows.append({"threshold_p": t, "equivalent_linear_score_z": float(np.log(t / (1 - t))),
                     "flagged": m["n_flagged"], "flagged_share": m["n_flagged"] / m["n"],
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
    return pd.DataFrame(rows), frozen_thr


# ---------------------------------------------------------------------------------------------
def to_md(dep: dict, vif: pd.DataFrame, info: pd.DataFrame, pen: pd.DataFrame,
          thr: pd.DataFrame, frozen_thr: float) -> str:
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    f4 = lambda v: f"{v:+.4f}"  # noqa: E731
    vif_rows = [f"| {r.column} | {r.r2_from_others:.3f} | {r.vif:.1f} |" for r in vif.head(15).itertuples()]
    info_rows = [f"| {r.removed} | {f4(r.delta_ap)} ± {r.delta_ap_fold_sd:.4f} | "
                 f"{f4(r.delta_auc)} ± {r.delta_auc_fold_sd:.4f} |" for r in info.itertuples()]
    pen_rows = [f"| {r.penalty} | {r.C:g} | {r.nonzero_weights}/{r.n_weights} | {r.fields_used} | "
                f"{f3(r.oof_ap)} | {f3(r.oof_auc)} | {f3(r.oof_f1)} | {f3(r.threshold)} | "
                f"{', '.join(r.dropped_fields) or '—'} |" for r in pen.itertuples()]
    thr_rows = [f"| {r.threshold_p:.3f}{' (frozen)' if np.isclose(r.threshold_p, frozen_thr) else ''} | "
                f"{r.equivalent_linear_score_z:+.3f} | {r.flagged} ({r.flagged_share:.0%}) | "
                f"{f3(r.precision)} | {f3(r.recall)} | {f3(r.f1)} |" for r in thr.itertuples()]
    return "\n".join([
        "# Collinearity, feature information and penalties (training split, 5-fold CV)",
        "",
        "_Generated by `python -m src.collinearity`. Diagnostic only: the frozen model is unchanged "
        "and the test split was not used._",
        "",
        "## A. Exact dependencies in the model inputs",
        f"- v1.0/v1.1 design: {dep['n_model_inputs']} model inputs + intercept; matrix rank "
        f"{dep['design_rank_with_intercept']} → **{dep['rank_deficiency']} exact linear dependencies**.",
        f"- Final model (v1.2, n_services and charge_change removed): {dep['final_model_inputs']} "
        f"inputs, {dep['final_rank_deficiency']} exact dependencies (the remaining ones come from "
        "one-hot sets and the repeated 'No internet service' column; L1/L2 handle these).",
        f"- Identical columns: {dep['identical_column_groups']}",
        f"- R² of n_services from the service dummies: {dep['r2_n_services_from_service_dummies']:.4f} "
        "(an exact sum).",
        f"- R² of MonthlyCharges from the service dummies: {dep['r2_MonthlyCharges_from_service_dummies']:.4f}.",
        f"- R² of avg_monthly_charge from MonthlyCharges: {dep['r2_avg_monthly_charge_from_MonthlyCharges']:.4f}.",
        f"- R² of TotalCharges from tenure, MonthlyCharges and tenure × MonthlyCharges (tenure > 0): "
        f"{dep['r2_TotalCharges_from_tenure_and_MonthlyCharges_and_product']:.4f}.",
        "- Sources: full one-hot sets per multi-level category (each sums to 1, like the intercept); "
        "'No internet service' repeated across 6 add-ons and InternetService; n_services as a sum of "
        "dummies; charge_change = MonthlyCharges − avg_monthly_charge. L2 regularisation makes the fit unique despite this, but **individual weights are "
        "not separately identifiable**. That is why explanations are reported by concept group.",
        "",
        "## B. VIF on a non-redundant design (top 15)",
        "Exact dependencies removed (merged no-service levels, reference coding; n_services and "
        "charge_change left out as exact combinations). "
        "Rule of thumb: VIF > 10 = severe.",
        "",
        "| column | R² from other columns | VIF |", "|---|---|---|", *vif_rows,
        "",
        "## C. Information test: CV change when a unit is removed (L2 v1.0 configuration)",
        f"Full model: CV AP {info.attrs['full_ap']:.4f}, ROC-AUC {info.attrs['full_auc']:.4f}. "
        "Negative = removal hurts. ± = fold SD of the paired difference.",
        "",
        "| removed | Δ AP | Δ ROC-AUC |", "|---|---|---|", *info_rows,
        "",
        "## D. Penalty comparison (same folds, same F1-threshold policy)",
        "",
        "| penalty | C | non-zero weights | fields used | OOF AP | OOF AUC | OOF F1 | threshold | fields dropped |",
        "|---|---|---|---|---|---|---|---|---|", *pen_rows,
        "",
        "## E. Decision threshold of the final (deployed) model (OOF)",
        "Flag a customer when p = σ(z) ≥ t, equivalently when the linear score z ≥ ln(t / (1 − t)). "
        "Only the frozen threshold was *selected* (F1-maximising over every distinct OOF score); "
        "the other rows are round illustrative values. Figure: `figures/threshold_tradeoff.png`.",
        "",
        "| threshold p | linear score z | flagged | precision | recall | F1 |",
        "|---|---|---|---|---|---|", *thr_rows,
    ]) + "\n"


def main() -> None:
    t0 = time.time()
    train, _ = load_split()
    X, y = train.drop(columns=[TARGET_COL]), train[TARGET_COL]
    ids = train[ID_COL].to_numpy()
    folds = cv_folds(train)

    dep = exact_dependencies(X)
    billed = train[train.tenure > 0]
    A = np.column_stack([np.ones(len(billed)), billed.tenure, billed.MonthlyCharges,
                         billed.tenure * billed.MonthlyCharges])
    resid = billed.TotalCharges - A @ np.linalg.lstsq(A, billed.TotalCharges, rcond=None)[0]
    dep["r2_TotalCharges_from_tenure_and_MonthlyCharges_and_product"] = float(
        1 - resid.var() / billed.TotalCharges.var())
    vif = vif_table(train)
    info = information_test(X, y, folds)
    pen = penalty_comparison(X, y, ids, folds)
    thr, frozen_thr = threshold_table(X, y, ids, folds)

    out = {"exact_dependencies": dep, "vif": vif.to_dict(orient="records"),
           "information_test": {"full_ap": info.attrs["full_ap"], "full_auc": info.attrs["full_auc"],
                                "rows": info.to_dict(orient="records")},
           "penalties": pen.to_dict(orient="records"), "thresholds": thr.to_dict(orient="records")}
    (config.REPORTS_DIR / "collinearity.json").write_text(json.dumps(out, indent=2, default=float),
                                                          encoding="utf-8")
    (config.REPORTS_DIR / "collinearity.md").write_text(to_md(dep, vif, info, pen, thr, frozen_thr),
                                                        encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
