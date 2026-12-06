"""Model comparison, selection and freezing using the TRAINING split only.

Run:  python -m src.train
Steps
 1. Recreate the stratified 80/20 split; record test IDs. The test rows are not used here.
 2. For each candidate, a bounded grid search with 5-fold stratified CV (same folds for all),
    scored by average precision (threshold-free, focused on the churn class).
 3. For each candidate's best configuration: pooled out-of-fold (OOF) churn scores, the
    F1-maximising threshold on those OOF scores, and OOF metrics at that threshold.
 4. Class weighting is reported explicitly (best weighted vs best unweighted config per family).
 5. Selection by the rule declared in config.py (best OOF F1; prefer simpler if comparable).
 6. Refit the selected model and the 3-feature baseline on the full training split, save them
    with their thresholds, and write metadata (fingerprints, split, settings, versions).
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, cross_validate,
)

from src import config, plotting
from src.data import (
    CATEGORICAL_LEVELS, FEATURE_COLUMNS, ID_COL, TARGET_COL, file_sha256, load_split,
    load_clean, save_test_ids, split_train_test,
)
from src.evaluation import (
    best_f1_threshold, calibration_table, classification_metrics, expected_calibration_error,
    threshold_free_metrics,
)
from src.models import PARAM_GRIDS, build_pipeline

CANDIDATES = ["logreg_3feature", "logreg_full", "random_forest", "gradient_boosting"]
PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib"]


def cv_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=config.N_CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    return list(skf.split(train, train[TARGET_COL]))


def _jsonable(params: dict[str, Any]) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, (list, tuple)) else
                v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
            for k, v in params.items()}


def oof_scores(name: str, params: dict, X: pd.DataFrame, y: pd.Series, folds: list) -> np.ndarray:
    pipe = build_pipeline(name).set_params(**params)
    return cross_val_predict(pipe, X, y, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]


def per_fold_summary(y: np.ndarray, scores: np.ndarray, ids: np.ndarray, folds: list,
                     threshold: float) -> dict[str, dict[str, float]]:
    rows = []
    for _, val_idx in folds:
        m = threshold_free_metrics(y[val_idx], scores[val_idx], ids[val_idx])
        m["f1_at_threshold"] = classification_metrics(
            y[val_idx], scores[val_idx], ids[val_idx], threshold)["f1"]
        rows.append(m)
    frame = pd.DataFrame(rows)
    return {c: {"mean": float(frame[c].mean()), "std": float(frame[c].std(ddof=1))}
            for c in frame.columns}


def summarise_grid(search: GridSearchCV) -> dict[str, Any]:
    res = pd.DataFrame(search.cv_results_)
    params = res["params"].apply(_jsonable)
    res = res.assign(params=params)
    top = res.sort_values("rank_test_score").head(5)

    def best_by(key_fn) -> dict[str, float]:
        keys = params.apply(lambda p: str(key_fn(p)))  # str() keeps None distinct from NaN
        return {k: float(res.loc[keys == k, "mean_test_score"].max()) for k in keys.unique()}

    variant = lambda p: (f"merge={p['features__merge_no_service']},"  # noqa: E731
                         f"engineered={p['features__add_engineered']},"
                         f"drop_total={p['features__drop_total_charges']}")
    out = {
        "n_configurations": int(len(res)),
        "top5": [{"params": r.params, "mean_ap": float(r.mean_test_score),
                  "std_ap": float(r.std_test_score)} for r in top.itertuples()],
        # Marginal view: best mean AP achievable with each value of each hyperparameter.
        "best_ap_by_param_value": {
            key: best_by(lambda p, key=key: p[key])
            for key in params.iloc[0] if not key.startswith("features__")
        },
    }
    if "features__add_engineered" in params.iloc[0]:
        out["best_ap_by_feature_variant"] = best_by(variant)
    return out


def best_params_for(search: GridSearchCV, class_weight: Any) -> dict:
    """Best configuration restricted to a given class_weight setting."""
    res = pd.DataFrame(search.cv_results_)
    mask = res["params"].apply(lambda p: p.get("model__class_weight") == class_weight)
    return res.loc[res.loc[mask, "mean_test_score"].idxmax(), "params"]


def select(results: dict[str, dict]) -> tuple[str, str]:
    """Apply the pre-declared rule. Returns (selected name, explanation)."""
    best = max(results, key=lambda n: results[n]["oof"]["f1"])
    bf1, bauc = results[best]["oof"]["f1"], results[best]["oof"]["roc_auc"]
    comparable = [n for n in results
                  if results[n]["oof"]["f1"] >= bf1 - config.SELECTION_F1_TOLERANCE
                  and results[n]["oof"]["roc_auc"] >= bauc - config.SELECTION_AUC_TOLERANCE]
    chosen = min(comparable, key=lambda n: (config.COMPLEXITY_ORDER[n], -results[n]["oof"]["f1"]))
    why = (f"Highest OOF F1: {best} ({bf1:.4f}, ROC-AUC {bauc:.4f}). Comparable within "
           f"F1 -{config.SELECTION_F1_TOLERANCE} and AUC -{config.SELECTION_AUC_TOLERANCE}: "
           f"{comparable}. Simplest comparable: {chosen}.")
    return chosen, why


def c_boundary_check(name: str, params: dict, X: pd.DataFrame, y: pd.Series,
                     folds: list) -> dict[str, Any] | None:
    """If a logistic model's best C sits at the edge of its grid, report CV AP one and two
    decades further out. Reporting only: the frozen configuration is not changed."""
    if "model__C" not in params:
        return None
    grid_c = sorted({c for g in PARAM_GRIDS[name] for c in g["model__C"]})
    c = params["model__C"]
    if c not in (grid_c[0], grid_c[-1]):
        return {"at_boundary": False}
    step = 10.0 if c == grid_c[-1] else 0.1
    out = {"at_boundary": True, "grid": grid_c, "mean_ap": {}}
    for value in (c, c * step, c * step * step):
        pipe = build_pipeline(name).set_params(**{**params, "model__C": value})
        scores = cross_val_score(pipe, X, y, cv=folds, scoring="average_precision", n_jobs=-1)
        out["mean_ap"][str(value)] = float(scores.mean())
    return out


def l1_refinement(base_params: dict, X: pd.DataFrame, y: pd.Series, folds: list) -> dict[str, Any]:
    """Re-fit the selected logistic configuration with an L1 penalty (v1.1).

    Feature settings and class weighting are kept from the selected L2 configuration; only the
    penalty changes. C is chosen on training CV by the one-standard-error rule (config.py).
    """
    keep = {k: v for k, v in base_params.items() if k != "model__C"}
    keep["features__engineered"] = list(config.FINAL_ENGINEERED_FEATURES)  # v1.2
    path = []
    for C in config.L1_C_GRID:
        r = cross_validate(build_pipeline("logreg_l1").set_params(**keep, model__C=C), X, y, cv=folds,
                           scoring="average_precision", n_jobs=-1)
        ap = r["test_score"]
        path.append({"C": C, "mean_ap": float(ap.mean()),
                     "se_ap": float(ap.std(ddof=1) / np.sqrt(len(ap)))})
    best = max(path, key=lambda r: r["mean_ap"])
    cutoff = best["mean_ap"] - best["se_ap"]
    chosen = min((r for r in path if r["mean_ap"] >= cutoff), key=lambda r: r["C"])
    return {"rule": "smallest C with mean CV AP >= best mean AP - 1 SE",
            "path": path, "best_C": best["C"], "cutoff_ap": cutoff, "chosen_C": chosen["C"],
            "params": {**keep, "model__C": chosen["C"]}}


def linear_background(pipe, X: pd.DataFrame) -> list[float] | None:
    """Reference point for per-customer explanations of a linear model: the mean of each
    transformed model input over the training split. None for non-linear models."""
    if not isinstance(pipe.named_steps["model"], LogisticRegression):
        return None
    transformed = pipe[:-1].transform(X)
    return [float(v) for v in np.asarray(transformed).mean(axis=0)]


def main() -> None:
    t0 = time.time()
    clean = load_clean()
    train, test = split_train_test(clean)
    save_test_ids(test)
    train, _ = load_split()  # re-check against the recorded IDs
    del test  # the test split is not used anywhere below

    X, y = train.drop(columns=[TARGET_COL]), train[TARGET_COL]
    y_arr, ids = y.to_numpy(), train[ID_COL].to_numpy()
    folds = cv_folds(train)

    results: dict[str, dict] = {}
    raw_params: dict[str, dict] = {}
    oof: dict[str, np.ndarray] = {}
    for name in CANDIDATES:
        t = time.time()
        search = GridSearchCV(build_pipeline(name), PARAM_GRIDS[name], scoring="average_precision",
                              cv=folds, n_jobs=-1, refit=False)
        search.fit(X, y)
        params = search.best_params_
        raw_params[name] = params
        scores = oof_scores(name, params, X, y, folds)
        thr, _ = best_f1_threshold(y_arr, scores)
        weighting = {}
        for cw in (None, "balanced" if name != "random_forest" else "balanced_subsample"):
            p = best_params_for(search, cw)
            s = scores if p == params else oof_scores(name, p, X, y, folds)
            t_cw, f1_cw = best_f1_threshold(y_arr, s)
            weighting[str(cw)] = {"params": _jsonable(p), "oof_f1": f1_cw, "threshold": t_cw,
                                  "oof_brier": threshold_free_metrics(y_arr, s, ids)["brier"],
                                  "oof_ece": expected_calibration_error(y_arr, s)}
        oof[name] = scores
        results[name] = {
            "best_params": _jsonable(params),
            "grid": summarise_grid(search),
            "threshold": thr,
            "oof": classification_metrics(y_arr, scores, ids, thr),
            "oof_ece": expected_calibration_error(y_arr, scores),
            "per_fold": per_fold_summary(y_arr, scores, ids, folds, thr),
            "class_weighting": weighting,
            "seconds": round(time.time() - t, 1),
        }
        print(f"{name}: OOF F1 {results[name]['oof']['f1']:.4f} AUC "
              f"{results[name]['oof']['roc_auc']:.4f} AP {results[name]['oof']['average_precision']:.4f}"
              f" thr {thr:.3f} ({results[name]['seconds']}s)", flush=True)

    # Majority-class baseline: always predicts "No" (score 0 for churn).
    maj = build_pipeline("majority")
    maj_scores = cross_val_predict(maj, X, y, cv=folds, method="predict_proba")[:, 1]
    majority = classification_metrics(y_arr, maj_scores, ids, threshold=0.5)
    flag_all = classification_metrics(y_arr, np.ones_like(y_arr, dtype=float), ids, threshold=0.5)

    selected, why = select(results)
    print("SELECTED:", selected, "|", why)
    boundary = c_boundary_check(selected, raw_params[selected], X, y, folds)

    # ---- v1.1: L1 refinement of the selected logistic model (training CV only) -------------
    family, l1 = selected, None
    if config.L1_REFINEMENT and selected == "logreg_full":
        l1 = l1_refinement(raw_params[selected], X, y, folds)
        final = "logreg_l1"
        raw_params[final] = l1["params"]
        scores = oof_scores(final, l1["params"], X, y, folds)
        thr, _ = best_f1_threshold(y_arr, scores)
        oof[final] = scores
        results[final] = {
            "best_params": _jsonable(l1["params"]), "threshold": thr,
            "oof": classification_metrics(y_arr, scores, ids, thr),
            "oof_ece": expected_calibration_error(y_arr, scores),
            "per_fold": per_fold_summary(y_arr, scores, ids, folds, thr),
        }
        selected = final
        why += (f" Final refinement of {family}: L1 penalty (v1.1) with engineered features "
                f"{config.FINAL_ENGINEERED_FEATURES} (v1.2); C = {l1['chosen_C']} by the one-SE "
                f"rule (best C {l1['best_C']}).")
        print(f"{final}: C {l1['chosen_C']} OOF F1 {results[final]['oof']['f1']:.4f} "
              f"AUC {results[final]['oof']['roc_auc']:.4f} AP "
              f"{results[final]['oof']['average_precision']:.4f} thr {thr:.3f}", flush=True)

    # ---- Refit on the full training split and freeze --------------------------------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundles = {}
    for name, path in ((selected, config.MODEL_PATH), ("logreg_3feature", config.BASELINE_MODEL_PATH)):
        pipe = build_pipeline(name).set_params(**raw_params[name])
        pipe.fit(X, y)
        bundle = {
            "pipeline": pipe,
            "model_name": name,
            "model_version": config.MODEL_VERSION,
            "threshold": results[name]["threshold"],
            "explanation_background": linear_background(pipe, X),
        }
        joblib.dump(bundle, path)
        bundles[name] = path

    oof_cal = calibration_table(y_arr, oof[selected])
    meta = {
        "model_version": config.MODEL_VERSION,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": selected,
        "selected_family": family,
        "selection_rule": why,
        "penalty_refinement": l1 and {k: l1[k] for k in ("rule", "path", "best_C", "cutoff_ap", "chosen_C")},
        "non_zero_weights": int((np.abs(joblib.load(config.MODEL_PATH)["pipeline"]
                                        .named_steps["model"].coef_) > 1e-8).sum()),
        "previous_versions": config.PREVIOUS_VERSIONS,
        "threshold": results[selected]["threshold"],
        "threshold_policy": "maximise churn F1 on pooled 5-fold OOF training scores; flag if score >= threshold",
        "ranking_policy": "score desc, ties by customerID asc; top 20% = first ceil(0.2*n)",
        "best_params": results[selected]["best_params"],
        "baseline_3feature": {"params": results["logreg_3feature"]["best_params"],
                              "threshold": results["logreg_3feature"]["threshold"]},
        "data": {"file": config.RAW_DATA_PATH.name, "sha256": file_sha256(config.RAW_DATA_PATH),
                 "rows": len(clean)},
        "split": {"seed": config.RANDOM_SEED, "test_size": config.TEST_SIZE,
                  "train_rows": len(train), "test_rows": len(clean) - len(train),
                  "train_churn_rate": float(y.mean()),
                  "test_ids_file": "data/splits/test_ids.csv",
                  "test_ids_sha256": file_sha256(config.TEST_IDS_PATH),
                  "cv": f"StratifiedKFold(n_splits={config.N_CV_FOLDS}, shuffle=True, random_state={config.RANDOM_SEED})"},
        "feature_schema": {
            "identifier": ID_COL, "target": TARGET_COL, "excluded_from_predictors": [ID_COL, TARGET_COL],
            "input_columns": list(FEATURE_COLUMNS),
            "categorical_levels": {k: list(v) for k, v in CATEGORICAL_LEVELS.items()},
            "numeric_training_ranges": {c: [float(train[c].min()), float(train[c].max())]
                                        for c in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")},
            "model_input_features": [str(f) for f in
                                     joblib.load(config.MODEL_PATH)["pipeline"]
                                     .named_steps["preprocess"].get_feature_names_out()],
        },
        "cv_summary": {n: {"oof": results[n]["oof"], "threshold": results[n]["threshold"]}
                       for n in results},
        "oof_calibration": {"ece": expected_calibration_error(y_arr, oof[selected]),
                            "brier": results[selected]["oof"]["brier"]},
        "artifacts_sha256": {p.name: file_sha256(p) for p in bundles.values()},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        **{p: version(p) for p in PACKAGES}},
    }
    config.METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    experiments = {"candidates": results, "majority_baseline": majority,
                   "flag_everyone_reference": flag_all, "selected": selected, "selection": why,
                   "c_boundary_check": boundary, "selected_family": family,
                   "l1_refinement": l1 and {**{k: l1[k] for k in ("rule", "path", "best_C",
                                                                   "cutoff_ap", "chosen_C")},
                                            "result": results.get("logreg_l1")},
                   "oof_calibration_table_selected": oof_cal.to_dict(orient="list"),
                   "runtime_seconds": round(time.time() - t0, 1)}
    (config.REPORTS_DIR / "experiments.json").write_text(json.dumps(experiments, indent=2),
                                                         encoding="utf-8")

    # ---- Figures (training OOF only) -------------------------------------------------------
    base = float(y.mean())
    order = ["logreg_full", "gradient_boosting", "random_forest", "logreg_3feature"]
    plotting.pr_curves({n: (y_arr, oof[n]) for n in order},
                       "Precision-recall, 5-fold out-of-fold (training split)", base,
                       config.FIGURES_DIR / "cv_pr_curves.png",
                       points={n: (results[n]["oof"]["recall"], results[n]["oof"]["precision"])
                               for n in order})
    plotting.roc_curves({n: (y_arr, oof[n]) for n in order},
                        "ROC, 5-fold out-of-fold (training split)", config.FIGURES_DIR / "cv_roc_curves.png")
    plotting.calibration_plot(oof_cal, f"Calibration, OOF: {plotting.MODEL_LABELS[selected]}",
                              config.FIGURES_DIR / "cv_calibration_selected.png")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
