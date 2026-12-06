"""Final, one-shot evaluation of the FROZEN model on the held-out 20% test split.

Run:  python -m src.evaluate_test
Nothing here fits, tunes or re-selects anything. The script refuses to run if the saved model,
data file or test split no longer match the fingerprints recorded when the model was frozen.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src import config, plotting
from src.data import FEATURE_COLUMNS, ID_COL, TARGET_COL, file_sha256, load_split
from src.evaluation import (
    calibration_table, classification_metrics, expected_calibration_error,
)

N_BOOTSTRAP = 2000


def verify_frozen_state(meta: dict) -> None:
    problems = []
    if file_sha256(config.RAW_DATA_PATH) != meta["data"]["sha256"]:
        problems.append("data file changed since the model was frozen")
    if file_sha256(config.TEST_IDS_PATH) != meta["split"]["test_ids_sha256"]:
        problems.append("test split record changed since the model was frozen")
    for name, digest in meta["artifacts_sha256"].items():
        if file_sha256(config.MODELS_DIR / name) != digest:
            problems.append(f"model artifact {name} changed since it was frozen")
    if problems:
        raise RuntimeError("; ".join(problems))


def test_set_use(meta: dict) -> dict:
    """Disclose earlier evaluations of this test split and compare with them."""
    history = []
    for version, info in meta.get("previous_versions", {}).items():
        history.append({"version": version, "model": info["model"],
                        "selected": info["test_results"],
                        "all_criteria_met": info["all_criteria_met"]})
    return {
        "times_test_split_evaluated_including_this": len(history) + 1,
        "previous": history,
        "disclosure": (
            f"This test split was already evaluated {len(history)} time(s) before "
            f"(versions {', '.join('v' + h['version'] for h in history)}). The later changes "
            "(v1.1: L2 -> L1 penalty; v1.2: removal of two zero-weight engineered features) were "
            "made for simplicity at equivalent training-CV performance, and their settings were "
            "chosen on training CV only. They were decided after earlier test results were "
            "known, so these test figures are not a fully untouched estimate."
        ) if history else "First evaluation of this test split.",
    }


def bootstrap(y: np.ndarray, s_model: np.ndarray, t_model: float, s_base: np.ndarray,
              t_base: float) -> dict[str, list[float]]:
    """Percentile 95% intervals (stratified resampling of the test set, fixed seed)."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    f1s, aucs, gains = [], [], []
    for _ in range(N_BOOTSTRAP):
        idx = np.r_[rng.choice(pos, pos.size), rng.choice(neg, neg.size)]
        yy = y[idx]
        f1m = f1_score(yy, s_model[idx] >= t_model)
        f1s.append(f1m)
        aucs.append(roc_auc_score(yy, s_model[idx]))
        gains.append(f1m - f1_score(yy, s_base[idx] >= t_base))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"f1": ci(f1s), "roc_auc": ci(aucs), "f1_gain_over_baseline": ci(gains),
            "share_of_resamples_gain_ge_0.03": float(np.mean(np.array(gains) >= 0.03))}


def main() -> None:
    meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    verify_frozen_state(meta)
    train, test = load_split()

    model = joblib.load(config.MODEL_PATH)
    baseline = joblib.load(config.BASELINE_MODEL_PATH)
    X_test = test.drop(columns=[TARGET_COL])
    y = test[TARGET_COL].to_numpy()
    ids = test[ID_COL].to_numpy()

    s_model = model["pipeline"].predict_proba(X_test)[:, 1]
    s_base = baseline["pipeline"].predict_proba(X_test)[:, 1]
    m_model = classification_metrics(y, s_model, ids, model["threshold"])
    m_base = classification_metrics(y, s_base, ids, baseline["threshold"])
    m_major = classification_metrics(y, np.zeros_like(s_model), ids, 0.5)
    m_flag_all = classification_metrics(y, np.ones_like(s_model), ids, 0.5)

    gain = m_model["f1"] - m_base["f1"]
    acc = config.ACCEPTANCE
    criteria = {
        "test_f1_ge_0.60": {"value": m_model["f1"], "target": acc["min_test_f1"],
                            "met": m_model["f1"] >= acc["min_test_f1"]},
        "test_roc_auc_ge_0.83": {"value": m_model["roc_auc"], "target": acc["min_test_roc_auc"],
                                 "met": m_model["roc_auc"] >= acc["min_test_roc_auc"]},
        "f1_gain_over_3feature_ge_0.03": {
            "value": gain, "target": acc["min_f1_gain_over_3feature_baseline"],
            "met": gain >= acc["min_f1_gain_over_3feature_baseline"]},
    }

    # Sensitivity: drop test rows whose exact predictor profile also occurs in train.
    feats = list(FEATURE_COLUMNS)
    train_profiles = set(map(tuple, train[feats].astype(str).values))
    novel = ~test[feats].astype(str).apply(tuple, axis=1).isin(train_profiles).to_numpy()
    sensitivity = {
        "n_excluded": int((~novel).sum()),
        "selected": classification_metrics(y[novel], s_model[novel], ids[novel], model["threshold"]),
        "baseline_3feature": classification_metrics(y[novel], s_base[novel], ids[novel],
                                                    baseline["threshold"]),
    }

    cal = calibration_table(y, s_model)
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": meta["model_version"],
        "selected_model": meta["selected_model"],
        "artifacts_sha256": meta["artifacts_sha256"],
        "note": "Frozen model and thresholds from training-only CV; nothing tuned on test.",
        "test_set_use": test_set_use(meta),
        "selected": m_model,
        "baseline_3feature": m_base,
        "majority_baseline": m_major,
        "flag_everyone_reference": m_flag_all,
        "acceptance_criteria": criteria,
        "all_criteria_met": all(c["met"] for c in criteria.values()),
        "bootstrap_95ci": bootstrap(y, s_model, model["threshold"], s_base, baseline["threshold"]),
        "calibration": {"ece": expected_calibration_error(y, s_model),
                        "table": cal.round(4).to_dict(orient="list")},
        "sensitivity_novel_profiles_only": sensitivity,
    }
    (config.REPORTS_DIR / "test_evaluation.json").write_text(json.dumps(report, indent=2),
                                                             encoding="utf-8")

    sel = meta["selected_model"]
    curves = {sel: (y, s_model), "logreg_3feature": (y, s_base)}
    points = {sel: (m_model["recall"], m_model["precision"]),
              "logreg_3feature": (m_base["recall"], m_base["precision"])}
    plotting.pr_curves(curves, "Precision-recall, held-out test set", float(y.mean()),
                       config.FIGURES_DIR / "test_pr_curve.png", points=points)
    plotting.roc_curves(curves, "ROC, held-out test set", config.FIGURES_DIR / "test_roc_curve.png")
    plotting.confusion_plot(m_model["confusion_matrix"],
                            f"Test confusion matrix (threshold {model['threshold']:.3f})",
                            config.FIGURES_DIR / "test_confusion_matrix.png")
    plotting.calibration_plot(cal, "Calibration, held-out test set",
                              config.FIGURES_DIR / "test_calibration.png")

    table = pd.DataFrame({k: report[k] for k in
                          ("selected", "baseline_3feature", "majority_baseline")}).T
    print(table[["threshold", "precision", "recall", "f1", "roc_auc", "average_precision",
                 "top_recall", "brier"]].to_string())
    print(json.dumps(criteria, indent=2))


if __name__ == "__main__":
    main()
