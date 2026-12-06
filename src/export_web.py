"""Export the FROZEN model and verified dashboard data for the static web app (web/).

Run:  python -m src.export_web

The browser re-implements the saved pipeline (FeatureBuilder -> StandardScaler / OneHotEncoder
-> logistic regression) from the exported numbers, so no Python server is needed to score.
This script:
* refuses to run if the data, split or model differ from the fingerprints frozen at training;
* refuses to export a pipeline whose structure differs from what web/src/lib/model.js implements;
* checks that the exported numbers reproduce the pipeline before writing anything;
* writes deterministic files (no timestamps), so a test can confirm the committed export is current.

Outputs
  web/public/data/model.json             preprocessing parameters, weights, threshold, schema
  web/public/data/dashboard.json         observed descriptives + held-out test metrics, with sources
  web/public/data/sample_customers.csv   held-out test customers (raw records, Churn removed)
  web/public/data/customer_template.csv  header row for batch uploads
  web/tests/fixtures/expected_scores.json  Python outputs used by the browser parity tests
  web/tests/fixtures/validation_cases.json invalid / edge-case inputs and Python's verdicts
  web/tests/fixtures/csv_cases.json        CSV texts and how pandas reads them
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data import (
    CATEGORICAL_LEVELS, FEATURE_COLUMNS, ID_COL, INTERNET_ADDONS, NUMERIC_COLUMNS, TARGET_COL,
    InputValidationError, file_sha256, load_raw, load_split, validate_and_clean,
)
from src.evaluate_test import verify_frozen_state
from src.features import TENURE_BINS, TENURE_LABELS, FeatureBuilder
from src.inference import EXPLANATION_GROUPS, ChurnModel, _source_columns

WEB_DIR = config.PROJECT_ROOT / "web"
WEB_DATA_DIR = WEB_DIR / "public" / "data"
FIXTURES_DIR = WEB_DIR / "tests" / "fixtures"
TEST_EVAL_PATH = config.REPORTS_DIR / "test_evaluation.json"

# Inputs from which each engineered feature is derived (mirrors FeatureBuilder.transform).
ENGINEERED_SOURCES = {
    "tenure_group": ("tenure",),
    "avg_monthly_charge": ("tenure", "TotalCharges", "MonthlyCharges"),
}
EXPLANATION_ROWS = 1409  # held-out test customers carry explanation parity checks
PARITY_ATOL = 1e-12


# ---- model export ----------------------------------------------------------------------------
def _check_structure(model: ChurnModel) -> tuple[FeatureBuilder, ColumnTransformer, LogisticRegression]:
    """Fail loudly if the pipeline is not the linear structure the browser code implements."""
    steps = model.pipeline.named_steps
    if list(steps) != ["features", "preprocess", "model"]:
        raise ValueError(f"unexpected pipeline steps: {list(steps)}")
    fb, pre, lr = steps["features"], steps["preprocess"], steps["model"]
    p = fb.get_params()
    expected = {"columns": None, "merge_no_service": False, "add_engineered": True,
                "drop_total_charges": False}
    if {k: p[k] for k in expected} != expected:
        raise ValueError(f"FeatureBuilder settings not supported by the web export: {p}")
    if not set(p["engineered"]) <= set(ENGINEERED_SOURCES):
        raise ValueError(f"engineered features not supported by the web export: {p['engineered']}")
    if not isinstance(pre, ColumnTransformer) or pre.remainder != "drop":
        raise ValueError("preprocessor must be a ColumnTransformer that drops unused columns")
    names = [n for n, _, _ in pre.transformers_ if n != "remainder"]
    if names != ["num", "cat"]:
        raise ValueError(f"unexpected transformers: {names}")
    scaler, enc = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    if not (isinstance(scaler, StandardScaler) and scaler.with_mean and scaler.with_std):
        raise ValueError("numeric transformer must be a centring and scaling StandardScaler")
    if not (isinstance(enc, OneHotEncoder) and enc.drop == "if_binary"
            and enc.handle_unknown == "error"):
        raise ValueError("categorical transformer must be OneHotEncoder(drop='if_binary', "
                         "handle_unknown='error')")
    if not isinstance(lr, LogisticRegression) or list(lr.classes_) != [0, 1]:
        raise ValueError("final step must be a binary LogisticRegression with classes [0, 1]")
    return fb, pre, lr


def build_model_json(model: ChurnModel, meta: dict[str, Any]) -> dict[str, Any]:
    fb, pre, lr = _check_structure(model)
    cols = {n: list(c) for n, _, c in pre.transformers_ if n != "remainder"}
    scaler, enc = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    numeric = [{"name": n, "mean": float(m), "scale": float(s)}
               for n, m, s in zip(cols["num"], scaler.mean_, scaler.scale_)]
    categorical = []
    for i, (name, cats) in enumerate(zip(cols["cat"], enc.categories_)):
        drop = enc.drop_idx_[i] if enc.drop_idx_ is not None else None
        categorical.append({"name": name, "categories": [str(c) for c in cats],
                            "drop": None if drop is None else int(drop)})
    feature_names = [str(n) for n in pre.get_feature_names_out()]
    coef = [float(w) for w in lr.coef_[0]]
    sources = _source_columns(np.array(feature_names))

    direct = {f: False for f in (*FEATURE_COLUMNS, *ENGINEERED_SOURCES)}
    for src, w in zip(sources, coef):
        direct[src] = direct[src] or w != 0.0
    via: dict[str, list[str]] = {f: [] for f in FEATURE_COLUMNS}
    for eng, srcs in ENGINEERED_SOURCES.items():
        if eng in fb.engineered and direct[eng]:
            for s in srcs:
                via[s].append(eng)
    field_use = {f: {"direct_weight": direct[f], "via_engineered": via[f]} for f in FEATURE_COLUMNS}

    return {
        "export_schema": 1,
        "model": {
            "version": model.model_version,
            "name": model.model_name,
            "description": "Logistic regression with L1 (lasso) penalty",
            "C": float(lr.C),
            "frozen_at_utc": meta["frozen_at_utc"],
            "scikit_learn": meta["environment"]["scikit-learn"],
            "artifact_sha256": meta["artifacts_sha256"]["churn_model.joblib"],
            "data_sha256": meta["data"]["sha256"],
            "threshold": model.threshold,
            "threshold_policy": meta["threshold_policy"],
            "ranking_policy": meta["ranking_policy"],
            "non_zero_weights": int(sum(w != 0.0 for w in coef)),
            "n_inputs": len(coef),
        },
        "input": {
            "id_column": ID_COL,
            "target_column": TARGET_COL,
            "feature_columns": list(FEATURE_COLUMNS),
            "numeric_columns": list(NUMERIC_COLUMNS),
            "categorical_levels": {k: list(v) for k, v in CATEGORICAL_LEVELS.items()},
            "internet_addons": list(INTERNET_ADDONS),
        },
        "features": {
            "engineered": list(fb.engineered),
            # pd.cut(tenure, bins, right=True): (-1, 12] -> "0-12", ..., (48, inf) -> "49+".
            "tenure_bins": [None if np.isinf(b) else b for b in TENURE_BINS],
            "tenure_labels": list(TENURE_LABELS),
        },
        "preprocess": {"numeric": numeric, "categorical": categorical},
        "feature_names": feature_names,
        "feature_source": sources,
        "coef": coef,
        "intercept": float(lr.intercept_[0]),
        "explanation_background": [float(v) for v in model.background],
        "explanation_groups": {g: list(f) for g, f in EXPLANATION_GROUPS.items()},
        "field_use": field_use,
    }


def _replay(spec: dict[str, Any], clean: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Score with the exported numbers only (an independent re-implementation of the export)."""
    eng = spec["features"]["engineered"]
    tenure = clean["tenure"].to_numpy(float)
    derived = {
        "avg_monthly_charge": np.where(tenure > 0, clean["TotalCharges"].to_numpy() / np.maximum(tenure, 1),
                                       clean["MonthlyCharges"].to_numpy()),
        "tenure_group": np.select([tenure <= 12, tenure <= 24, tenure <= 48], TENURE_LABELS[:3],
                                  TENURE_LABELS[3]),
    }
    blocks = []
    for n in spec["preprocess"]["numeric"]:
        x = derived[n["name"]] if n["name"] in eng else clean[n["name"]].to_numpy(float)
        blocks.append(((x - n["mean"]) / n["scale"])[:, None])
    for c in spec["preprocess"]["categorical"]:
        x = derived[c["name"]] if c["name"] in eng else clean[c["name"]].to_numpy()
        onehot = np.stack([(x == level).astype(float) for level in c["categories"]], axis=1)
        if c["drop"] is not None:
            onehot = np.delete(onehot, c["drop"], axis=1)
        blocks.append(onehot)
    X = np.hstack(blocks)
    z = X @ np.array(spec["coef"]) + spec["intercept"]
    return X, 1 / (1 + np.exp(-z))


# ---- dashboard data --------------------------------------------------------------------------
def _rates(df: pd.DataFrame, col: str, order: list[str]) -> list[dict[str, Any]]:
    g = df.groupby(col, observed=True)[TARGET_COL].agg(["size", "sum"])
    return [{"level": lvl, "n": int(g.loc[lvl, "size"]), "churners": int(g.loc[lvl, "sum"]),
             "rate": float(g.loc[lvl, "sum"] / g.loc[lvl, "size"])} for lvl in order]


def group_contributions(model: ChurnModel, spec: dict[str, Any], clean: pd.DataFrame) -> np.ndarray:
    """Exact grouped log-odds contributions, as in ChurnModel.explain but unrounded."""
    X = np.asarray(model.pipeline[:-1].transform(clean), dtype=float)
    contrib = (X - np.array(spec["explanation_background"])) * np.array(spec["coef"])
    groups = list(EXPLANATION_GROUPS)
    field_group = {f: g for g, fs in EXPLANATION_GROUPS.items() for f in fs}
    member = np.array([[field_group[s] == g for g in groups] for s in spec["feature_source"]], float)
    return contrib @ member  # (n, n_groups) in EXPLANATION_GROUPS order


def build_dashboard_json(model: ChurnModel, meta: dict[str, Any], spec: dict[str, Any],
                         full: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    r = json.loads(TEST_EVAL_PATH.read_text(encoding="utf-8"))
    if r["model_version"] != model.model_version or r["artifacts_sha256"] != meta["artifacts_sha256"]:
        raise RuntimeError("reports/test_evaluation.json is not for the frozen model; "
                           "run python -m src.evaluate_test first")
    full = full.assign(tenure_group=FeatureBuilder(add_engineered=True, engineered=["tenure_group"])
                       .transform(full)["tenure_group"])
    contrib = group_contributions(model, spec, test)
    keep = ("n", "n_churn", "threshold", "n_flagged", "precision", "recall", "f1", "roc_auc",
            "average_precision", "brier", "top_k", "top_recall", "top_precision", "confusion_matrix")
    pick = lambda d: {k: d[k] for k in keep}  # noqa: E731
    oof = meta["cv_summary"][model.model_name]["oof"]
    weights = sorted(
        ({"feature": n, "source": s, "weight": w}
         for n, s, w in zip(spec["feature_names"], spec["feature_source"], spec["coef"]) if w != 0),
        key=lambda d: -abs(d["weight"]))
    return {
        "export_schema": 1,
        "model_version": model.model_version,
        "sources": {
            "data_file": f"data/raw/{config.RAW_DATA_PATH.name}",
            "data_sha256": meta["data"]["sha256"],
            "model_metadata": "models/model_metadata.json",
            "model_artifact_sha256": meta["artifacts_sha256"]["churn_model.joblib"],
            "test_evaluation": "reports/test_evaluation.json",
            "test_evaluation_sha256": file_sha256(TEST_EVAL_PATH),
            "test_evaluated_at_utc": r["evaluated_at_utc"],
            "frozen_at_utc": meta["frozen_at_utc"],
            "generated_by": "python -m src.export_web",
        },
        "observed": {
            "description": "Historical churn labels in the full sample dataset (all customers). "
                           "These are observed outcomes, not model predictions.",
            "n": int(len(full)),
            "churners": int(full[TARGET_COL].sum()),
            "rate": float(full[TARGET_COL].mean()),
            "by": {
                "Contract": _rates(full, "Contract", list(CATEGORICAL_LEVELS["Contract"])),
                "InternetService": _rates(full, "InternetService", ["Fiber optic", "DSL", "No"]),
                "tenure_group": _rates(full, "tenure_group", list(TENURE_LABELS)),
                "PaymentMethod": _rates(full, "PaymentMethod",
                                        list(CATEGORICAL_LEVELS["PaymentMethod"])),
            },
        },
        "split": {k: meta["split"][k] for k in ("seed", "test_size", "train_rows", "test_rows")},
        "cv": {"description": "Pooled 5-fold out-of-fold scores on the training split",
               "metrics": pick(oof), "calibration": meta["oof_calibration"]},
        "test": {
            "description": "Held-out 20% test split, evaluated with the frozen model and threshold",
            "selected": pick(r["selected"]),
            "baseline_3feature": pick(r["baseline_3feature"]),
            "majority_baseline": pick(r["majority_baseline"]),
            "acceptance_criteria": r["acceptance_criteria"],
            "all_criteria_met": r["all_criteria_met"],
            "bootstrap_95ci": r["bootstrap_95ci"],
            "calibration": r["calibration"],
            "test_set_use": r["test_set_use"],
        },
        "drivers": {
            "description": "Mean absolute grouped log-odds contribution over the held-out test "
                           "customers (how much each group moves scores away from the average "
                           "training profile). Model behaviour, not causes.",
            "n": int(len(test)),
            "groups": [{"group": g, "mean_abs_log_odds": float(np.abs(contrib[:, i]).mean())}
                       for i, g in enumerate(EXPLANATION_GROUPS)],
        },
        "weights": weights,
    }


# ---- parity fixtures -------------------------------------------------------------------------
_NUMERIC_EDGE = ["1e3", "+5", ".5", "5.", "00012", "1E-2", "-0", "1.5e+3", "+.5", "1.e5",
                 "1_000", "0x10", "inf", "-inf", "Infinity", "INF", "nan", "NaN", "1,000",
                 "١٢", "−5", "1e400", "--5", "5e", "1.2.3", "true", "5d", ".",
                 "1e", "e5", "５", "", " ", "3.7", "-1", "2.5", "0", "1", "2"]
_SPACES = [" ", "\t", "\x1c", "\x1f", "\x85", " ", "　", "﻿", "​"]


def _validation_cases(model: ChurnModel, raw: pd.DataFrame) -> list[dict[str, Any]]:
    base = raw.drop(columns=[TARGET_COL]).iloc[0].to_dict()
    dsl = raw[raw["InternetService"] == "DSL"].drop(columns=[TARGET_COL]).iloc[1].to_dict()
    if dsl[ID_COL] == base[ID_COL]:
        raise RuntimeError("validation fixtures need two different customers")
    new = raw[raw["tenure"] == "0"].drop(columns=[TARGET_COL]).iloc[0].to_dict()
    cases: list[tuple[str, list[dict[str, str]]]] = []
    for col in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
        for v in _NUMERIC_EDGE:
            cases.append((f"{col}={v!r}", [{**base, col: v}]))
    for col in ("Contract", "gender", "PaymentMethod", ID_COL):
        for sp in _SPACES:
            cases.append((f"{col} padded {sp!r}", [{**base, col: f"{sp}{base[col]}{sp}"}]))
    cases += [
        ("valid", [base]), ("valid new customer blank total", [new]),
        ("new customer total 0", [{**new, "TotalCharges": "0"}]),
        ("blank total with tenure 5", [{**base, "tenure": "5", "TotalCharges": " "}]),
        ("blank total with bad tenure", [{**base, "tenure": "x", "TotalCharges": ""}]),
        ("all blank", [{k: "" for k in base}]),
        ("bad category", [{**base, "Contract": "Monthly"}]),
        ("case differs", [{**base, "Contract": "month-to-month"}]),
        ("dsl with no internet addon", [{**dsl, "OnlineSecurity": "No internet service"}]),
        ("no internet with addon yes",
         [{**base, "InternetService": "No", "OnlineBackup": "Yes",
           **{c: "No internet service" for c in INTERNET_ADDONS if c != "OnlineBackup"}}]),
        ("phone no but lines yes", [{**base, "PhoneService": "No", "MultipleLines": "Yes"}]),
        ("phone yes but no phone service",
         [{**base, "PhoneService": "Yes", "MultipleLines": "No phone service"}]),
        ("invalid phone value", [{**base, "PhoneService": "Maybe"}]),
        ("duplicate ids", [base, {**dsl, ID_COL: base[ID_COL]}]),
        ("three way duplicates", [base, base, {**dsl, ID_COL: base[ID_COL]}, dsl, dsl]),
        ("empty id", [{**base, ID_COL: "  "}]),
        ("churn yes", [{**base, TARGET_COL: "Yes"}]),
        ("churn invalid", [{**base, TARGET_COL: "maybe"}]),
        ("churn blank", [{**base, TARGET_COL: ""}]),
        ("many issues", [{**base, "Contract": "x", "tenure": "-3", "MonthlyCharges": "0",
                          "gender": "y", "SeniorCitizen": "5", "TotalCharges": "abc"},
                         {**dsl, "PhoneService": "No", "StreamingTV": "No internet service"}]),
        ("missing column", [{k: v for k, v in base.items() if k != "tenure"}]),
        ("missing columns", [{k: v for k, v in base.items() if k not in ("tenure", "Contract")}]),
        ("extra column ignored", [{**base, "Notes": "anything"}]),
    ]
    out = []
    for name, records in cases:
        df = pd.DataFrame(records, dtype=str)
        entry: dict[str, Any] = {"name": name, "columns": list(df.columns),
                                 "rows": df.to_numpy().tolist()}
        try:
            scored = model.score(df).set_index(ID_COL)
            entry["issues"] = None
            entry["churn_risk"] = {k: float(v) for k, v in scored["churn_risk"].items()}
        except InputValidationError as err:
            entry["issues"] = err.issues
        out.append(entry)
    if len(out) == 0 or not any(c["issues"] is None for c in out):
        raise RuntimeError("validation cases must include valid records")
    return out


_CSV_TEXTS = {
    "quoted comma and quote": 'a,b,c\n"x, y","say ""hi""",3\n',
    "crlf and no final newline": "a,b\r\n1,2\r\n3,4",
    "blank lines skipped": "a,b\n\n1,2\n\n\n3,4\n",
    "utf8 bom": "﻿a,b\n1,2\n",
    "empty fields": "a,b,c\n,,\n1,,3\n",
    "spaces kept": "a,b\n  x , y \n",
    "quoted newline": 'a,b\n"line1\nline2",2\n',
    "only header": "a,b\n",
    "unicode": "a,b\nCafé,日本\n",
}


def _csv_cases() -> list[dict[str, Any]]:
    out = []
    for name, text in _CSV_TEXTS.items():
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        out.append({"name": name, "text": text, "columns": list(df.columns),
                    "rows": df.to_numpy().tolist()})
    return out


WHAT_IF_FIELDS = ("Contract", "PaymentMethod")


def build_fixtures(model: ChurnModel, spec: dict[str, Any], raw: pd.DataFrame,
                   test_ids: list[str]) -> dict[str, Any]:
    scored = model.score(raw).set_index(ID_COL)
    clean = validate_and_clean(raw)
    X = np.asarray(model.pipeline[:-1].transform(clean), dtype=float)
    test_mask = clean[ID_COL].isin(test_ids).to_numpy()
    contrib = group_contributions(model, spec, clean[test_mask])
    bg_logit = float(spec["intercept"] + np.dot(spec["explanation_background"], spec["coef"]))
    # "What would lower the score" in the browser re-scores a record with one field changed:
    # the pipeline's risk for every test customer under each Contract and PaymentMethod level.
    test_clean = clean[test_mask].reset_index(drop=True)
    what_if: dict[str, dict[str, list[float]]] = {}
    for field in WHAT_IF_FIELDS:
        what_if[field] = {}
        for level in spec["input"]["categorical_levels"][field]:
            changed = test_clean.assign(**{field: level})
            what_if[field][level] = [float(v) for v in model.predict_risk(changed)]
    return {
        "source_csv": f"data/raw/{config.RAW_DATA_PATH.name}",
        "source_sha256": file_sha256(config.RAW_DATA_PATH),
        "model_version": model.model_version,
        "threshold": model.threshold,
        "atol": PARITY_ATOL,
        "scores": {cid: [float(r.churn_risk), bool(r.flagged), int(r.risk_rank), int(r.priority_rank),
                         float(r.priority_indicator)]
                   for cid, r in scored.iterrows()},
        "score_fields": ["churn_risk", "flagged", "risk_rank", "priority_rank", "priority_indicator"],
        "transformed_first_rows": {"ids": clean[ID_COL].head(25).tolist(), "X": X[:25].tolist()},
        "average_profile_risk": float(1 / (1 + np.exp(-bg_logit))),
        "explanation_groups": list(EXPLANATION_GROUPS),
        "explanations": {cid: c.tolist() for cid, c in zip(clean.loc[test_mask, ID_COL], contrib)},
        "what_if_ids": test_clean[ID_COL].tolist(),
        "what_if": what_if,
    }


# ---- main ------------------------------------------------------------------------------------
def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def build_all() -> dict[Path, str]:
    """Return {path: file text} for every export file, after all consistency checks."""
    meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    verify_frozen_state(meta)
    model = ChurnModel.load()
    spec = build_model_json(model, meta)

    raw = load_raw()
    clean = validate_and_clean(raw)
    X, risk = _replay(spec, clean)
    X_ref = np.asarray(model.pipeline[:-1].transform(clean), dtype=float)
    if X.shape != X_ref.shape or not np.allclose(X, X_ref, rtol=0, atol=PARITY_ATOL):
        raise RuntimeError("exported preprocessing does not reproduce the pipeline")
    if not np.allclose(risk, model.predict_risk(clean), rtol=0, atol=PARITY_ATOL):
        raise RuntimeError("exported weights do not reproduce the pipeline's probabilities")

    full = validate_and_clean(raw, require_target=True)
    _, test = load_split()
    test_ids = test[ID_COL].tolist()
    sample = raw[raw[ID_COL].isin(test_ids)].drop(columns=[TARGET_COL])  # source order
    sample_csv = sample.to_csv(index=False, lineterminator="\n")
    template_csv = ",".join([ID_COL, *FEATURE_COLUMNS]) + "\n"

    return {
        WEB_DATA_DIR / "model.json": _dump(spec),
        WEB_DATA_DIR / "dashboard.json": _dump(build_dashboard_json(model, meta, spec, full, test)),
        WEB_DATA_DIR / "sample_customers.csv": sample_csv,
        WEB_DATA_DIR / "customer_template.csv": template_csv,
        FIXTURES_DIR / "expected_scores.json": _dump(build_fixtures(model, spec, raw, test_ids)),
        FIXTURES_DIR / "validation_cases.json": _dump(_validation_cases(model, raw)),
        FIXTURES_DIR / "csv_cases.json": _dump(_csv_cases()),
    }


def main() -> None:
    files = build_all()
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(config.PROJECT_ROOT).as_posix()} ({len(text.encode()):,} bytes)")


if __name__ == "__main__":
    main()
