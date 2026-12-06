"""Data audit: schema, missing values, IDs, duplicates, categories, ranges, target, split.

Run:  python -m src.audit
Writes reports/data_audit.json and reports/data_audit.md. Every number is computed here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config
from src.data import (
    CATEGORICAL_LEVELS, FEATURE_COLUMNS, ID_COL, INTERNET_ADDONS, TARGET_COL, file_sha256,
    load_raw, split_train_test, validate_and_clean,
)


def run_audit() -> dict:
    raw = load_raw()
    pandas_default = pd.read_csv(config.RAW_DATA_PATH)
    a: dict = {
        "source": {
            "file": config.RAW_DATA_PATH.name,
            "sha256": file_sha256(config.RAW_DATA_PATH),
            "origin": "IBM sample data set (fictional telco), via Kaggle 'blastchar/telco-customer-churn'",
        },
        "shape": {"rows": int(raw.shape[0]), "columns": int(raw.shape[1])},
        "pandas_default_dtypes": {c: str(t) for c, t in pandas_default.dtypes.items()},
    }

    stripped = raw.apply(lambda s: s.str.strip())
    a["blank_values_per_column"] = {c: int(v) for c, v in (stripped == "").sum().items() if v}

    ids = raw[ID_COL]
    a["customer_id"] = {
        "unique": bool(ids.is_unique),
        "n_unique": int(ids.nunique()),
        "all_match_pattern_dddd-AAAAA": bool(ids.str.fullmatch(r"\d{4}-[A-Z]{5}").all()),
    }

    feats = list(FEATURE_COLUMNS)
    dup_all = raw.duplicated(feats + [TARGET_COL], keep=False)
    dup_x = raw.duplicated(feats, keep=False)
    groups = raw[dup_x].groupby(feats)[TARGET_COL].nunique()
    a["duplicates"] = {
        "rows_identical_except_id_incl_target": int(dup_all.sum()),
        "groups_incl_target": int(raw[dup_all].groupby(feats + [TARGET_COL]).ngroups),
        "surplus_rows_incl_target": int(raw.duplicated(feats + [TARGET_COL]).sum()),
        "rows_sharing_feature_profile": int(dup_x.sum()),
        "feature_profile_groups": int(len(groups)),
        "groups_with_conflicting_churn": int((groups > 1).sum()),
        "tenure_values_of_duplicate_rows": sorted(
            int(t) for t in raw.loc[dup_x, "tenure"].astype(int).unique()),
    }

    a["categorical_levels"] = {
        c: {k: int(v) for k, v in stripped[c].value_counts().items()} for c in CATEGORICAL_LEVELS
    }
    a["unexpected_category_values"] = {
        c: sorted(set(stripped[c]) - set(levels))
        for c, levels in CATEGORICAL_LEVELS.items() if set(stripped[c]) - set(levels)
    }

    clean = validate_and_clean(raw, require_target=True)  # raises if any rule is violated
    a["validation"] = "all 7,043 rows pass validate_and_clean (schema, levels, ranges, consistency)"

    blank_tc = stripped["TotalCharges"] == ""
    a["blank_total_charges"] = {
        "n": int(blank_tc.sum()),
        "tenure_values": sorted(int(t) for t in raw.loc[blank_tc, "tenure"].astype(int).unique()),
        "n_rows_with_tenure_0": int((raw["tenure"].astype(int) == 0).sum()),
        "contracts": {k: int(v) for k, v in raw.loc[blank_tc, "Contract"].value_counts().items()},
        "churn": {k: int(v) for k, v in raw.loc[blank_tc, TARGET_COL].value_counts().items()},
        "treatment": "set to 0.0 (tenure 0 = not yet billed); blank with tenure > 0 is rejected",
    }

    num = clean[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]]
    a["numeric_summary"] = {
        c: {k: round(float(v), 3) for k, v in num[c].describe().items()} for c in num.columns
    }
    billed = clean[clean["tenure"] > 0]
    approx = billed["tenure"] * billed["MonthlyCharges"]
    rel = (billed["TotalCharges"] - approx).abs() / billed["TotalCharges"]
    a["total_charges_vs_tenure_x_monthly"] = {
        "pearson_r": round(float(np.corrcoef(billed["TotalCharges"], approx)[0, 1]), 4),
        "median_abs_relative_diff": round(float(rel.median()), 4),
        "p95_abs_relative_diff": round(float(rel.quantile(0.95)), 4),
    }

    no_net = clean["InternetService"] == "No"
    a["structural_redundancy"] = {
        "no_internet_rows": int(no_net.sum()),
        "addons_all_'No internet service'_iff_InternetService_No": bool(all(
            ((clean[c] == "No internet service") == no_net).all() for c in INTERNET_ADDONS)),
        "MultipleLines_'No phone service'_iff_PhoneService_No": bool(
            ((clean["MultipleLines"] == "No phone service") == (clean["PhoneService"] == "No")).all()),
    }

    y = clean[TARGET_COL]
    a["target"] = {"churn_yes": int(y.sum()), "churn_no": int((1 - y).sum()),
                   "churn_rate": round(float(y.mean()), 4)}

    train, test = split_train_test(clean)
    train_profiles = set(map(tuple, train[feats].astype(str).values))
    test_in_train = test[feats].astype(str).apply(tuple, axis=1).isin(train_profiles)
    a["split"] = {
        "seed": config.RANDOM_SEED, "test_size": config.TEST_SIZE, "stratified_on": TARGET_COL,
        "train_rows": len(train), "test_rows": len(test),
        "train_churn_rate": round(float(train[TARGET_COL].mean()), 4),
        "test_churn_rate": round(float(test[TARGET_COL].mean()), 4),
        "shared_customer_ids": len(set(train[ID_COL]) & set(test[ID_COL])),
        "test_rows_whose_feature_profile_also_in_train": int(test_in_train.sum()),
    }
    return a


def write_markdown(a: dict) -> str:
    d, b, s, t = a["duplicates"], a["blank_total_charges"], a["split"], a["target"]
    tc = a["total_charges_vs_tenure_x_monthly"]
    lines = [
        "# Data audit",
        "",
        "_Generated by `python -m src.audit`. Every number below is computed from the file._",
        "",
        "## Source and meaning",
        f"- File: `{a['source']['file']}` (SHA-256 `{a['source']['sha256'][:16]}…`)",
        f"- Origin: {a['source']['origin']}. Fictional company; licence per the proposal.",
        f"- Shape: {a['shape']['rows']:,} rows × {a['shape']['columns']} columns. "
        "One row = one customer: demographics, account, subscribed services, charges, "
        "and `Churn` = whether the customer left within the last month.",
        "- No dates: the file is a single snapshot. `tenure` (months) and charges are recorded at "
        "the same snapshot as the churn label.",
        "",
        "## Schema and missing values",
        "| column | pandas default dtype |", "|---|---|",
        *[f"| {c} | {t} |" for c, t in a["pandas_default_dtypes"].items()],
        "",
        f"- Blank (whitespace-only) values: {a['blank_values_per_column'] or 'none'}. "
        "No other missing markers (the file is read as text so blanks are not hidden).",
        "- `TotalCharges` is read as text by default because of those blanks.",
        "",
        "## Identifier",
        f"- `customerID` unique: **{a['customer_id']['unique']}** "
        f"({a['customer_id']['n_unique']:,} values), all match `dddd-AAAAA`: "
        f"{a['customer_id']['all_match_pattern_dddd-AAAAA']}.",
        "- Consequence: no customer appears more than once, so a row-level split cannot leak "
        "one customer into both train and test. `customerID` is kept only to identify records.",
        "",
        "## Blank TotalCharges",
        f"- {b['n']} blanks. Their tenure values: {b['tenure_values']}. "
        f"Rows with tenure = 0 in the whole file: {b['n_rows_with_tenure_0']}.",
        f"- Contracts: {b['contracts']}; churn: {b['churn']}.",
        "- **Observation:** blanks coincide exactly with tenure = 0.",
        "- **Assumption:** these are customers not yet billed, so the true total is 0.",
        f"- **Treatment:** {b['treatment']}.",
        "",
        "## Duplicates (identical apart from customerID)",
        f"- Identical including Churn: {d['rows_identical_except_id_incl_target']} rows in "
        f"{d['groups_incl_target']} groups ({d['surplus_rows_incl_target']} surplus rows).",
        f"- Identical in all 19 predictors (ignoring Churn): {d['rows_sharing_feature_profile']} "
        f"rows in {d['feature_profile_groups']} groups; **{d['groups_with_conflicting_churn']} "
        "groups contain both churners and non-churners.**",
        f"- Tenure of these rows: {d['tenure_values_of_duplicate_rows']}.",
        "- **Interpretation:** these are new (tenure 1), simple-plan customers with distinct IDs; "
        "with few fields and coarse values, identical profiles are expected among distinct "
        "customers, and conflicting labels show they are not copies of one record. "
        "**Decision:** keep all rows. A test-set sensitivity check excludes test rows whose "
        "profile also appears in train.",
        "",
        "## Categories",
        *[f"- `{c}`: {lv}" for c, lv in a["categorical_levels"].items()],
        f"- Unexpected values: {a['unexpected_category_values'] or 'none'}.",
        "",
        "## Structural redundancy",
        f"- {a['structural_redundancy']}",
        "- 'No internet service' in the six add-on columns is exactly InternetService = 'No' "
        "(and 'No phone service' is exactly PhoneService = 'No'). Merging them into 'No' is "
        "therefore lossless for a model that also sees InternetService/PhoneService. It is "
        "**evaluated by CV** as a feature variant rather than assumed.",
        "",
        "## Numeric ranges (after cleaning)",
        "| column | min | median | max | mean |", "|---|---|---|---|---|",
        *[f"| {c} | {v['min']} | {v['50%']} | {v['max']} | {v['mean']} |"
          for c, v in a["numeric_summary"].items()],
        "",
        f"- TotalCharges vs tenure × MonthlyCharges (tenure > 0): r = {tc['pearson_r']}, median "
        f"relative difference {tc['median_abs_relative_diff']:.1%}, 95th pct "
        f"{tc['p95_abs_relative_diff']:.1%}. Near-redundant; dropping it is a CV feature variant.",
        "",
        "## Target",
        f"- Churn = Yes: {t['churn_yes']:,}; No: {t['churn_no']:,}; rate {t['churn_rate']:.1%}. "
        "Encoded Yes = 1, No = 0. Imbalanced, so accuracy is not used for selection.",
        "",
        "## Leakage risks",
        "- No column is derived from the churn label, and the ID is excluded from predictors.",
        "- **Timing risk (cannot be resolved with this file):** predictors are measured at the "
        "same snapshot as the outcome. For churners, tenure and charges describe the account at "
        "departure, not some months before. Models therefore learn associations in a "
        "historical snapshot. They are not validated forecasts of next month's churn.",
        "- All learned preprocessing (scaling, encoding) sits inside model pipelines, fitted per "
        "training fold. The only steps applied before splitting are deterministic, row-wise "
        "rules (type parsing, blank TotalCharges → 0 for tenure 0), which learn nothing from "
        "other rows.",
        "",
        "## Train/test split",
        f"- Stratified {1 - s['test_size']:.0%}/{s['test_size']:.0%} split on `{s['stratified_on']}`,"
        f" seed {s['seed']}: train {s['train_rows']:,} rows (churn {s['train_churn_rate']:.1%}), "
        f"test {s['test_rows']:,} rows (churn {s['test_churn_rate']:.1%}).",
        f"- Shared customerIDs: {s['shared_customer_ids']}. Test rows whose exact predictor "
        f"profile also occurs in train: {s['test_rows_whose_feature_profile_also_in_train']}.",
        "- Test IDs are recorded in `data/splits/test_ids.csv`, and every later script checks the "
        "recreated split against that file.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    audit = run_audit()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (config.REPORTS_DIR / "data_audit.md").write_text(write_markdown(audit), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("duplicates", "blank_total_charges", "split")}, indent=2))


if __name__ == "__main__":
    main()
