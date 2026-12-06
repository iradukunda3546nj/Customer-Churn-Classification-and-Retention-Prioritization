"""Loading, schema validation, cleaning and the train/test split.

`validate_and_clean` is the single entry point that turns raw customer records (training CSV,
an uploaded batch, or one API record) into the typed frame the model pipeline expects. Training
and inference both call it, so cleaning rules cannot drift between the two.

Error messages name the row and column, never the full customer record.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

ID_COL = "customerID"
TARGET_COL = "Churn"

YES_NO = ("No", "Yes")
INTERNET_ADDONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

# Allowed category levels, exactly as they appear in the source data.
CATEGORICAL_LEVELS: dict[str, tuple[str, ...]] = {
    "gender": ("Female", "Male"),
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ("No", "Yes", "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **{c: ("No", "Yes", "No internet service") for c in INTERNET_ADDONS},
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": (
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ),
}
NUMERIC_COLUMNS = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")

# Raw predictor columns in source order (customerID and Churn excluded).
FEATURE_COLUMNS: tuple[str, ...] = (
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", *INTERNET_ADDONS, "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
)


class InputValidationError(ValueError):
    """Raised when customer records do not satisfy the input schema.

    `issues` holds one human-readable message per problem so callers (e.g. the API) can
    return all problems at once instead of failing on the first.
    """

    def __init__(self, issues: list[str]):
        self.issues = issues
        preview = "; ".join(issues[:10])
        more = f" (+{len(issues) - 10} more)" if len(issues) > 10 else ""
        super().__init__(f"{len(issues)} input problem(s): {preview}{more}")


def file_sha256(path: Path) -> str:
    """Fingerprint a file so results can be tied to the exact data/model bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the CSV as text so that blanks and odd values are seen, not silently coerced."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _row_label(idx: object) -> str:
    return f"row {idx}"


def _parse_numeric(series: pd.Series, col: str, issues: list[str]) -> pd.Series:
    as_text = series.astype(str).str.strip()
    parsed = pd.to_numeric(as_text.where(as_text != ""), errors="coerce")
    # pandas reads 'inf', 'Infinity' and overflowing values such as '1e400' as +/-inf: reject them.
    bad = (parsed.isna() & (as_text != "")) | np.isinf(parsed)
    for idx in series.index[bad]:
        issues.append(f"{_row_label(idx)}: '{col}' must be numeric")
    return parsed.where(~np.isinf(parsed))


def validate_and_clean(df: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """Validate raw records and return a typed, cleaned copy.

    Cleaning rules (documented in reports/decisions.md):
    * Whitespace is stripped from text fields.
    * A blank TotalCharges is accepted only when tenure == 0 and is set to 0.0
      (new customer, not yet billed). A blank with tenure > 0 is an error.
    * Category levels must match the training data exactly (no silent re-mapping).
    * Service fields must agree with PhoneService / InternetService
      (e.g. 'No internet service' only when InternetService == 'No').
    * Churn (if present / required) is encoded Yes=1, No=0.

    Extra columns are dropped. customerID is kept as an identifier, never as a predictor.
    """
    issues: list[str] = []
    required = [ID_COL, *FEATURE_COLUMNS] + ([TARGET_COL] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise InputValidationError([f"missing required column(s): {', '.join(missing)}"])
    if len(df) == 0:
        raise InputValidationError(["no customer records supplied"])

    keep = [ID_COL, *FEATURE_COLUMNS]
    if TARGET_COL in df.columns:
        keep.append(TARGET_COL)
    out = df[keep].copy()

    # Identifier: non-empty and unique within this batch.
    ids = out[ID_COL].astype(str).str.strip()
    for idx in out.index[ids == ""]:
        issues.append(f"{_row_label(idx)}: '{ID_COL}' is empty")
    dup_ids = ids[(ids != "") & ids.duplicated(keep=False)]
    if len(dup_ids):
        issues.append(f"'{ID_COL}' must be unique; {dup_ids.nunique()} value(s) repeat")
    out[ID_COL] = ids

    # Categorical levels.
    for col, levels in CATEGORICAL_LEVELS.items():
        values = out[col].astype(str).str.strip()
        bad = ~values.isin(levels)
        for idx in out.index[bad]:
            issues.append(
                f"{_row_label(idx)}: '{col}' has invalid value '{values[idx]}'; "
                f"allowed: {list(levels)}"
            )
        out[col] = values

    # Numerics.
    senior = _parse_numeric(out["SeniorCitizen"], "SeniorCitizen", issues)
    for idx in out.index[senior.notna() & ~senior.isin([0, 1])]:
        issues.append(f"{_row_label(idx)}: 'SeniorCitizen' must be 0 or 1")
    tenure = _parse_numeric(out["tenure"], "tenure", issues)
    for idx in out.index[tenure.notna() & ((tenure < 0) | (tenure != np.floor(tenure)))]:
        issues.append(f"{_row_label(idx)}: 'tenure' must be a whole number of months >= 0")
    monthly = _parse_numeric(out["MonthlyCharges"], "MonthlyCharges", issues)
    for idx in out.index[monthly.notna() & (monthly <= 0)]:
        issues.append(f"{_row_label(idx)}: 'MonthlyCharges' must be > 0")
    total = _parse_numeric(out["TotalCharges"], "TotalCharges", issues)
    for idx in out.index[total.notna() & (total < 0)]:
        issues.append(f"{_row_label(idx)}: 'TotalCharges' must be >= 0")
    for col, parsed in (("SeniorCitizen", senior), ("tenure", tenure), ("MonthlyCharges", monthly)):
        for idx in out.index[parsed.isna() & (out[col].astype(str).str.strip() == "")]:
            issues.append(f"{_row_label(idx)}: '{col}' is missing")

    # Blank TotalCharges: valid only for brand-new customers (tenure 0) -> 0.0.
    total_blank = total.isna() & (out["TotalCharges"].astype(str).str.strip() == "")
    new_customer = tenure == 0
    for idx in out.index[total_blank & ~new_customer & tenure.notna()]:
        issues.append(f"{_row_label(idx)}: 'TotalCharges' may be blank only when tenure is 0")
    total = total.where(~(total_blank & new_customer), 0.0)

    # Logical consistency between service fields.
    no_phone = out["PhoneService"] == "No"
    for idx in out.index[no_phone != (out["MultipleLines"] == "No phone service")]:
        issues.append(
            f"{_row_label(idx)}: 'MultipleLines' must be 'No phone service' exactly when "
            "PhoneService is 'No'"
        )
    no_internet = out["InternetService"] == "No"
    for col in INTERNET_ADDONS:
        for idx in out.index[no_internet != (out[col] == "No internet service")]:
            issues.append(
                f"{_row_label(idx)}: '{col}' must be 'No internet service' exactly when "
                "InternetService is 'No'"
            )

    # Target.
    if TARGET_COL in out.columns:
        target = out[TARGET_COL].astype(str).str.strip()
        for idx in out.index[~target.isin(YES_NO)]:
            issues.append(f"{_row_label(idx)}: '{TARGET_COL}' must be 'Yes' or 'No'")
        out[TARGET_COL] = (target == "Yes").astype(int)

    if issues:
        raise InputValidationError(issues)

    out["SeniorCitizen"] = senior.astype(int)
    out["tenure"] = tenure.astype(int)
    out["MonthlyCharges"] = monthly.astype(float)
    out["TotalCharges"] = total.astype(float)
    return out


def load_clean(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    return validate_and_clean(load_raw(path), require_target=True)


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproducible stratified 80/20 split. customerIDs are unique (audited), so a row-level
    split cannot place the same customer in both sets."""
    if df[ID_COL].duplicated().any():
        raise ValueError("customerID must be unique before splitting")
    train, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[TARGET_COL],
        random_state=config.RANDOM_SEED,
    )
    return train.sort_index(), test.sort_index()


def save_test_ids(test: pd.DataFrame, path: Path = config.TEST_IDS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    test[[ID_COL]].sort_values(ID_COL).to_csv(path, index=False, lineterminator="\n")


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recreate the split and check it against the recorded test IDs (if recorded)."""
    train, test = split_train_test(load_clean())
    if config.TEST_IDS_PATH.exists():
        recorded = set(pd.read_csv(config.TEST_IDS_PATH, dtype=str)[ID_COL])
        if recorded != set(test[ID_COL]):
            raise RuntimeError(
                "Recreated test split does not match data/splits/test_ids.csv; "
                "data, seed or library behaviour changed."
            )
    return train, test
