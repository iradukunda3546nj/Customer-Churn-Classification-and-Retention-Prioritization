"""Data validation, cleaning, feature construction and split integrity."""
from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.data import (
    FEATURE_COLUMNS, ID_COL, TARGET_COL, InputValidationError, load_raw, load_split,
    validate_and_clean,
)
from src.features import FeatureBuilder


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw()


@pytest.fixture(scope="module")
def clean(raw) -> pd.DataFrame:
    return validate_and_clean(raw, require_target=True)


def test_full_dataset_passes_validation(clean):
    assert len(clean) == 7043
    assert clean[ID_COL].is_unique


def test_target_encoding_yes1_no0(raw, clean):
    assert set(clean[TARGET_COL]) == {0, 1}
    assert (clean[TARGET_COL] == (raw[TARGET_COL] == "Yes").astype(int)).all()
    assert clean[TARGET_COL].sum() == 1869


def test_blank_total_charges_become_zero_only_for_tenure_zero(raw, clean):
    blank = raw["TotalCharges"].str.strip() == ""
    assert blank.sum() == 11
    assert (clean.loc[blank, "tenure"] == 0).all()
    assert (clean.loc[blank, "TotalCharges"] == 0.0).all()
    assert clean["TotalCharges"].notna().all()


def _one_valid_record(raw) -> pd.DataFrame:
    return raw.iloc[[0]].copy().reset_index(drop=True)


def test_blank_total_charges_with_positive_tenure_rejected(raw):
    rec = _one_valid_record(raw)
    rec.loc[0, "tenure"], rec.loc[0, "TotalCharges"] = "5", " "
    with pytest.raises(InputValidationError, match="may be blank only when tenure is 0"):
        validate_and_clean(rec)


@pytest.mark.parametrize("col,value,message", [
    ("Contract", "Monthly", "invalid value 'Monthly'"),
    ("tenure", "abc", "'tenure' must be numeric"),
    ("tenure", "-1", "whole number"),
    ("tenure", "2.5", "whole number"),
    ("MonthlyCharges", "0", "must be > 0"),
    ("SeniorCitizen", "2", "0 or 1"),
    ("TotalCharges", "-10", ">= 0"),
    ("customerID", " ", "is empty"),
    ("MonthlyCharges", "inf", "'MonthlyCharges' must be numeric"),
    ("tenure", "Infinity", "'tenure' must be numeric"),
    ("TotalCharges", "1e400", "'TotalCharges' must be numeric"),
])
def test_invalid_values_rejected_with_clear_message(raw, col, value, message):
    rec = _one_valid_record(raw)
    rec.loc[0, col] = value
    with pytest.raises(InputValidationError, match=message):
        validate_and_clean(rec)


def test_inconsistent_service_fields_rejected(raw):
    rec = raw[raw["InternetService"] == "DSL"].iloc[[0]].copy()
    rec["OnlineSecurity"] = "No internet service"
    with pytest.raises(InputValidationError, match="No internet service"):
        validate_and_clean(rec)


def test_missing_column_and_duplicate_ids_rejected(raw):
    with pytest.raises(InputValidationError, match="missing required column"):
        validate_and_clean(raw.drop(columns=["Contract"]).head(2))
    dup = raw.head(2).copy()
    dup[ID_COL] = "0000-AAAAA"
    with pytest.raises(InputValidationError, match="must be unique"):
        validate_and_clean(dup)


def test_all_issues_reported_together(raw):
    rec = raw.head(3).copy()
    rec.loc[rec.index[0], "Contract"] = "x"
    rec.loc[rec.index[1], "gender"] = "y"
    with pytest.raises(InputValidationError) as err:
        validate_and_clean(rec)
    assert len(err.value.issues) == 2


def test_whitespace_stripped_and_target_optional(raw):
    rec = _one_valid_record(raw).drop(columns=[TARGET_COL])
    rec.loc[0, "Contract"] = f"  {rec.loc[0, 'Contract']} "
    out = validate_and_clean(rec)
    assert TARGET_COL not in out.columns
    assert out.loc[0, "Contract"] in ("Month-to-month", "One year", "Two year")


def test_feature_builder_excludes_id_and_target(clean):
    for params in ({}, {"add_engineered": True}, {"merge_no_service": True},
                   {"drop_total_charges": True}):
        out = FeatureBuilder(**params).transform(clean)
        assert ID_COL not in out.columns and TARGET_COL not in out.columns
    with pytest.raises(ValueError):
        FeatureBuilder(columns=[ID_COL]).transform(clean)


def test_feature_builder_variants(clean):
    merged = FeatureBuilder(merge_no_service=True).transform(clean)
    assert not merged["OnlineSecurity"].isin(["No internet service"]).any()
    assert not merged["MultipleLines"].isin(["No phone service"]).any()
    assert "TotalCharges" not in FeatureBuilder(drop_total_charges=True).transform(clean)
    eng = FeatureBuilder(add_engineered=True).transform(clean)
    assert eng["n_services"].between(0, 9).all()
    assert set(eng["tenure_group"]) == {"0-12", "13-24", "25-48", "49+"}
    assert eng.loc[clean["tenure"] == 0, "charge_change"].eq(0).all()
    subset = FeatureBuilder(add_engineered=True,
                            engineered=["tenure_group", "avg_monthly_charge"]).transform(clean)
    assert "n_services" not in subset and "charge_change" not in subset
    assert list(subset.columns[-2:]) == ["tenure_group", "avg_monthly_charge"]
    with pytest.raises(ValueError, match="unknown engineered"):
        FeatureBuilder(add_engineered=True, engineered=["nope"]).transform(clean)
    base = FeatureBuilder(columns=config.BASELINE_FEATURES).transform(clean)
    assert list(base.columns) == config.BASELINE_FEATURES


def test_split_is_reproducible_stratified_and_disjoint():
    train, test = load_split()  # also checks against data/splits/test_ids.csv
    assert len(train) + len(test) == 7043
    assert len(test) == pytest.approx(0.2 * 7043, abs=1)
    assert not set(train[ID_COL]) & set(test[ID_COL])
    assert abs(train[TARGET_COL].mean() - test[TARGET_COL].mean()) < 0.005
    train2, test2 = load_split()
    assert list(test2[ID_COL]) == list(test[ID_COL])


def test_feature_columns_constant_has_19_predictors():
    assert len(FEATURE_COLUMNS) == 19
    assert ID_COL not in FEATURE_COLUMNS and TARGET_COL not in FEATURE_COLUMNS
