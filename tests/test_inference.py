"""Saved-model loading, scoring consistency, ranking/selection and explanations."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest
import sklearn

from src import config
from src.data import ID_COL, TARGET_COL, InputValidationError, file_sha256, load_raw, load_split
from src.inference import ChurnModel, select_for_outreach


@pytest.fixture(scope="module")
def model() -> ChurnModel:
    return ChurnModel.load()


@pytest.fixture(scope="module")
def raw_train() -> pd.DataFrame:
    """Raw (text) records for 300 training customers, with Churn removed as in production."""
    train, _ = load_split()
    raw = load_raw().set_index(ID_COL)
    return raw.loc[train[ID_COL].head(300)].reset_index().drop(columns=[TARGET_COL])


def test_artifacts_match_frozen_fingerprints():
    meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    for name, digest in meta["artifacts_sha256"].items():
        assert file_sha256(config.MODELS_DIR / name) == digest


def test_model_loads_with_metadata(model):
    assert model.model_name == model.metadata["selected_model"]
    assert model.threshold == pytest.approx(model.metadata["threshold"])
    assert 0 < model.threshold < 1


def test_version_mismatch_is_refused(monkeypatch):
    monkeypatch.setattr(sklearn, "__version__", "0.0.0")
    with pytest.raises(RuntimeError, match="scikit-learn"):
        ChurnModel.load()


def test_score_matches_pipeline_directly(model, raw_train):
    from src.data import validate_and_clean
    scored = model.score(raw_train).set_index(ID_COL)
    direct = model.pipeline.predict_proba(validate_and_clean(raw_train))[:, 1]
    np.testing.assert_allclose(scored.loc[raw_train[ID_COL], "churn_risk"], direct, rtol=0, atol=1e-12)


def test_single_and_batch_predictions_agree(model, raw_train):
    batch = model.score(raw_train).set_index(ID_COL)["churn_risk"]
    for i in (0, 57, 299):
        single = model.score(raw_train.iloc[[i]])
        assert single.loc[0, "churn_risk"] == pytest.approx(batch[raw_train.loc[i, ID_COL]], abs=1e-12)


def test_order_ids_and_target_do_not_change_risk(model, raw_train):
    base = model.score(raw_train).set_index(ID_COL)["churn_risk"]
    shuffled = raw_train.sample(frac=1, random_state=1)
    np.testing.assert_allclose(model.score(shuffled).set_index(ID_COL).loc[base.index, "churn_risk"],
                               base, atol=1e-12)
    renamed = raw_train.assign(**{ID_COL: [f"X{i}" for i in range(len(raw_train))]})
    np.testing.assert_allclose(np.sort(model.score(renamed)["churn_risk"]), np.sort(base), atol=1e-12)
    with_target = raw_train.assign(**{TARGET_COL: "Yes"})
    scored = model.score(with_target)
    assert (scored["observed_churn"] == 1).all()
    np.testing.assert_allclose(scored.set_index(ID_COL).loc[base.index, "churn_risk"], base, atol=1e-12)


def test_ranking_flags_and_priority(model, raw_train):
    s = model.score(raw_train)
    assert sorted(s["risk_rank"]) == list(range(1, len(s) + 1))
    assert sorted(s["priority_rank"]) == list(range(1, len(s) + 1))
    assert s["churn_risk"].is_monotonic_decreasing
    assert (s["flagged"] == (s["churn_risk"] >= model.threshold)).all()
    np.testing.assert_allclose(s["priority_indicator"], s["churn_risk"] * s["MonthlyCharges"])
    assert "observed_churn" not in s.columns


def test_tied_scores_ranked_by_customer_id(model, raw_train):
    twins = pd.concat([raw_train.iloc[[0]]] * 3, ignore_index=True)
    twins[ID_COL] = ["C-3", "C-1", "C-2"]
    s = model.score(twins)
    assert list(s[ID_COL]) == ["C-1", "C-2", "C-3"]
    assert list(s["risk_rank"]) == [1, 2, 3]


def test_select_for_outreach_capacity(model, raw_train):
    s = model.score(raw_train)
    top = select_for_outreach(s, 25, "risk")
    assert len(top) == 25 and top["churn_risk"].min() >= s["churn_risk"].nlargest(25).min()
    by_priority = select_for_outreach(s, 25, "priority")
    assert list(by_priority["priority_rank"]) == list(range(1, 26))
    assert len(select_for_outreach(s, 10_000)) == len(s)
    for bad in (0, -3, 2.5):
        with pytest.raises(ValueError):
            select_for_outreach(s, bad)
    with pytest.raises(ValueError):
        select_for_outreach(s, 5, "revenue")


def test_invalid_input_raises_validation_error(model, raw_train):
    bad = raw_train.head(2).copy()
    bad.loc[bad.index[0], "PaymentMethod"] = "Bitcoin"
    with pytest.raises(InputValidationError, match="PaymentMethod"):
        model.score(bad)
    with pytest.raises(InputValidationError, match="missing required column"):
        model.score(raw_train.drop(columns=["tenure"]))


def test_explanation_groups_cover_every_model_input(model):
    from src.inference import _FIELD_TO_GROUP, _source_columns
    names = model.pipeline.named_steps["preprocess"].get_feature_names_out()
    assert all(f in _FIELD_TO_GROUP for f in _source_columns(names))


def test_explanations_are_exact_for_linear_model(model, raw_train):
    assert model.background is not None
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    for rec in model.explain(raw_train.head(20)):
        total = sum(c["log_odds_contribution"] for c in rec["contributions"])
        # Group totals rounded to 4 dp, so allow a small tolerance.
        assert total == pytest.approx(logit(rec["churn_risk"]) - logit(rec["average_profile_risk"]),
                                      abs=1e-3)
        groups = [c["group"] for c in rec["contributions"]]
        assert len(groups) == 5 == len(set(groups))
        assert all(ID_COL not in c["inputs"] for c in rec["contributions"])
    short = model.explain(raw_train.head(1), top_n=3)[0]["contributions"]
    mags = [abs(c["log_odds_contribution"]) for c in short]
    assert len(short) == 3 and mags == sorted(mags, reverse=True)


def test_end_to_end_csv_roundtrip(model, raw_train):
    """CSV text in -> validate -> score -> capacity selection -> CSV text out."""
    upload = io.StringIO(raw_train.head(50).to_csv(index=False))
    records = pd.read_csv(upload, dtype=str, keep_default_na=False)
    selected = select_for_outreach(model.score(records), capacity=10, rank_by="priority")
    text = selected.to_csv(index=False)
    back = pd.read_csv(io.StringIO(text))
    assert len(back) == 10 and {"churn_risk", "priority_indicator", "risk_rank"} <= set(back.columns)


def test_encoding_never_imposes_order_on_categories(model):
    """Every categorical field is one-hot encoded (one column per level, or one 0/1 column for
    a yes/no field); only genuinely numeric quantities are scaled as numbers."""
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from src.data import CATEGORICAL_LEVELS
    pre = model.pipeline.named_steps["preprocess"]
    by_name = {name: (trans, list(cols)) for name, trans, cols in pre.transformers_}
    scaler, numeric = by_name["num"]
    encoder, categorical = by_name["cat"]
    assert isinstance(scaler, StandardScaler) and isinstance(encoder, OneHotEncoder)
    assert set(numeric) == {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
                            "avg_monthly_charge"}
    assert set(categorical) == set(CATEGORICAL_LEVELS) | {"tenure_group"}
    for col, levels in zip(categorical, encoder.categories_):
        expected = CATEGORICAL_LEVELS.get(col, ("0-12", "13-24", "25-48", "49+"))
        assert set(levels) == set(expected), col
        n_cols = sum(1 for n in pre.get_feature_names_out() if n.startswith(f"cat__{col}_"))
        assert n_cols == (1 if len(levels) == 2 else len(levels)), col
