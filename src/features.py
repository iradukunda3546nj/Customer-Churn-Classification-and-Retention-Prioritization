"""Stateless feature construction, packaged as a scikit-learn transformer.

It sits as the first step of every model pipeline, so the saved model applies exactly the same
feature logic at inference. Its options are pipeline hyperparameters and are chosen by
cross-validation, not by hand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import FEATURE_COLUMNS, INTERNET_ADDONS

SERVICE_FLAGS = ("PhoneService", "MultipleLines", *INTERNET_ADDONS)
TENURE_BINS = [-1, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49+"]
ENGINEERED_FEATURES = ("n_services", "tenure_group", "avg_monthly_charge", "charge_change")


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Select and derive predictor columns from a cleaned customer frame.

    Parameters
    ----------
    columns : list of raw predictor columns to keep (default: all 19).
    merge_no_service : map 'No internet service' / 'No phone service' to 'No'. Lossless here,
        because InternetService / PhoneService still carry that information.
    add_engineered : add engineered features (see `engineered`).
    engineered : which engineered features to add when add_engineered is True
        (default: all of ENGINEERED_FEATURES).
    drop_total_charges : drop TotalCharges (r = 0.9996 with tenure x MonthlyCharges).

    customerID and Churn are never passed through, whatever `columns` says.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        merge_no_service: bool = False,
        add_engineered: bool = False,
        drop_total_charges: bool = False,
        engineered: list[str] | tuple[str, ...] | None = None,
    ):
        self.columns = columns
        self.merge_no_service = merge_no_service
        self.add_engineered = add_engineered
        self.drop_total_charges = drop_total_charges
        self.engineered = engineered

    def fit(self, X: pd.DataFrame, y: object = None) -> "FeatureBuilder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.columns) if self.columns is not None else list(FEATURE_COLUMNS)
        unknown = [c for c in cols if c not in FEATURE_COLUMNS]
        if unknown:
            raise ValueError(f"not predictor columns: {unknown}")
        out = X[cols].copy()

        if self.add_engineered:
            wanted = (list(self.engineered) if self.engineered is not None
                      else list(ENGINEERED_FEATURES))
            bad = [f for f in wanted if f not in ENGINEERED_FEATURES]
            if bad:
                raise ValueError(f"unknown engineered features: {bad}")
            # Derived from the full record even when `columns` is a subset.
            avg = np.where(X["tenure"] > 0, X["TotalCharges"] / X["tenure"].clip(lower=1),
                           X["MonthlyCharges"])
            derived = {
                "n_services": lambda: sum((X[c] == "Yes").astype(int) for c in SERVICE_FLAGS)
                + (X["InternetService"] != "No").astype(int),
                "tenure_group": lambda: pd.cut(X["tenure"], bins=TENURE_BINS,
                                               labels=TENURE_LABELS).astype(str),
                "avg_monthly_charge": lambda: avg,
                "charge_change": lambda: X["MonthlyCharges"] - avg,
            }
            for name in ENGINEERED_FEATURES:  # fixed column order
                if name in wanted:
                    out[name] = derived[name]()

        if self.merge_no_service:
            for col in ("MultipleLines", *INTERNET_ADDONS):
                if col in out.columns:
                    out[col] = out[col].replace(
                        {"No internet service": "No", "No phone service": "No"}
                    )

        if self.drop_total_charges and "TotalCharges" in out.columns:
            out = out.drop(columns="TotalCharges")
        return out
