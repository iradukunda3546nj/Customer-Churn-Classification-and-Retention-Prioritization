"""Metrics, ranking, threshold selection and calibration, defined once and reused everywhere.

Conventions (used identically in CV, the test evaluation and inference):
* A customer is flagged as predicted churn when score >= threshold.
* Ranking: score descending; ties broken by customerID ascending (deterministic and unrelated
  to the outcome). The "top 20%" is the first ceil(0.20 * n) customers in that order.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config


def rank_order(scores: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Indices that sort customers by score (desc), then customerID (asc)."""
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(ids).astype(str)
    return np.lexsort((ids, -scores))


def top_k_count(n: int, fraction: float = config.TOP_FRACTION) -> int:
    return int(math.ceil(fraction * n))


def top_fraction_metrics(
    y: np.ndarray, scores: np.ndarray, ids: np.ndarray, fraction: float = config.TOP_FRACTION
) -> dict[str, float]:
    """Recall and precision when contacting only the highest-ranked `fraction` of customers."""
    y = np.asarray(y)
    order = rank_order(scores, ids)
    k = top_k_count(len(y), fraction)
    hits = y[order[:k]].sum()
    return {
        "top_k": k,
        "top_recall": float(hits / y.sum()) if y.sum() else float("nan"),
        "top_precision": float(hits / k),
    }


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold maximising churn F1 when flagging score >= threshold.

    Candidates are the distinct observed scores. Ties in F1 go to the higher threshold
    (fewer customers flagged). Returns (threshold, f1).
    """
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    s_sorted, y_sorted = scores[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # Positions where the score changes: flagging everything with score >= s_sorted[i].
    last_of_group = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp, fp, thr = tp[last_of_group], fp[last_of_group], s_sorted[last_of_group]
    fn = y.sum() - tp
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float),
                   where=(2 * tp + fp + fn) > 0)
    best = int(np.argmax(f1))  # first max = highest threshold among ties
    return float(thr[best]), float(f1[best])


def classification_metrics(
    y: np.ndarray, scores: np.ndarray, ids: np.ndarray, threshold: float
) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    constant = np.unique(scores).size == 1
    return {
        "n": int(len(y)),
        "n_churn": int(y.sum()),
        "threshold": float(threshold),
        "n_flagged": int(pred.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_auc": 0.5 if constant else float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, np.clip(scores, 0, 1))),
        **top_fraction_metrics(y, scores, ids),
    }


def threshold_free_metrics(y: np.ndarray, scores: np.ndarray, ids: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "top_recall": top_fraction_metrics(y, scores, ids)["top_recall"],
    }


def calibration_table(y: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted risk vs observed churn rate in equal-count score bins."""
    frame = pd.DataFrame({"y": np.asarray(y), "score": np.asarray(scores, dtype=float)})
    frame["bin"] = pd.qcut(frame["score"].rank(method="first"), n_bins, labels=False)
    table = frame.groupby("bin").agg(
        n=("y", "size"), mean_predicted=("score", "mean"), observed_rate=("y", "mean")
    )
    table["gap"] = table["observed_rate"] - table["mean_predicted"]
    return table.reset_index(drop=True)


def expected_calibration_error(y: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> float:
    table = calibration_table(y, scores, n_bins)
    return float((table["gap"].abs() * table["n"]).sum() / table["n"].sum())
