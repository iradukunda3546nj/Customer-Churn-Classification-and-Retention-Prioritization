"""Ranking, tie handling, threshold selection and metric definitions."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.evaluation import (
    best_f1_threshold, calibration_table, classification_metrics, rank_order, top_fraction_metrics,
    top_k_count,
)


def test_rank_order_score_desc_then_id_asc():
    scores = np.array([0.2, 0.9, 0.5, 0.9])
    ids = np.array(["D", "B", "C", "A"])
    assert list(ids[rank_order(scores, ids)]) == ["A", "B", "C", "D"]


def test_top_k_uses_ceiling():
    assert top_k_count(10) == 2
    assert top_k_count(11) == 3
    assert top_k_count(1409) == 282


def test_top_fraction_with_ties_is_deterministic():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    scores = np.full(10, 0.5)
    ids = np.array([f"{i:02d}" for i in range(10)])
    m = top_fraction_metrics(y, scores, ids)  # k=2 -> ids 00, 01 -> one hit of two churners
    assert m["top_k"] == 2 and m["top_recall"] == 0.5
    assert top_fraction_metrics(y, scores, ids[::-1].copy()) == top_fraction_metrics(
        y, scores, ids[::-1].copy())


def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(np.clip(y * 0.3 + rng.normal(0.35, 0.2, 300), 0, 1), 2)  # with ties
    thr, f1 = best_f1_threshold(y, s)
    brute = {t: f1_score(y, s >= t) for t in np.unique(s)}
    best_f1 = max(brute.values())
    assert f1 == pytest.approx(best_f1)
    assert thr == max(t for t, v in brute.items() if np.isclose(v, best_f1))
    assert f1_score(y, s >= thr) == pytest.approx(f1)


def test_threshold_boundary_is_inclusive():
    y = np.array([1, 0, 1])
    s = np.array([0.4, 0.3, 0.6])
    m = classification_metrics(y, s, np.array(["a", "b", "c"]), threshold=0.4)
    assert m["n_flagged"] == 2 and m["recall"] == 1.0 and m["precision"] == 1.0


def test_constant_scores_give_auc_half_and_majority_f1_zero():
    y = np.array([0, 0, 1, 0])
    m = classification_metrics(y, np.zeros(4), np.array(list("abcd")), threshold=0.5)
    assert m["f1"] == 0 and m["roc_auc"] == 0.5 and m["n_flagged"] == 0
    assert m["confusion_matrix"] == {"tn": 3, "fp": 0, "fn": 1, "tp": 0}


def test_calibration_table_bins_cover_all_rows():
    rng = np.random.default_rng(1)
    s = rng.uniform(size=500)
    y = (rng.uniform(size=500) < s).astype(int)
    table = calibration_table(y, s, n_bins=10)
    assert table["n"].sum() == 500 and len(table) == 10
    assert table["mean_predicted"].is_monotonic_increasing
