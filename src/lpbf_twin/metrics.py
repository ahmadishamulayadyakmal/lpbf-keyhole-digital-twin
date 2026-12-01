"""Small dependency-free evaluation metrics (no scikit-learn needed)."""

from __future__ import annotations

from collections import Counter

import numpy as np


def accuracy(y_true: np.ndarray | list[int], y_pred: np.ndarray | list[int]) -> float:
    """Fraction of correct predictions (dimensionless, range 0..1)."""
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if truth.shape != pred.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be equal-length, non-empty")
    return float(np.mean(truth == pred))


def roc_auc(y_true: np.ndarray | list[int], y_score: np.ndarray | list[float]) -> float:
    """ROC AUC from the Mann-Whitney U statistic, with midpoint rank for ties.

    ``y_score`` is the positive-class score; higher means more likely keyhole.
    Returns 0.5 for constant scores and raises when only one class is present.
    """
    truth = np.asarray(y_true, dtype=int)
    score = np.asarray(y_score, dtype=float)
    if truth.shape != score.shape or truth.size == 0:
        raise ValueError("y_true and y_score must be equal-length, non-empty")
    if not np.isin(truth, (0, 1)).all() or not np.isfinite(score).all():
        raise ValueError("labels must be 0/1 and scores finite")
    positives = int(np.sum(truth == 1))
    negatives = int(np.sum(truth == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC needs both classes in y_true")

    order = np.argsort(score, kind="stable")
    sorted_scores = score[order]
    ranks = np.empty(len(score), dtype=float)
    index = 0
    while index < len(score):
        end = index
        while end < len(score) and sorted_scores[end] == sorted_scores[index]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1) + 1.0
        index = end

    positive_rank_sum = float(np.sum(ranks[truth == 1]))
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def majority_baseline(y_true: np.ndarray | list[int]) -> tuple[np.ndarray, float]:
    """Predict the most frequent class for every sample; return (pred, accuracy)."""
    truth = np.asarray(y_true, dtype=int)
    if truth.size == 0:
        raise ValueError("y_true must be non-empty")
    counts = Counter(int(value) for value in truth)
    majority = max(sorted(counts), key=lambda label: counts[label])
    prediction = np.full(truth.shape, majority, dtype=int)
    return prediction, accuracy(truth, prediction)


def confusion_matrix(
    y_true: np.ndarray | list[int], y_pred: np.ndarray | list[int]
) -> dict[str, int]:
    """Return tn, fp, fn, tp counts for the positive class."""
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return {
        "tn": int(np.sum((truth == 0) & (pred == 0))),
        "fp": int(np.sum((truth == 0) & (pred == 1))),
        "fn": int(np.sum((truth == 1) & (pred == 0))),
        "tp": int(np.sum((truth == 1) & (pred == 1))),
    }


def f1_per_class(
    y_true: np.ndarray | list[int], y_pred: np.ndarray | list[int]
) -> dict[str, float]:
    """Per-class F1 (dimensionless); class 0 = no pore, class 1 = keyhole pore."""
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    result: dict[str, float] = {}
    for label in (0, 1):
        tp = int(np.sum((truth == label) & (pred == label)))
        fp = int(np.sum((truth != label) & (pred == label)))
        fn = int(np.sum((truth == label) & (pred != label)))
        denominator = 2 * tp + fp + fn
        result[f"class_{label}_f1"] = 2 * tp / denominator if denominator else 0.0
    return result


def prevalence(y_true: np.ndarray | list[int]) -> float:
    """Positive-class fraction (dimensionless)."""
    truth = np.asarray(y_true, dtype=int)
    if truth.size == 0:
        raise ValueError("y_true must be non-empty")
    return float(np.mean(truth == 1))


def mean_absolute_error(y_true, y_pred) -> float:
    """Mean absolute error in the units of the inputs (here: log10 porosity, dex)."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be equal-length, non-empty")
    if not (np.isfinite(truth).all() and np.isfinite(pred).all()):
        raise ValueError("inputs must be finite")
    return float(np.mean(np.abs(truth - pred)))


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean of per-class recall (dimensionless); 0.5 for a constant prediction.

    Preferred over plain accuracy when the reject class is the minority: a
    model that never predicts a reject still scores ~0.72 raw accuracy here.
    """
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if truth.shape != pred.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be equal-length, non-empty")
    recalls = []
    for label in (0, 1):
        mask = truth == label
        if mask.any():
            recalls.append(float(np.mean(pred[mask] == label)))
    return float(np.mean(recalls))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with midpoint tie handling (1-based)."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    index = 0
    while index < len(values):
        end = index
        while end < len(values) and sorted_values[end] == sorted_values[index]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1) + 1.0
        index = end
    return ranks


def spearman(x, y) -> float:
    """Spearman rank correlation (dimensionless, -1..1).

    Used to test the physical expectation that higher volumetric energy density
    means less lack-of-fusion porosity. Returns 0.0 when either input is
    constant.
    """
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.shape != b.shape or a.size < 3:
        raise ValueError("inputs must be equal-length with at least 3 points")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("inputs must be finite")
    ra, rb = _average_ranks(a), _average_ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denominator = float(np.sqrt(np.sum(ra**2) * np.sum(rb**2)))
    if denominator == 0.0:
        return 0.0
    return float(np.sum(ra * rb) / denominator)
