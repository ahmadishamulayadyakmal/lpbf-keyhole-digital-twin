"""Metric definitions checked against hand-computable examples."""

import numpy as np
import pytest

from lpbf_twin.metrics import (
    accuracy,
    confusion_matrix,
    f1_per_class,
    majority_baseline,
    prevalence,
    roc_auc,
)


def test_accuracy_and_majority_baseline():
    truth = np.array([0, 0, 0, 1, 1])
    prediction, score = majority_baseline(truth)
    assert prediction.tolist() == [0, 0, 0, 0, 0]
    assert score == pytest.approx(0.6)
    assert accuracy(truth, prediction) == pytest.approx(score)
    assert prevalence(truth) == pytest.approx(0.4)


def test_roc_auc_perfect_random_and_ties():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    # Two tied scores in the middle get midpoint ranks 2 and 3.
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_roc_auc_rejects_single_class():
    with pytest.raises(ValueError):
        roc_auc([1, 1, 1], [0.1, 0.5, 0.9])


def test_confusion_matrix_and_per_class_f1():
    truth = [0, 0, 1, 1]
    prediction = [0, 1, 1, 0]
    assert confusion_matrix(truth, prediction) == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    scores = f1_per_class(truth, prediction)
    assert scores["class_0_f1"] == pytest.approx(0.5)
    assert scores["class_1_f1"] == pytest.approx(0.5)
