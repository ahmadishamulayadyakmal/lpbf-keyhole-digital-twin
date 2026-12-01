"""Classifier training, reproducibility and imbalance-handling checks."""

import numpy as np
import pytest

from lpbf_twin.classifier import LogisticRegression
from lpbf_twin.metrics import accuracy, roc_auc


def _linearly_separable(seed: int = 7):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(300, 2))
    labels = (features[:, 0] + 0.5 * features[:, 1] > 0.0).astype(int)
    return features, labels


def test_logistic_regression_learns_separable_data():
    features, labels = _linearly_separable()
    model = LogisticRegression(balanced=True, epochs=1500).fit(features, labels)
    probabilities = model.predict_proba(features)
    assert roc_auc(labels, probabilities) > 0.98
    assert accuracy(labels, model.predict(features)) > 0.93
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_logistic_regression_is_reproducible_and_standardises_inputs():
    features, labels = _linearly_separable()
    first = LogisticRegression().fit(features, labels)
    second = LogisticRegression().fit(features, labels)
    np.testing.assert_allclose(first.predict_proba(features), second.predict_proba(features))
    np.testing.assert_allclose(first.mean_, features.mean(axis=0))
    assert first.bias_ is not None


def test_classifier_validates_inputs():
    features, labels = _linearly_separable()
    with pytest.raises(ValueError):
        LogisticRegression().fit(features, labels[:-1])
    with pytest.raises(RuntimeError):
        LogisticRegression().predict_proba(features)
    with pytest.raises(ValueError):
        LogisticRegression().fit(features, np.zeros(len(labels), dtype=int))
