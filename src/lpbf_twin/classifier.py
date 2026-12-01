"""Minimal L2 logistic regression implemented with NumPy only.

Serves as the in-situ defect classifier.  Class weighting is available so the
synthetic class imbalance can be handled explicitly instead of silently
relying on a 0.5 probability cut.
"""

from __future__ import annotations

import numpy as np


class LogisticRegression:
    """Standardised logistic regression trained by full-batch gradient descent.

    Parameters
    ----------
    l2:
        L2 penalty on weights (bias is not penalised).
    learning_rate, epochs:
        Optimiser settings.  Features are standardised, so a rate of 0.1 is
        stable for this benchmark.
    balanced:
        When true, weight each class by ``N / (2 * n_class)``.
    """

    def __init__(
        self,
        l2: float = 1.0e-3,
        learning_rate: float = 0.1,
        epochs: int = 3000,
        balanced: bool = True,
    ) -> None:
        if l2 < 0.0 or learning_rate <= 0.0 or epochs <= 0:
            raise ValueError("l2 >= 0, learning_rate > 0 and epochs > 0 required")
        self.l2 = l2
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.balanced = balanced
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float | None = None
        self.loss_history_: list[float] = []

    def _standardise(self, features: np.ndarray, fit: bool) -> np.ndarray:
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a non-empty 2-D array")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        if fit:
            self.mean_ = array.mean(axis=0)
            self.std_ = array.std(axis=0)
            self.std_[self.std_ == 0.0] = 1.0
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("fit must be called before transform")
        return (array - self.mean_) / self.std_

    def fit(self, features: np.ndarray, labels: np.ndarray | list[int]) -> "LogisticRegression":
        """Fit the model; returns self."""
        truth = np.asarray(labels, dtype=int)
        design = self._standardise(features, fit=True)
        if truth.ndim != 1 or truth.shape[0] != design.shape[0]:
            raise ValueError("labels must be a 1-D array matching feature rows")
        if not np.isin(truth, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")

        count, width = design.shape
        positives = int(np.sum(truth == 1))
        negatives = count - positives
        if positives == 0 or negatives == 0:
            raise ValueError("training data must contain both classes")

        sample_weights = np.ones(count, dtype=float)
        if self.balanced:
            sample_weights[truth == 1] = count / (2.0 * positives)
            sample_weights[truth == 0] = count / (2.0 * negatives)
        weights_sum = sample_weights.sum()

        self.weights_ = np.zeros(width, dtype=float)
        self.bias_ = 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            logits = design @ self.weights_ + self.bias_
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            residuals = sample_weights * (probabilities - truth)
            grad_w = design.T @ residuals / weights_sum + self.l2 * self.weights_
            grad_b = float(residuals.sum() / weights_sum)
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b

            clipped = np.clip(probabilities, 1.0e-12, 1.0 - 1.0e-12)
            loss = -float(
                np.sum(
                    sample_weights
                    * (
                        truth * np.log(clipped)
                        + (1.0 - truth) * np.log(1.0 - clipped)
                    )
                )
                / weights_sum
            )
            self.loss_history_.append(loss)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Positive-class probability for each row."""
        if self.weights_ is None or self.bias_ is None:
            raise RuntimeError("fit must be called before predict_proba")
        design = self._standardise(features, fit=False)
        logits = design @ self.weights_ + self.bias_
        return 1.0 / (1.0 + np.exp(-logits))

    def predict(self, features: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Hard 0/1 predictions at the given probability threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must lie in [0, 1]")
        return (self.predict_proba(features) >= threshold).astype(int)
