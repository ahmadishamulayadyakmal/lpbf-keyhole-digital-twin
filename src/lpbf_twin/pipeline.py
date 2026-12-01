"""End-to-end, reproducible benchmark runner."""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path

import numpy as np

from . import __version__
from .classifier import LogisticRegression
from .data import (
    FEATURE_COLUMNS,
    PHYSICS_FREE_COLUMNS,
    SEED,
    TARGET_COLUMN,
    TEST_CONDITIONS,
    TRAIN_CONDITIONS,
    SyntheticDataset,
    generate_synthetic_dataset,
)
from .metrics import (
    accuracy,
    confusion_matrix,
    f1_per_class,
    majority_baseline,
    prevalence,
    roc_auc,
)
from .physics import rosenthal_pde_residual

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks"


def _matrix(rows: list[dict], columns: tuple[str, ...]) -> np.ndarray:
    return np.asarray([[float(row[column]) for column in columns] for row in rows])


def _labels(rows: list[dict]) -> np.ndarray:
    return np.asarray([int(row[TARGET_COLUMN]) for row in rows], dtype=int)


def run(output_dir: Path | str | None = None, seed: int = SEED) -> dict:
    """Run the grouped-split benchmark, write JSON/CSV artefacts, return results.

    Outputs (when ``output_dir`` is given):

    * ``results.json`` — all metrics and provenance, machine readable.
    * ``synthetic_dataset.csv`` — the full generated benchmark with units in
      the column names, so every reported number can be recomputed.
    """
    dataset: SyntheticDataset = generate_synthetic_dataset(seed=seed)
    train_rows, test_rows = dataset.split()

    x_train = _matrix(train_rows, FEATURE_COLUMNS)
    x_test = _matrix(test_rows, FEATURE_COLUMNS)
    y_train = _labels(train_rows)
    y_test = _labels(test_rows)

    model = LogisticRegression(balanced=True).fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)
    predictions = model.predict(x_test)

    baseline_predictions, baseline_accuracy = majority_baseline(y_test)

    # Ablation: same optimiser and class weighting, physics-free inputs only.
    free_train = _matrix(train_rows, PHYSICS_FREE_COLUMNS)
    free_test = _matrix(test_rows, PHYSICS_FREE_COLUMNS)
    free_model = LogisticRegression(balanced=True).fit(free_train, y_train)
    free_probabilities = free_model.predict_proba(free_test)
    free_predictions = free_model.predict(free_test)

    results: dict = {
        "case": "C09 lpbf-keyhole-digital-twin",
        "version": __version__,
        "data_policy": "SYNTHETIC benchmark generated locally; no AM-Bench or plant data stored",
        "provenance": {
            "seed": seed,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "run_command": "python benchmarks/run_benchmark.py",
        },
        "dataset": {
            "rows": len(dataset.rows),
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "train_conditions": list(TRAIN_CONDITIONS),
            "test_conditions": list(TEST_CONDITIONS),
            "split": "grouped by condition family (no random row split)",
            "train_positive_fraction": prevalence(y_train),
            "test_positive_fraction": prevalence(y_test),
            "feature_columns_with_units": list(FEATURE_COLUMNS),
            "target": TARGET_COLUMN,
        },
        "model": {
            "type": "L2 logistic regression, standardised inputs, balanced class weights",
            "trained_on": list(FEATURE_COLUMNS),
            "accuracy": accuracy(y_test, predictions),
            "roc_auc": roc_auc(y_test, probabilities),
            "f1": f1_per_class(y_test, predictions),
            "confusion_matrix": confusion_matrix(y_test, predictions),
            "final_training_loss": model.loss_history_[-1],
        },
        "baselines": {
            "majority_class": {
                "description": "predict the most frequent class on the held-out conditions",
                "predicted_class": int(baseline_predictions[0]),
                "accuracy": baseline_accuracy,
                "roc_auc": None,
            },
            "physics_free_logistic": {
                "description": "same classifier using only raw power [W] and speed [mm/s]",
                "features": list(PHYSICS_FREE_COLUMNS),
                "accuracy": accuracy(y_test, free_predictions),
                "roc_auc": roc_auc(y_test, free_probabilities),
                "f1": f1_per_class(y_test, free_predictions),
            },
        },
        "verification": {
            "reference": "Rosenthal 3-D moving point source; alpha*lap(T) + v*dT/dx = 0 away from source",
            "max_pde_residual_K_per_s": rosenthal_pde_residual(),
            "tolerance_K_per_s": 1.0,
        },
        "limitations": [
            "Synthetic labels are generated from the physics features, so the physics ablation gain is by construction.",
            "Rosenthal point source is singular at the focus and omits powder-scale stochasticity, recoil pressure and real absorption variation.",
            "No AM-Bench measurement or plant sensor stream is reproduced here; literature results are quoted only in README.md.",
        ],
    }

    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        fieldnames = list(dataset.rows[0].keys())
        with (directory / "synthetic_dataset.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dataset.rows)

    return results


def format_summary(results: dict) -> str:
    """Return a compact human-readable table of the headline numbers."""
    model = results["model"]
    baselines = results["baselines"]
    majority = baselines["majority_class"]
    free = baselines["physics_free_logistic"]
    lines = [
        f"{results['case']} v{results['version']}  (seed={results['provenance']['seed']})",
        f"{'method':<28}{'accuracy':>10}{'ROC AUC':>10}",
        f"{'-' * 48}",
        f"{'physics + process features':<28}{model['accuracy']:>10.3f}{model['roc_auc']:>10.3f}",
        f"{'majority class (baseline)':<28}{majority['accuracy']:>10.3f}{'n/a':>10}",
        f"{'physics-free logistic':<28}{free['accuracy']:>10.3f}{free['roc_auc']:>10.3f}",
        f"",
        f"grouped holdout: train conditions {results['dataset']['train_conditions']}, "
        f"test conditions {results['dataset']['test_conditions']}",
        f"test rows: {results['dataset']['test_rows']}, "
        f"keyhole prevalence: {results['dataset']['test_positive_fraction']:.3f}",
        f"Rosenthal PDE residual: {results['verification']['max_pde_residual_K_per_s']:.3e} K/s",
    ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - exercised via module CLI
    print(format_summary(run()))
