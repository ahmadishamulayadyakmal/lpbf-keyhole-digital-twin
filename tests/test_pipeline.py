"""End-to-end tests for the measured-data process-window benchmark."""

import csv
import json

import pytest

from lpbf_twin.data import SEED, grouped_folds_by_power
from lpbf_twin.pipeline import format_summary, run


@pytest.fixture(scope="module")
def results():
    return run(output_dir=None, seed=SEED)


def test_pipeline_reports_every_split_and_model(results):
    assert set(results["evaluations"]) == {
        "grouped_power",
        "grouped_ved",
        "random_reference",
    }
    expected_models = {
        "majority",
        "ved_threshold",
        "ved_logistic",
        "physics_free",
        "full_logistic",
    }
    for payload in results["evaluations"].values():
        assert set(payload["classification"]["models"]) == expected_models
        assert payload["classification"]["n_folds"] == 5
        for metrics in payload["classification"]["models"].values():
            assert 0.0 <= metrics["accuracy_mean"] <= 1.0
            assert 0.0 <= metrics["balanced_accuracy_mean"] <= 1.0
            auc = metrics["roc_auc_mean"]
            assert auc is None or 0.0 <= auc <= 1.0
        assert set(payload["regression"]["models"]) == {
            "mean_baseline",
            "ved_only",
            "full",
        }


def test_physics_expectation_holds_on_measured_data(results):
    """More energy density must mean less lack-of-fusion porosity."""
    checks = results["physics_checks"]
    assert checks["spearman_ved_vs_lof_porosity"] < -0.5
    # Lack-of-fusion dominates this dataset, so keyhole claims are unsupported.
    assert checks["median_lof_share_of_total_porosity"] > 0.5
    assert checks["rosenthal_max_pde_residual_K_per_s"] < checks["rosenthal_tolerance_K_per_s"]


def test_energy_density_models_beat_raw_setpoints(results):
    """The physics-informed feature must be worth more than P and v alone."""
    for split in ("grouped_power", "grouped_ved"):
        models = results["evaluations"][split]["classification"]["models"]
        assert (
            models["full_logistic"]["balanced_accuracy_mean"]
            > models["physics_free"]["balanced_accuracy_mean"]
        )


def test_energy_band_holdout_is_harder_than_power_band_holdout(results):
    """Holding out VED bands (the controlling variable) must cost accuracy."""
    power = results["evaluations"]["grouped_power"]["classification"]["models"]
    ved = results["evaluations"]["grouped_ved"]["classification"]["models"]
    assert ved["full_logistic"]["roc_auc_mean"] < power["full_logistic"]["roc_auc_mean"]
    assert ved["full_logistic"]["balanced_accuracy_mean"] < (
        power["full_logistic"]["balanced_accuracy_mean"]
    )


def test_one_parameter_ved_rule_matches_the_full_model(results):
    """The headline negative result: extra features add ~nothing here."""
    models = results["evaluations"]["grouped_power"]["classification"]["models"]
    assert abs(
        models["ved_threshold"]["roc_auc_mean"] - models["full_logistic"]["roc_auc_mean"]
    ) < 0.02


def test_pipeline_writes_reproducible_artefacts(tmp_path):
    first = run(output_dir=tmp_path, seed=SEED)
    payload = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert payload["provenance"]["dataset_doi"] == "10.5281/zenodo.23390302"
    assert payload["dataset"]["rows"] == 115

    with (tmp_path / "dataset.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 115
    assert "ved_j_mm3" in rows[0] and "total_porosity_pct" in rows[0]

    second = run(output_dir=None, seed=SEED)
    assert first["evaluations"].keys() == second["evaluations"].keys()
    for split in first["evaluations"]:
        a = first["evaluations"][split]["classification"]["models"]
        b = second["evaluations"][split]["classification"]["models"]
        for name in a:
            assert a[name]["accuracy_mean"] == pytest.approx(b[name]["accuracy_mean"])


def test_summary_is_human_readable(results):
    text = format_summary(results)
    assert "grouped_power" in text
    assert "ROC AUC" in text
    assert "Spearman" in text
