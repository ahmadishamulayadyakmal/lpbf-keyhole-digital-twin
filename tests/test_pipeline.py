"""End-to-end reproducibility, grouped split and ablation checks."""

import csv
import json

from lpbf_twin.data import SEED, TEST_CONDITIONS, TRAIN_CONDITIONS, generate_synthetic_dataset
from lpbf_twin.pipeline import format_summary, run


def test_pipeline_writes_reproducible_artifacts(tmp_path):
    first = run(output_dir=tmp_path, seed=SEED)
    second = run(output_dir=tmp_path, seed=SEED)

    assert first == second
    assert (tmp_path / "results.json").is_file()
    assert (tmp_path / "synthetic_dataset.csv").is_file()
    with (tmp_path / "results.json").open(encoding="utf-8") as handle:
        on_disk = json.load(handle)
    assert on_disk["model"]["roc_auc"] == first["model"]["roc_auc"]

    with (tmp_path / "synthetic_dataset.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == first["dataset"]["rows"] == 430
    assert "ved_j_mm3" in rows[0] and "melt_pool_width_um" in rows[0]


def test_grouped_split_never_mixes_condition_families():
    dataset = generate_synthetic_dataset(seed=SEED)
    train, test = dataset.split()
    assert {row["condition_id"] for row in train} == set(TRAIN_CONDITIONS)
    assert {row["condition_id"] for row in test} == set(TEST_CONDITIONS)
    assert set(TRAIN_CONDITIONS).isdisjoint(TEST_CONDITIONS)


def test_physics_features_improve_over_baselines():
    results = run(output_dir=None, seed=SEED)
    model = results["model"]
    majority = results["baselines"]["majority_class"]
    physics_free = results["baselines"]["physics_free_logistic"]

    assert 0.0 <= model["accuracy"] <= 1.0
    assert 0.0 <= model["roc_auc"] <= 1.0
    assert model["accuracy"] > majority["accuracy"] + 0.10
    assert model["roc_auc"] > physics_free["roc_auc"] + 0.10
    assert results["verification"]["max_pde_residual_K_per_s"] < 1.0
    assert 0.30 < results["dataset"]["test_positive_fraction"] < 0.70
    assert "accuracy" in format_summary(results)
