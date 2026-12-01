"""Integrity tests for the measured AlNiCo 8 dataset and its split logic."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import lpbf_twin.data as data_module
from lpbf_twin.data import (
    REJECT_THRESHOLD_PCT,
    grouped_folds_by_power,
    grouped_folds_by_ved,
    load_dataset,
    random_folds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dataset_loads_115_measured_specimens():
    rows = load_dataset()
    assert len(rows) == 115
    assert rows[0]["specimen_id"] == "Ajo565_1"
    assert all(row["power_w"] > 0 and row["speed_mm_s"] > 0 for row in rows)


def test_bundled_bytes_match_upstream_md5():
    """Zenodo publishes an MD5 for this exact file; the bundled copy must match."""
    raw = (REPO_ROOT / "data" / "raw" / "alnico8_pbf_porosity.csv").read_bytes()
    assert len(raw) == 11166
    assert hashlib.md5(raw).hexdigest() == "4c4c37318fd8c4301ce345ebcbb90e94"  # noqa: S324


def test_ved_is_rederived_consistently_with_the_published_column():
    """VED = P/(v*h*t); the published column must agree within rounding."""
    import csv

    rows = load_dataset()
    by_id = {row["specimen_id"]: row for row in rows}
    with (REPO_ROOT / "data" / "raw" / "alnico8_pbf_porosity.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        for raw in csv.DictReader(handle, delimiter=";"):
            published = float(raw["VED_[J/mm3]"])
            assert by_id[raw["specimen_id"]]["ved_j_mm3"] == pytest.approx(
                published, rel=1e-6
            )


def test_missing_measurements_stay_none_and_are_not_zero():
    rows = load_dataset()
    missing = [row for row in rows if row["lof_porosity_pct"] is None]
    assert len(missing) == 3
    for row in missing:
        assert row["total_porosity_pct"] > 0


def test_reject_label_follows_the_stated_threshold():
    rows = load_dataset()
    for row in rows:
        expected = int(row["total_porosity_pct"] >= REJECT_THRESHOLD_PCT)
        assert row["reject"] == expected
    positives = sum(row["reject"] for row in rows)
    assert positives == 32


def test_grouped_power_folds_never_share_a_power_setpoint():
    rows = load_dataset()
    folds = grouped_folds_by_power(rows)
    assert len(folds) == 5
    for fold in folds:
        train_powers = {rows[i]["power_w"] for i in fold.train}
        test_powers = {rows[i]["power_w"] for i in fold.test}
        assert train_powers.isdisjoint(test_powers), "power leakage across the split"


def test_all_fold_schemes_partition_the_dataset():
    rows = load_dataset()
    for builder in (grouped_folds_by_power, grouped_folds_by_ved, random_folds):
        folds = builder(rows)
        counts = np.zeros(len(rows), dtype=int)
        for fold in folds:
            assert set(fold.train).isdisjoint(fold.test)
            counts[list(fold.test)] += 1
        assert (counts == 1).all(), f"{builder.__name__} does not cover every row once"


def test_checksum_guard_rejects_a_modified_dataset(tmp_path, monkeypatch):
    original = data_module.DATASET_CSV.read_bytes()
    tampered = tmp_path / "tampered.csv"
    tampered.write_bytes(original.replace(b"Ajo565_1", b"Ajo565_9", 1))
    monkeypatch.setattr(data_module, "DATASET_CSV", tampered)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dataset()
