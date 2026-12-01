"""Measured PBF-LB process-window data for AlNiCo 8.

Source: Reijonen et al., *Processability of AlNiCo 8 magnets via laser powder
bed fusion additive manufacturing*, Euro PM2026 Proceedings (EPMA),
DOI 10.59499/EP267157253, with the specimen-level dataset on Zenodo,
DOI 10.5281/zenodo.23390302 (CC BY 4.0).

Each row is one specimen: laser power [W], scanning speed [mm/s], hatch
distance [mm], layer thickness [mm], and the porosity measured on optical
micrographs of the cross-section - total, lack-of-fusion and crack porosity,
all in percent.  Nothing here is simulated or synthesised.

Scope note
----------
This is a **lack-of-fusion dominated** dataset: at low volumetric energy
density the specimens do not fuse.  It contains no in-situ melt-pool signal and
no keyhole-labelled observations, so no keyhole-specific claim may be made from
it.  See ``README.md`` ("Scope and honest limits").
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_CSV = REPO_ROOT / "data" / "raw" / "alnico8_pbf_porosity.csv"
DATASET_SHA256 = REPO_ROOT / "data" / "raw" / "alnico8_pbf_porosity.sha256"

#: Specimens at or above this total porosity [%] are classed as rejects.
#: A screening choice for this case study, not a standards acceptance limit.
REJECT_THRESHOLD_PCT = 5.0

#: Fixed seed for the random-split reference only; grouped splits are seeded by
#: construction and need no RNG.
SEED = 20261201
N_FOLDS = 5

VED_COLUMN = "ved_j_mm3"
TARGET_CLASS = "reject"
TARGET_REGRESSION = "log10_total_porosity"

#: Process parameters plus the two standard energy metrics derived from them.
#: Every input is measured process data; nothing is model output.
FEATURE_COLUMNS = (
    "power_w",
    "speed_mm_s",
    "hatch_mm",
    "layer_mm",
    "le_j_mm",
    "ved_j_mm3",
)
#: Ablation: raw setpoints only, no energy-density engineering.
PHYSICS_FREE_COLUMNS = ("power_w", "speed_mm_s")

_SPECIMEN_FIELDS = {
    "power_w": "laser_power_[W]",
    "speed_mm_s": "scanning_speed_[mm/s]",
    "hatch_mm": "hatch_distance_[mm]",
    "layer_mm": "layer_thickness_[mm]",
    "total_porosity_pct": "total_porosity_[pct]",
    "lof_porosity_pct": "lof_porosity_[pct]",
    "crack_porosity_pct": "crack_porosity_[pct]",
}

_NULL_TOKENS = {"", "n/a", "na", "-", "nan"}


def _parse_number(text: str) -> float | None:
    """Parse one numeric cell; blanks and ``N/A`` become ``None`` (not zero)."""
    cleaned = text.strip()
    if cleaned.lower() in _NULL_TOKENS:
        return None
    return float(cleaned)


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum() -> str:
    """Check the bundled CSV against its pin; return the digest."""
    if not DATASET_CSV.is_file():
        raise FileNotFoundError(f"dataset not found: {DATASET_CSV}")
    if not DATASET_SHA256.is_file():
        raise FileNotFoundError(f"checksum pin not found: {DATASET_SHA256}")
    expected = DATASET_SHA256.read_text(encoding="utf-8").split()[0]
    actual = sha256_of(DATASET_CSV)
    if actual != expected:
        raise ValueError(
            f"dataset checksum mismatch: expected {expected}, got {actual}. "
            "Restore it with scripts/fetch_alnico.py --update."
        )
    return actual


def load_dataset() -> List[dict]:
    """Load and validate every specimen as a plain dict of SI-friendly floats.

    Columns keep their units in the key names.  Derived columns:

    ``le_j_mm``
        line energy P/v in J/mm.
    ``ved_j_mm3``
        volumetric energy density P/(v*h*t) in J/mm^3, re-derived here so the
        arithmetic is auditable against the published ``VED_[J/mm3]`` column.
    ``reject``
        1 when ``total_porosity_pct >= REJECT_THRESHOLD_PCT``.
    ``log10_total_porosity``
        base-10 log of total porosity in percent, used for regression because
        the target spans 0.55 % to 55.7 % (two decades).
    """
    verify_checksum()
    rows: List[dict] = []
    with DATASET_CSV.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        fieldnames = reader.fieldnames or []
        missing = [c for c in _SPECIMEN_FIELDS.values() if c not in fieldnames]
        if missing:
            raise ValueError(f"dataset is missing required columns: {missing}")
        for raw in reader:
            row: dict = {"specimen_id": raw["specimen_id"].strip()}
            for key, column in _SPECIMEN_FIELDS.items():
                row[key] = _parse_number(raw[column])
            row["scanning_strategy"] = raw["scanning_strategy"].strip()
            required = (
                "power_w",
                "speed_mm_s",
                "hatch_mm",
                "layer_mm",
                "total_porosity_pct",
            )
            if any(row[key] is None for key in required):
                continue  # specimen without a usable setpoint/target pair
            row["le_j_mm"] = row["power_w"] / row["speed_mm_s"]
            row["ved_j_mm3"] = (
                row["power_w"] / (row["speed_mm_s"] * row["hatch_mm"] * row["layer_mm"])
            )
            row["reject"] = int(row["total_porosity_pct"] >= REJECT_THRESHOLD_PCT)
            row["log10_total_porosity"] = float(np.log10(row["total_porosity_pct"]))
            rows.append(row)

    if not rows:
        raise ValueError("dataset contains no usable specimens")
    _validate_rows(rows)
    return rows


def _validate_rows(rows: Sequence[dict]) -> None:
    """Domain guards: positive process parameters, porosity in a sane range."""
    for row in rows:
        for key in ("power_w", "speed_mm_s", "hatch_mm", "layer_mm"):
            value = row[key]
            if value is None or not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"specimen {row['specimen_id']}: {key} must be finite and positive"
                )
        total = row["total_porosity_pct"]
        if not (0.0 <= total <= 100.0):
            raise ValueError(
                f"specimen {row['specimen_id']}: total porosity {total} % "
                "is outside 0-100 %"
            )
        lof, crack = row["lof_porosity_pct"], row["crack_porosity_pct"]
        if lof is not None and crack is not None and lof + crack > total + 0.5:
            raise ValueError(
                f"specimen {row['specimen_id']}: lack-of-fusion + crack porosity "
                "exceeds total porosity"
            )


@dataclass(frozen=True)
class Fold:
    """One train/test split as positional indices into the dataset list."""

    name: str
    train: Tuple[int, ...]
    test: Tuple[int, ...]


def _assemble_folds(name: str, assignments: np.ndarray) -> List[Fold]:
    """Turn per-row group labels (0..k-1) into leave-one-group-out folds."""
    folds: List[Fold] = []
    for group in sorted(set(assignments.tolist())):
        test = np.where(assignments == group)[0]
        train = np.where(assignments != group)[0]
        if len(test) == 0 or len(train) == 0:
            raise ValueError(f"fold {group} is empty")
        folds.append(
            Fold(
                name=f"{name}_{group}",
                train=tuple(train.tolist()),
                test=tuple(test.tolist()),
            )
        )
    return folds


def grouped_folds_by_power(rows: Sequence[dict], n_folds: int = N_FOLDS) -> List[Fold]:
    """Contiguous bands of laser power: extrapolate to an unseen power window.

    Powers are sorted and cut into ``n_folds`` contiguous bands, so no power
    setpoint is shared between train and test.  This is the industrial question:
    a new parameter window is qualified before anyone runs it.
    """
    powers = sorted({row["power_w"] for row in rows})
    if len(powers) < n_folds:
        raise ValueError("not enough distinct power levels for the requested folds")
    band_of_power = {
        power: min(n_folds - 1, i * n_folds // len(powers))
        for i, power in enumerate(powers)
    }
    assignments = np.array([band_of_power[row["power_w"]] for row in rows])
    return _assemble_folds("power_band", assignments)


def grouped_folds_by_ved(rows: Sequence[dict], n_folds: int = N_FOLDS) -> List[Fold]:
    """Quantile bands of volumetric energy density: extrapolate in energy input.

    Harder than the power split, because VED is the variable that actually
    controls lack-of-fusion: holding out a band forces the model to predict
    outside the label range it saw.
    """
    ved = np.array([row[VED_COLUMN] for row in rows], dtype=float)
    edges = np.quantile(ved, np.linspace(0.0, 1.0, n_folds + 1)[1:-1])
    assignments = np.digitize(ved, edges)
    return _assemble_folds("ved_band", assignments)


def random_folds(
    rows: Sequence[dict], n_folds: int = N_FOLDS, seed: int = SEED
) -> List[Fold]:
    """Shuffled folds - kept only as an *optimistic* reference.

    Specimens from the same parameter neighbourhood land on both sides of the
    split, so this number flatters the model.  It is reported to show the size
    of that optimism, never as a headline.
    """
    rng = np.random.default_rng(seed)
    assignments = np.arange(len(rows)) % n_folds
    rng.shuffle(assignments)
    return _assemble_folds(f"random_seed{seed}", assignments)


def split_rows(rows: Sequence[dict], fold: Fold) -> Tuple[List[dict], List[dict]]:
    """Return ``(train_rows, test_rows)`` for one fold."""
    return ([rows[i] for i in fold.train], [rows[i] for i in fold.test])


def feature_matrix(
    rows: Iterable[dict], columns: Sequence[str] = FEATURE_COLUMNS
) -> np.ndarray:
    """Stack the requested numeric columns into an ``(n_samples, n_features)`` array."""
    matrix = np.asarray([[float(row[c]) for c in columns] for row in rows], dtype=float)
    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError("feature matrix is empty")
    if not np.isfinite(matrix).all():
        raise ValueError("feature matrix contains non-finite values")
    return matrix


def targets(rows: Sequence[dict], column: str = TARGET_CLASS) -> np.ndarray:
    """Return the classification (int 0/1) or regression (float) target."""
    values = np.asarray([row[column] for row in rows], dtype=float)
    return values.astype(int) if column == TARGET_CLASS else values
