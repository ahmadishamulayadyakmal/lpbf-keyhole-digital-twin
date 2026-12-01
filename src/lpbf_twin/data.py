"""Deterministic, clearly labelled SYNTHETIC LPBF benchmark.

No AM-Bench measurements and no plant data are stored in this repository.
The seven process setpoints echo the *shape* of a public single-track study
but all signals and labels below are generated in code from the analytical
physics model plus stated noise.  Reference literature values are quoted in
README.md only as external literature, never as locally reproduced results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .physics import (
    melt_pool_half_width_mm,
    melt_pool_length_mm,
    volumetric_energy_density,
)

HATCH_MM = 0.11  # mm
LAYER_MM = 0.04  # mm
SEED = 20240117

# Illustrative synthetic keyhole boundary: NOT a measured AM-Bench threshold.
VED_THRESHOLD_J_MM3 = 70.0  # J/mm^3
VED_LOGIT_SCALE_J_MM3 = 8.0  # J/mm^3
WIDTH_LOGIT_WEIGHT = 2.0  # dimensionless
WIDTH_LOGIT_SCALE_UM = 15.0  # micrometre
LABEL_NOISE_SIGMA = 0.35  # dimensionless logit noise
POWER_JITTER_W = 12.0  # W (1 sigma, within-condition process drift)
SPEED_JITTER_MM_S = 50.0  # mm/s (1 sigma)
ABSORPTIVITY_MEAN = 0.35  # dimensionless
ABSORPTIVITY_JITTER = 0.10  # dimensionless, 1 sigma (amplified synthetic powder-bed variation)

# (condition_id, nominal power [W], nominal scan speed [mm/s])
NOMINAL_CONDITIONS = (
    (0, 150.0, 1000.0),
    (1, 180.0, 900.0),
    (2, 220.0, 900.0),
    (3, 260.0, 800.0),
    (4, 300.0, 750.0),
    (5, 360.0, 700.0),
    (6, 420.0, 650.0),
)
SAMPLES_PER_CONDITION = (80, 80, 80, 60, 50, 40, 40)

# Grouped holdout: hold out the two mid-power condition families entirely.
TRAIN_CONDITIONS = (0, 1, 4, 5, 6)
TEST_CONDITIONS = (2, 3)

FEATURE_COLUMNS = (
    "power_w",
    "speed_mm_s",
    "ved_j_mm3",
    "melt_pool_width_um",
    "melt_pool_length_mm",
)
PHYSICS_FREE_COLUMNS = ("power_w", "speed_mm_s")
TARGET_COLUMN = "keyhole_pore"


@dataclass(frozen=True)
class SyntheticDataset:
    """Rows of one synthetic build condition plus provenance metadata."""

    rows: tuple[dict[str, float | int], ...]
    seed: int
    generator: str = "lpbf_twin.data.generate_synthetic_dataset"

    def split(self) -> tuple[list[dict], list[dict]]:
        """Return (train, test) split by *condition family*, never by row."""
        train = [row for row in self.rows if row["condition_id"] in TRAIN_CONDITIONS]
        test = [row for row in self.rows if row["condition_id"] in TEST_CONDITIONS]
        if not train or not test:
            raise RuntimeError("grouped split produced an empty partition")
        return train, test


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + float(np.exp(-value)))


def generate_synthetic_dataset(seed: int = SEED) -> SyntheticDataset:
    """Generate the synthetic benchmark with a fixed, reproducible seed.

    Features (units in column names): laser power [W], scan speed [mm/s],
    volumetric energy density [J/mm^3], melt-pool width [micrometre],
    melt-pool trailing length [mm].  Target ``keyhole_pore`` is 1 when a
    keyhole pore is labelled present by CT, 0 otherwise (dimensionless).

    Each track also gets a synthetic per-track absorptivity draw from
    ``N(ABSORPTIVITY_MEAN, ABSORPTIVITY_JITTER)``.  That variation is
    deliberately amplified so that physics-derived melt-pool features carry
    information beyond raw power/speed; it is not a measured distribution.
    Labels are drawn from a Bernoulli law whose logit increases with the
    absorption-corrected energy density and melt-pool width.  This makes the
    benchmark a *synthetic* classification task; it is not evidence about
    real IN718 parts.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []

    for condition_id, nominal_power, nominal_speed in NOMINAL_CONDITIONS:
        count = SAMPLES_PER_CONDITION[condition_id]
        powers = np.clip(
            rng.normal(nominal_power, POWER_JITTER_W, count), 20.0, None
        )
        speeds = np.clip(
            rng.normal(nominal_speed, SPEED_JITTER_MM_S, count), 50.0, None
        )
        absorptivities = np.clip(
            rng.normal(ABSORPTIVITY_MEAN, ABSORPTIVITY_JITTER, count), 0.15, 0.55
        )
        for power, speed, absorptivity in zip(powers, speeds, absorptivities):
            ved = volumetric_energy_density(
                float(power), float(speed), HATCH_MM, LAYER_MM
            )
            width_um = (
                1000.0
                * 2.0
                * melt_pool_half_width_mm(
                    float(power), float(speed), absorptivity=float(absorptivity)
                )
            )
            length_mm = melt_pool_length_mm(
                float(power), absorptivity=float(absorptivity)
            )
            # Effective (absorption-corrected) energy density drives keyhole
            # onset.  The digital-twin features see absorption through the
            # melt-pool dimensions; raw power/speed alone do not.
            effective_ved = ved * float(absorptivity) / ABSORPTIVITY_MEAN
            logit = (
                (effective_ved - VED_THRESHOLD_J_MM3) / VED_LOGIT_SCALE_J_MM3
                + WIDTH_LOGIT_WEIGHT * (width_um - 50.0) / WIDTH_LOGIT_SCALE_UM
                + rng.normal(0.0, LABEL_NOISE_SIGMA)
            )
            label = int(rng.random() < _sigmoid(logit))
            rows.append(
                {
                    "condition_id": condition_id,
                    "power_w": float(power),
                    "speed_mm_s": float(speed),
                    "ved_j_mm3": ved,
                    "melt_pool_width_um": width_um,
                    "melt_pool_length_mm": length_mm,
                    TARGET_COLUMN: label,
                }
            )

    return SyntheticDataset(rows=tuple(rows), seed=seed)
