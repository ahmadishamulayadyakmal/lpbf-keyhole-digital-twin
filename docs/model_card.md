# Model card — LPBF keyhole in-situ classifier

**Version:** 0.1.0 · **Date:** 2026-12-01 · **Repository:** C09 lpbf-keyhole-digital-twin

## Intended use

Predicts whether a single LPBF track (IN718-like process window) contains a
keyhole pore, from process parameters plus analytical melt-pool features.
Intended as a reproducible software demonstration of a digital-twin workflow.
It must **not** be used for production part acceptance or safety decisions.

## Data

- Source: deterministic synthetic generator `src/lpbf_twin/data.py`, seed 20240117.
  No plant or proprietary data, no downloaded AM-Bench files.
- 430 synthetic tracks, 7 process setpoints; grouped split by condition family:
  290 train (conditions 0, 1, 4, 5, 6), 140 test (conditions 2, 3).
- Test positive fraction 0.493 (69/140); train positive fraction recorded in
  `benchmarks/results.json`.
- Leakage checks: train/test condition IDs are disjoint (asserted in
  `tests/test_pipeline.py`); random row splitting is never used.
- The generator amplifies per-track absorptivity variation to make the
  physics ablation identifiable; this is a synthetic assumption, not data.

## Features and target

- `power_w` laser power [W]; `speed_mm_s` scan speed [mm/s];
  `ved_j_mm3` volumetric energy density [J/mm³];
  `melt_pool_width_um` melt-pool width [µm];
  `melt_pool_length_mm` trailing melt-pool length [mm].
- Target `keyhole_pore`: 1 = keyhole pore labelled present, 0 = absent
  (dimensionless). Labels are Bernoulli draws from a stated logit.
- Physics features are selected because keyhole onset is governed by absorbed
  energy input and melt-pool geometry, not by laser power alone.

## Reproducibility

- Seed 20240117; Python 3.13.14, NumPy 2.5.5 locally; CI uses Python 3.11.
- Commands: `python -m pytest -q` then `python benchmarks/run_benchmark.py`.
- Artefacts: `benchmarks/results.json` (metrics + provenance),
  `benchmarks/synthetic_dataset.csv` (full generated dataset).

## Metrics

Held-out-condition test set, n = 140. All values dimensionless.

| Metric | Value | Baseline (majority) | Physics-free logistic |
|---|---:|---:|---:|
| Accuracy | 0.829 | 0.507 | 0.614 |
| ROC AUC | 0.905 | n/a | 0.695 |
| F1, no pore | 0.829 | 0.673 | 0.671 |
| F1, keyhole pore | 0.829 | 0.000 | 0.534 |

Confusion matrix (full model): TN 58, FP 13, FN 11, TP 58.
No confidence intervals are claimed: the benchmark is a single fixed-seed
synthetic draw, so repeated-seed variability is not characterised.

## Limitations

- Out-of-distribution behaviour: untested; the holdout is interpolated between
  training setpoints, not extrapolated beyond the 150--420 W / 650--1000 mm/s window.
- Known failure modes: singular Rosenthal source near the focus; no powder-scale
  stochasticity, recoil pressure or real absorption physics; label generation
  shares features with the model, so the ablation gain is partly by construction.
- The model must not be used for real part qualification, plant monitoring, or
  as evidence about AM-Bench / experimental IN718 performance.
