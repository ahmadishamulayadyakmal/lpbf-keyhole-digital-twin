# Keyhole porosity and in-situ defect detection in LPBF (C09)

A small, fully reproducible case study: an analytical melt-pool / energy-density
model plus an in-situ defect classifier on a **synthetic, locally generated**
benchmark. Every reported number below is computed by this repository; no
external dataset or plant measurement is bundled.

## Industrial problem

In laser powder bed fusion (LPBF) of IN718, excessive *effective* energy input
creates a vapour depression (keyhole) and entrapped pores. Post-build CT detects
the pores only after the part is built, so an in-situ classifier using process
signals and melt-pool features is needed. Keyhole instability, spatter,
denudation and absorption variation make the physics multi-scale; a full
simulation is too expensive to run inline. This repo implements the smallest
credible slice: a verified analytical melt-pool model feeding a lightweight
classifier, with a held-out-condition evaluation and an explicit ablation.

## Data (no plant data)

**All data in this repository are synthetic.** `src/lpbf_twin/data.py` generates
430 tracks deterministically (seed `20240117`) from seven process setpoints
(laser power 150--420 W, scan speed 650--1000 mm/s, hatch 0.11 mm, layer 0.04 mm).
Each track receives Gaussian jitter in power (12 W), speed (50 mm/s) and
absorption (0.10 absolute, 1 sigma), and a Bernoulli keyhole label from a
stated logit rule. The absorption jitter is intentionally amplified so the
physics ablation is identifiable; it is **not** a measured distribution.

- `benchmarks/synthetic_dataset.csv` — the full generated benchmark; column names carry units.
- `benchmarks/results.json` — every computed metric and its provenance.
- Grouped holdout: conditions 0, 1, 4, 5, 6 train; conditions 2, 3 test. The split is by
  condition family, never by random row, so no setpoint leaks across the split.
- No AM-Bench file, no CT scan, no plant sensor stream and no proprietary data are stored here.
- Any AM-Bench number found in the literature references below is **external literature**,
  not a result reproduced by this repository.

## Tool chain

1. **Physics** (`src/lpbf_twin/physics.py`): volumetric energy density
   `VED = P/(v*h*t)` in J/mm³, and the Rosenthal 3-D moving-point-source solution
   `T = T0 + (eta*P)/(2*pi*k*R) * exp(-v*(R+x)/(2*alpha))` in °C, with
   `k = 11 W/(m K)`, `alpha = 3 mm²/s`, `eta = 0.35`, `T0 = 25 °C`,
   liquidus `1330 °C`. Melt-pool trailing length and transverse width come from
   the liquidus contour.
2. **Code verification**: centred finite differences confirm
   `alpha*laplacian(T) + v*dT/dx = 0` away from the source.
3. **Classifier** (`src/lpbf_twin/classifier.py`): L2 logistic regression on
   standardised inputs with balanced class weights, trained by full-batch
   gradient descent (NumPy only, no scikit-learn).
4. **Evaluation** (`src/lpbf_twin/metrics.py`): accuracy, rank-based ROC AUC with
   tie handling, per-class F1, confusion matrix, and a majority-class baseline.
5. **Ablation**: the same classifier restricted to raw power [W] and speed [mm/s],
   i.e. with no melt-pool / energy-density features.

## Reproduce

From a clean checkout of this repository:

```bash
python -m venv .venv
# Windows:
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe benchmarks/run_benchmark.py
# Linux/macOS: use .venv/bin/python instead of .venv/Scripts/python.exe
```

The benchmark runner writes `benchmarks/results.json` and
`benchmarks/synthetic_dataset.csv`. It uses only paths relative to its own file,
so it works from any working directory (verified). Measured end-to-end wall time
including interpreter startup: 1.86 s on an AMD64 (Family 25 Model 97) Windows 11
host with 32 logical cores, Python 3.13.14 and NumPy 2.5.5. No GPU, Fortran
compiler or network access is needed. CI uses Python 3.11.

## Results (computed locally, seed 20240117)

Grouped holdout: 140 tracks from conditions 2 and 3; keyhole prevalence
49.3% (69/140). Metrics are dimensionless fractions in 0--1.

| Method | Accuracy | ROC AUC | F1 (no pore / keyhole) |
|---|---:|---:|---:|
| Physics + process features | **0.829** | **0.905** | 0.829 / 0.829 |
| Majority-class baseline (predict "no pore") | 0.507 | n/a | 0.673 / 0.000 |
| Physics-free logistic (power [W], speed [mm/s]) | 0.614 | 0.695 | 0.671 / 0.534 |

Full-model confusion matrix on the held-out conditions: TN 58, FP 13, FN 11, TP 58.
The physics features improve accuracy by 0.322 and ROC AUC by 0.210 over the
baselines. Rosenthal verification residual: 0.169 K/s against a 1 K/s
finite-difference tolerance. Worked physics example: `P = 300 W`,
`v = 800 mm/s`, `h = 0.11 mm`, `t = 0.04 mm` gives VED 85.23 J/mm³,
melt-pool width 55.9 µm and trailing length 1.16 mm.

## Journal references

- **R27** — melt-flow / pore / spatter physics (external literature; see journal dossier).
- **R28** — conduction-to-keyhole transition (external literature; see journal dossier).
- **R29** — Rosenthal analytical weld-pool solution, used here for code verification
  (external literature; see journal dossier).
- **R30** ([NIST AM-Bench](https://www.nist.gov/ambench)) — source of the public
  single-track measurement IDs **R30/Y2R15/D06** cited in the case description.
  No AM-Bench values are reproduced or claimed as local results here.
- **Y2R09** ([DOI](https://doi.org/10.1007/s40964-024-00702-0)) — high-fidelity model
  deviations, **external literature only**.
- **Y2R10** ([DOI](https://doi.org/10.1038/s41598-026-58348-7)) — digital-twin
  classifier results, **external literature only**.
- **Y2R15** ([NIST AM-Bench](https://www.nist.gov/ambench)) — challenge definition, external.
- **D06** ([NIST AM-Bench](https://www.nist.gov/ambench)) — measurement IDs and checksums, external.

## Validation & claims

- `pytest -q`: 16 tests covering physics units and PDE residual, Rosenthal
  limits, metric definitions, classifier training and reproducibility, grouped
  split integrity and end-to-end ablation.
- At least one condition family is held out from calibration; per-class F1 and
  the full confusion matrix are reported, not only the mean accuracy.
- Class imbalance is handled with balanced class weights; the held-out set is
  close to balanced (49.3% positive) to keep the majority baseline meaningful.
- One physics feature changes performance: adding melt-pool / energy-density
  features raises ROC AUC from 0.695 to 0.905.
- All numbers above are recomputed by `benchmarks/run_benchmark.py`; the
  literature references are explicitly labelled external.

## Limitations

- **The benchmark is synthetic**: labels are generated from the same physics
  features the classifier uses, so the ablation gain is partly by construction.
  It is a software demonstration, not evidence about real IN718 parts.
- The Rosenthal point source is singular at the focus and omits powder-scale
  stochasticity, recoil pressure, Marangoni flow and real absorption physics;
  the amplified absorption jitter is illustrative.
- No plant sensor stream, CT ground truth or AM-Bench measurement is reproduced;
  latency is not claimed because no inline hardware was used.
- Feature importance from this model would be association, not causation.

## Repository layout

- `src/lpbf_twin/` — physics, synthetic data, classifier, metrics and pipeline.
- `benchmarks/run_benchmark.py` — single-command reproduction; `results.json` and
  `synthetic_dataset.csv` are its outputs.
- `tests/` — pytest suite.
- `docs/model_card.md`, `docs/vv_template.md` — filled-in reporting artefacts.
- `.github/workflows/ci.yml` — installs requirements and runs pytest on push/PR.

Only open or synthetic data and published literature are used. No plant or
proprietary data are included. All artefacts are written in English.
