# Documentation index

- `README.md` — case overview, data policy, method, locally computed results and limitations.
- `CONTRIBUTING.md` — contribution flow and evidence standard.
- `docs/model_card.md` — filled-in model card for the synthetic keyhole classifier.
- `docs/vv_template.md` — filled-in verification report for the Rosenthal melt-pool model.
- `benchmarks/results.json` — machine-readable metrics and provenance.
- `benchmarks/synthetic_dataset.csv` — full generated benchmark with units in column names.
- `.github/workflows/ci.yml` — installs requirements, runs pytest, reproduces the benchmark.

Exact reproduction command:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe benchmarks/run_benchmark.py
```
