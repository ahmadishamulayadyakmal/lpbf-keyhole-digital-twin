# Documentation index

- `README.md` — case overview, data policy, method, locally computed results and limitations.
- `CONTRIBUTING.md` — contribution flow and evidence standard.
- `docs/model_card.md` — filled-in model card for the measured-data process-window screener.
- `docs/vv_template.md` — filled-in verification report for the Rosenthal melt-pool model.
- `data/PROVENANCE.md` — source, licence, checksums and scope of the measured dataset.
- `benchmarks/results.json` — machine-readable metrics and provenance.
- `benchmarks/dataset.csv` — parsed measured dataset with units in column names.
- `.github/workflows/ci.yml` — installs requirements, runs pytest, reproduces the benchmark.

Exact reproduction command:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/fetch_alnico.py --check
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe benchmarks/run_benchmark.py
```
