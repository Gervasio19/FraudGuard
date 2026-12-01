# FraudGuard Reproducibility Guide

This guide takes a new user from an empty folder to verified results. Run every command **from the repository root** (the folder that contains `README.md`). Commands are given for macOS/Linux (bash or zsh); Windows (PowerShell) equivalents are shown where they differ.

**What "reproduce" means here.**
- The development stages (Phases 4 and 5B-1 to 5B-4) can be rerun and compared with the committed result files.
- The final test evaluation (Phase 5B-5) ran **once, by design**; it cannot be rerun. Section 8 shows how to verify its committed record instead.

## 1. Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.13** | Verified with 3.13.6. Other versions are not verified |
| **Git** | To clone the repository |
| **A Kaggle account** | To download the dataset (free) |
| Disk space | About 150 MB for the dataset, plus about 1 GB for the virtual environment |

## 2. Clone and create the environment

```bash
git clone https://github.com/Gervasio19/FraudGuard.git
cd FraudGuard
python3.13 -m venv .venv
source .venv/bin/activate              # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

[requirements.txt](../requirements.txt) pins NumPy 2.3.2, pandas 2.3.1, scikit-learn 1.9.1, SciPy 1.17.1, Matplotlib 3.10.5 and seaborn 0.13.2.
- **NumPy 2.3.2 matters:** seeded bootstrap draws are verified only for that version, and the Phase 5B-4/5B-5 runners stop if it differs.
- Activate `.venv` in every new terminal. If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## 3. Place the dataset

1. Download [Credit Card Fraud Detection (mlg-ulb/creditcardfraud)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle and extract `creditcard.csv` (150,828,752 bytes).
2. Put it at exactly `data/raw/creditcard.csv`, with the name in lowercase. Git ignores this file.
3. Do not open and re-save it in a spreadsheet program; that changes the bytes.

## 4. Verify the SHA-256 fingerprint

```bash
python -m src.reproducibility.dataset
```

Expected output: `OK: data/raw/creditcard.csv matches SHA-256 76274b69…`. The command reads the file's bytes only, never its rows.

| Output | Exit code | Meaning and fix |
|---|---|---|
| `OK` | 0 | Identical to the project's copy |
| `MISSING` | 1 | No file at `data/raw/creditcard.csv`; check the name and location |
| `MISMATCH` | 2 | A different or modified file; download it again |

You can also check by hand. The expected value is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`:
- macOS/Linux: `shasum -a 256 data/raw/creditcard.csv`
- PowerShell: `Get-FileHash data\raw\creditcard.csv -Algorithm SHA256`

## 5. Run the tests (about 5 minutes)

```bash
python -m unittest discover -s tests
```

- **Expected:** `Ran 540 tests … OK`. The suite uses the built-in `unittest`; pytest is not needed.
- **Without the dataset**, the real-data test classes are reported as skipped.
- **Without Streamlit**, the four dashboard smoke tests are skipped. Install it with `python -m pip install -r app/requirements.txt` (Section 9).
- Every test that fits a model on purpose uses small synthetic data. The real-data tests only check partition counts and refit the Phase 4 model against its committed result.

## 6. Rerun the development stages, in order

Each runner checks the dataset fingerprint, removes the test rows by `Time` before reading any label, and writes one JSON file. **Write to a scratch folder** with `--output` (and `--figures-dir` where offered), then compare with the committed file. Without `--output`, a runner overwrites the committed result.

```bash
mkdir -p /tmp/fg
python -m src.models.run_baselines          --output /tmp/fg/phase4b.json       # ~4 s
python -m src.models.run_threshold_analysis --output /tmp/fg/phase4c.json       # ~3 s
python -m src.models.run_phase5b1           --output /tmp/fg/phase5b1.json      # ~7 s
python -m src.models.run_phase5b2           --output /tmp/fg/phase5b2.json      # ~1 min
python -m src.models.run_phase5b2_grid      --output /tmp/fg/grid.json          # ~4 min
python -m src.models.run_phase5b3           --output /tmp/fg/phase5b3.json --figures-dir /tmp/fg   # ~8 min
python -m src.models.run_phase5b4           --output /tmp/fg/phase5b4.json --figures-dir /tmp/fg   # ~3.5 min
```

| Committed file | Stage | Expected after a rerun in the pinned environment |
|---|---|---|
| `reports/phase4b_baseline_results.json` | Phase 4b baselines | identical (verified 2026-12-01) |
| `reports/phase4c_threshold_results.json` | Phase 4c thresholds (9.1 MB, a documented exception to the 5 MB target) | byte-identical (verified 2026-12-01) |
| `reports/phase5b1_results.json` | `T_fit`/`T_cal`, E2 usability, Phase 4 continuity | identical apart from `provenance` |
| `reports/phase5b2_results.json`, `phase5b2_grid_results.json` | Experiments E0–E3; the 28-configuration grid | identical apart from `provenance` and `runtime_seconds` |
| `reports/phase5b3_results.json` | Calibration, E1/E2, champion decision | identical apart from `provenance`, `runtime_seconds` and figure paths |
| `reports/phase5b4_results.json` | Queue, per-R thresholds [H], W1 → W2 replay | identical apart from `provenance`, `runtime_seconds` and figure paths |

To compare while ignoring run-specific fields:

```bash
python - <<'EOF'
import json
a = json.load(open("/tmp/fg/phase5b3.json")); b = json.load(open("reports/phase5b3_results.json"))
for d in (a, b):
    d.pop("runtime_seconds", None); d.pop("provenance", None); d.pop("figures", None)
print("identical" if a == b else "DIFFERENT")
EOF
```

`provenance` records the Git commit and environment, so it differs between machines. Metric values are expected to be identical only with the pinned package versions.

## 7. Phase 5C outputs (post-hoc analysis and figures)

```bash
python -m src.analysis.phase5c_missed_frauds --output /tmp/fg/posthoc.json      # ~15 s
python -m src.visualization.phase5c_figures                                     # seconds; rewrites reports/figures/phase5c_*.png
```

- **The post-hoc analysis is labelled "post-hoc, exploratory, after test results were seen".** It recomputes the frozen pipeline and passes a verification gate before it reads any test label:
  - the refit gate;
  - the rebuilt label-free stage equal to the committed one;
  - the test AP and TP@K reproduced exactly.
- It stops on any mismatch. It never changes the run lock, the manifest or the final results.
- The figure command builds the four `phase5c_*` figures from the committed JSON files only.

## 8. The final test evaluation (run once; verify, do not rerun)

The guarded runner `python -m src.models.run_phase5b5_test` executed once on 2026-12-01 and **refuses to run again**, because `reports/phase5_final_test_results.json` and a completed run lock exist. This is intentional: rerunning would turn the test set into a development set. To check the committed record without reading any data:

```bash
python -m src.reproducibility.verify_final
```

Expected: `OK: manifest valid and acknowledged; one completed run; label-free stage, final results and manifest hashes consistent.` It checks:
- the freeze manifest (`reports/phase5_freeze_manifest.json`) is valid and acknowledged;
- the run lock (`reports/phase5b5_run_lock.json`) records one attempt: started → label_free_done → labels_joined → completed;
- the SHA-256 of the label-free stage, the final results and the manifest match the lock and the results.

## 9. The results dashboard (Phase 5C-d)

A read-only Streamlit app that shows the committed results. It reads only four result JSON files (no dataset, no models, no rescoring), so it works without `data/raw/creditcard.csv`.

```bash
python -m pip install -r app/requirements.txt    # Streamlit 1.67.0 (needs Python 3.11 or newer)
streamlit run app/streamlit_app.py               # opens http://localhost:8501
```

- **Pages:** Overview, Fixed-K explorer, Operations [H], Calibration, Missed frauds (post-hoc). Stop the app with Ctrl+C.
- **Python version for deployment: 3.13.** Streamlit Community Cloud offers every Python version that still receives security updates (checked 2026-12-01), so 3.13 is available, and it matches the project's verified 3.13.6. The dashboard's own code uses only the standard library plus Streamlit, so another supported version would also work.
- **Deploying on Streamlit Community Cloud** (free; the repository is public):
  1. Sign in at share.streamlit.io with GitHub and allow access to the repository.
  2. **Create app** → **Deploy a public app from GitHub**. Repository `Gervasio19/FraudGuard`, branch `main`, main file path `app/streamlit_app.py`.
  3. **Advanced settings:** Python 3.13. No secrets are needed.
  4. Optionally choose a custom subdomain, then **Deploy**. The first build takes a few minutes; the app redeploys on every push to `main`.
  5. To change the Python version later, delete the app and deploy it again (the Cloud cannot change it in place).
- Free apps sleep when idle and wake on the first visit.

## 10. Record your environment (optional)

```bash
python -m src.reproducibility.manifest environment --output /tmp/fg/environment_manifest.json
```

It records your Python and package versions, the dataset fingerprint status, the Git commit and the frozen seeds, without absolute paths.

## 11. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | You are not in the repository root, or you ran a file directly. `cd` to the root and use `python -m src....` |
| `ModuleNotFoundError: No module named 'pandas'` | The virtual environment is not active, or the install failed. Activate it and reinstall |
| `pip` tries to compile packages from source | Your Python is probably not 3.13 |
| `MISSING` / `MISMATCH` from the dataset check | Wrong name or location, or a modified file. See Section 4 |
| `HARD STOP: NumPy … found` | Install the pinned NumPy 2.3.2 (`pip install -r requirements.txt`) |
| Many tests reported as skipped | The dataset is missing; add it to run the real-data tests |
| `REFUSED: … result_exists` from the test runner | Expected: the final test ran once. Use Section 8 |
| `ModuleNotFoundError: No module named 'streamlit'` | Run `python -m pip install -r app/requirements.txt` in the active environment |
| The dashboard shows "Result file missing" | A file in `reports/` was moved or deleted; restore it with `git checkout -- reports/` |
| Results differ slightly from the committed JSON | Check the fingerprint and the package versions; other library versions can change numerical results |
