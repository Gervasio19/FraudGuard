# FraudGuard

FraudGuard is an educational portfolio project on ranking credit-card transactions by fraud risk, so that a review team with limited capacity sees the most likely frauds first. It uses the public, anonymized 2013 European card dataset (284,807 transactions over two days, 492 frauds). It is not a production system and makes no claim of operational effectiveness.

**Headline result.** On the held-out test period (52 frauds, ~6 evening hours of one day, 2013 public dataset), the champion Logistic Regression reached an average precision of 0.695 (95% interval [0.497, 0.860]) and ranked 37 of the 52 frauds (71%) into its top 50 alerts. A tuned gradient-boosting challenger was not reliably better: its average precision was +0.053 higher on the same 52 test frauds, but every pre-registered interval for that difference includes zero.

**Live results dashboard:** [https://minhduc-fraudguard.streamlit.app/](https://minhduc-fraudguard.streamlit.app/). It is read-only and built only from the committed result JSON files; the free app may take about 30 seconds to wake up.

**Status (2026-12-01): project complete.** All phases, including the Phase 5C final delivery and the Phase 5C-d results dashboard, are complete and mentor-approved. The test partition was used once and is closed. Further work is optional. Details: [docs/WORK_LOG.md](docs/WORK_LOG.md).

## Results at a glance

![Fixed-K recall](reports/figures/phase5c_fixed_k_recall.png)
*Recall at a fixed number of alerts for the frozen models on validation and test (model-generated; test, 52 frauds).*

- **Champion:** LR-10, a class-balanced Logistic Regression. It was kept because the gradient-boosting challenger (HGB-14) failed both pre-registered promotion gates on validation. This means there was not enough evidence to replace it, not that it is the better model.
- **Ceiling:** even at 500 alerts, the two models caught only 81–83% (42–43 of 52; LR-10 and HGB-14) of the test frauds. A post-hoc look (exploratory, after test results were seen) found that both models score 9 of the 52 test frauds like ordinary transactions.
- **Calibration:** on test (52 frauds), about 30% more frauds occurred than the calibrated probabilities predicted (observed / expected ≈ 1.3), as on validation, so probability thresholds would need recalibration before any use.
- **Further reading:** [docs/EXECUTIVE_SUMMARY.md](docs/EXECUTIVE_SUMMARY.md) (one page) and [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) (full report).

## Skills demonstrated

- **Leakage-aware temporal validation:**
  - a chronological 70/15/15 split with equal timestamps kept together;
  - the scaler fitted inside the pipeline;
  - the calibrator fitted on its own training holdout;
  - test rows removed by time before any label was read.
- **Pre-registration and freeze/test discipline:**
  - a protocol, champion rule and headline fixed before scoring;
  - a freeze manifest committed before the test;
  - a run-once guarded test runner with sealed labels.
- **Calibration:** Platt (sigmoid) calibration on a temporal holdout, evaluated with O/E, intercept and slope, and reliability tables, separately from ranking.
- **Uncertainty under dependence:**
  - paired circular, moving and stationary block bootstraps;
  - selection-aware repeated held-out splits for the champion decision.
- **Cost and capacity analysis with labelled assumptions:** fixed-K and real-time queue simulations and review-cost scenarios, with every assumed input marked hypothetical [H].
- **Reproducibility:** pinned environment, dataset SHA-256 check, deterministic seeds, strict-JSON results, 540 `unittest` tests, and a read-only verification command.

## Repository map

```
FraudGuard/
├── app/             read-only results dashboard (Streamlit; reads committed result JSON only)
├── data/            dataset instructions (the CSV is never committed); see data/README.md
├── docs/            final report, executive summary, protocol, phase reports, reproducibility guide
├── notebooks/       01_data_understanding.ipynb (exploration)
├── reports/         result JSON files, freeze manifest, run lock, figures/
├── src/             code: data, features, models, evaluation, analysis, reproducibility, visualization
└── tests/           unittest suite (synthetic data wherever a model is fitted)
```

## Quickstart

```bash
python3.13 -m venv .venv && source .venv/bin/activate     # Windows: py -3.13 -m venv .venv; .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# download creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) to data/raw/creditcard.csv, then:
python -m src.reproducibility.dataset          # SHA-256 check: prints OK
python -m unittest discover -s tests           # about 5 minutes
python -m src.reproducibility.verify_final     # checks the committed final-test record (reads no data)
python -m pip install -r app/requirements.txt && streamlit run app/streamlit_app.py   # results dashboard (no dataset needed)
```

The full beginner walkthrough, every command in order, the expected outputs and runtimes, and troubleshooting are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Methodology in brief

- **Split:** chronological by `Time` (train ≤ 132,928 s; validation 132,929–151,328 s; test ≥ 151,329 s). Train is divided into `T_fit` (model fitting) and `T_cal` (calibration only).
- **Features:** `V1`–`V28` and `Amount`. `Time` is used for splitting only.
- **Models:**
  - 12 Logistic Regression and 16 HistGradientBoosting configurations, compared by validation average precision on uncalibrated `decision_function` scores.
  - The Logistic Regression is the default champion. HGB replaces it only if both pre-registered gates pass: E1 (conditional block-bootstrap interval) and E2 (selection-aware held-out splits).
- **Operations [H]:** fixed-K review lists, a simulated real-time review queue with assumed capacities and SLAs, and assumed review-cost ratios. These are supporting evidence only, never champion gates.
- **Final test:** run once after the freeze manifest and the test-scope acknowledgment. The headline results were named before scoring.

## Hypothetical scenarios: mandatory disclosure

No real investigation cost, financial loss or operational capacity has been provided to this project. Every business or operational scenario therefore uses **assumed** parameters, and every artifact separates four evidence classes:

| Evidence class | Meaning | Hypothetical? |
|---|---|---|
| `observed_dataset` | Read from the dataset (rows, frauds, timestamps) | no |
| `model_generated` | Computed from fitted models and the data (AP, calibration metrics, bootstrap intervals, champion gates) | no |
| `assumed_scenario_input` | Assumed operational parameter (review-cost ratio, minutes per review, capacity, SLA) | **yes** |
| `simulated_outcome` | Computed from model results and assumed inputs (break-even ratios, costs in review units, analyst-hours) | **yes** |

Simulated savings, hypothetical costs and assumed capacities are never actual business outcomes. The rule covers result files, reports, documentation, notebooks, figures and presentations, and `tests/test_hypothetical_disclosure.py` enforces it.

## Documentation index

| Document | Content |
|---|---|
| [Live results dashboard](https://minhduc-fraudguard.streamlit.app/) | Read-only Streamlit app built from the committed result JSON files (source: `app/`) |
| [docs/EXECUTIVE_SUMMARY.md](docs/EXECUTIVE_SUMMARY.md) | One-page summary for non-specialists |
| [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) | Full final report: design, results, business interpretation [H], post-hoc analysis, limitations |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Step-by-step setup and reproduction guide |
| [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md) | Reference for every module, data flow and result file |
| [docs/phase_5a_experimental_protocol.md](docs/phase_5a_experimental_protocol.md) | Pre-registered Phase 5 protocol (Revision 4, Appendix C) |
| [docs/reports/](docs/reports/) | Phase reports (Phases 1–4 retrospective audits; Phases 5B-0 to 5B-5) |
| [docs/validation_strategy.md](docs/validation_strategy.md) | Split design, leakage controls, partition usage policy |
| [docs/business_understanding.md](docs/business_understanding.md) | Business framing |
| [docs/result_storage_policy.md](docs/result_storage_policy.md) | What is tracked in Git; result-file size limits |
| [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md), [docs/WORK_LOG.md](docs/WORK_LOG.md) | Current state, decisions and the full chronological history |
| [data/README.md](data/README.md) | Dataset source, placement and integrity |

## Project status and roadmap

1. Project initialization, business and data understanding, validation design: complete.
2. Phase 4, baselines and threshold analysis: complete, mentor-approved.
3. Phase 5A protocol and Phases 5B-0 to 5B-5 (grid, calibration, champion decision, operations, freeze manifest, final test): complete, mentor-approved. The test partition is closed.
4. Phase 5C, final delivery (final report, executive summary, documentation, figures, post-hoc missed-fraud analysis): complete, mentor-approved (2026-12-01).
5. Phase 5C-d, a read-only results dashboard (`app/`, deployed at [https://minhduc-fraudguard.streamlit.app/](https://minhduc-fraudguard.streamlit.app/)): complete, mentor-approved (2026-12-01).

**Final status: the project is complete.** Possible next steps (rolling-origin evaluation on more periods, monitoring and recalibration rules, a measured cost model) are optional and listed in the final report, Section 11.

**Out of scope:** No stored models or serving system. The read-only results dashboard (Phase 5C-d, `app/`) shows only the committed result files. Every model is refitted deterministically from code and data.

## Dataset and license note

The data is the Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset: 284,807 transactions from two days in September 2013, 492 of them fraud. `V1`–`V28` are PCA components. The dataset is used under Kaggle's terms and is never committed or redistributed by this project.
