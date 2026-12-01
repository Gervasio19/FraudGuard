# FraudGuard Project Context

## Verified repository facts

- FraudGuard is an educational credit-card fraud detection project.
- **Final project status (2026-12-01): COMPLETE.** All phases are mentor-approved. The last phase, **Phase 5C-d (read-only results dashboard): COMPLETED — MENTOR APPROVED (2026-12-01)**, is a Streamlit app in `app/` (five pages; reads only four committed result files; Streamlit 1.67.0; Python 3.13) deployed at https://minhduc-fraudguard.streamlit.app/. 540 tests. The test partition is closed; champion LR-10. Any further work is optional (final report, Section 11).
  - *Superseded (2026-12-01, on mentor approval):* Phase 5C-d TECHNICALLY COMPLETED — MENTOR REVIEW PENDING; not yet deployed.
- *Previous project phase:* **Phase 5C (final portfolio delivery): COMPLETED — MENTOR APPROVED (2026-12-01).** Mentor findings: the documentation set is complete and consistent; the post-hoc analysis is correctly gated and labelled, and its 9-of-52 pattern (4 of 56 on validation) is a data/feature limitation stated without generalisation. Approval follow-up: README readability fix (context rule revised: full scope once, then the short tag "test" plus the fraud count) and status updates. Optional follow-up approved by the owner: **Phase 5C-d, a read-only results dashboard** (reads committed result JSON only); plan first. Delivered in 5C: final report, executive summary, reproducibility guide, README rewrite, technical documentation refresh, four figures, the post-hoc missed-fraud analysis (post-hoc, exploratory, after test results were seen; 9 of 52 test frauds missed by both models at K = 500) and a delivery consistency test. 529 tests. The test partition stays closed; no frozen decision or result changed.
- *Previous project phase:* **Phase 5B-5 (protocol steps 9–11: freeze manifest, test-scope acknowledgment, final test evaluation): COMPLETED — MENTOR APPROVED (2026-12-01).** The test partition is closed: never re-scored for development, tuning, model or threshold changes. Final findings carried into Phase 5C: recall ceiling about 81% (about 10 frauds score like normal traffic); LR-10 and HGB-14 within 1–2 frauds; O/E ≈ 1.3 (CBB excludes 1); test alert volume below validation (partly lower traffic).
  - *Superseded (2026-12-01, on mentor approval):* TECHNICALLY COMPLETED — MENTOR REVIEW PENDING (2026-12-01). Commits `ca103cf` (runner), `e270220` (manifest), `d84c447` (acknowledgment); the single guarded test run completed on its first attempt with no deviation. Final (test, 52 frauds): LR-10 AP 0.695 [CBB 15 min 0.497–0.860]; P@50 0.74, R@50 0.71; P@100 0.41, R@100 0.79; ΔAP (HGB − LR) +0.053 with every CBB {10, 15, 30} interval containing 0. **The champion is unchanged: LR-10** (test never feeds back). Report: `docs/reports/PHASE_5B_5_REPORT.md`. 515/515 tests.
- *Previous project phase:* **Phase 5B-5a + 5B-5b (guarded test runner, freeze-manifest schema 2, frozen manifest; protocol step 9): TECHNICALLY COMPLETED — MENTOR REVIEW PENDING (2026-12-01).** Code in `ca103cf`; frozen manifest `reports/phase5_freeze_manifest.json` (code commit `ca103cf`, acknowledgment fields empty per D2). 515/515 tests. No test row has been scored or labelled. The test plan (decisions D1–D12, including the D11 headline and the D12 failed-run rule) is frozen in the manifest.
- *Previous project phase:* **Phase 5B-4: completion of protocol step 5 (time-based queue, bucketed top-k, per-R thresholds) and the W1 → W2 decision replay (step 8): COMPLETED — MENTOR APPROVED (2026-12-01).** Implementation in `90cbe1a` (part A) and `14a5905` (part B, report, docs); technical closure in `c69d89e`; **461/461 tests** pass; reproducibility verified.
  - *Superseded (2026-12-01, on mentor approval):* "TECHNICALLY COMPLETED — MENTOR REVIEW PENDING … Formal mentor approval is pending and not claimed."
  - Mentor role: from 2026-12-01 held by Claude (claude.ai project chat), handed over from ChatGPT by the project owner (WORK_LOG).
  - The four conventions not pre-registered in the protocol are **approved** (report Section 10): matched-budget K = queue slots; partial-bucket proration; the leave-one-out definitions; the per-replicate regret definition. *(Superseded: pending mentor review.)*
  - **Carry-forward to Phase 5B-5 (report on test, do not tune):** alert-volume drift at frozen thresholds, especially at small K; unstable LR configuration selection; under-prediction (O/E ≈ 1.2–1.3) and the Bayes-vs-empirical threshold gap; LR-10 and HGB-14 operationally within one fraud of each other (report Section 11).
  - Development results on validation only; no test row was fitted, scored or used. **The champion is unchanged: LR-10**, quoted read-only from Phase 5B-3; no 5B-4 output can change it.
  - Part A (all capacities, SLAs and R are hypothetical [H]): LR-10 and HGB-14 are within one fraud of each other in every queue scenario; the time constraint costs 3–6 frauds only at c = 10 reviews/hour. Bayes (p\* = 1/R) and empirical cost thresholds are recorded per R as inputs to the later freeze manifest.
  - Part B, the temporal-transfer diagnostic (does not affect the champion): W1 selects LR-12 and HGB-14; Q1 AP on W2 0.892 [Q3 0.798–0.969] and 0.916 [0.812–0.976]; no AP or cost regret is material; the replay champion is LR (same family as LR-10, different configuration). It checks the W1-trained procedure, not the full-validation champion.
  - Owner decisions D2 (Q3 per family; a documented interpretation of protocol Section 10.3) and D3 (empirical cost-threshold rule) are recorded below under "Phase 5B-4 decisions".
  - Report: `docs/reports/PHASE_5B_4_REPORT.md`; results: `reports/phase5b4_results.json`; figures: `reports/figures/phase5b4_*.png`.
- *Previous phase:* **Phase 5B-3: calibration, criteria E1 and E2, and the champion decision (protocol Section 4.2 steps 4, 6, 7 and the fixed-K part of step 5): COMPLETED — MENTOR APPROVED (2026-11-22).**
  - Mentor review completed and **approved on 2026-11-22**, based on the technical completion report. No unresolved technical blocker was identified. LR-10 remains the champion. No further Phase 5B-3 implementation work is required.
  - Technical completion: implementation done; 421/421 tests pass; a repeat run reproduced the results file exactly (except wall-clock runtimes) and the figures byte for byte; committed in `7b1b12f` ("Complete 5B-3 calibration and champion selection", 2026-11-15) and pushed to `main`.
  - Documentation closure recorded in `5cb25ba` ("docs: close Phase 5B-3 technical completion").
  - *Superseded (2026-11-22, on mentor approval):* "TECHNICALLY COMPLETED — MENTOR REVIEW PENDING"; "Formal approval: pending … Phase 5B-3 is not mentor-approved until the mentor says so."
  - *Superseded (2026-11-22):* "implemented and awaiting mentor review (2026-11-14); not committed".
  - Champion: **LR-10**. E1 fails (CBB lower bounds −0.0098 / −0.0105 / −0.0092 at 10 / 15 / 30 min) and E2 fails (split-stability frequency 77.2% < 90%). LR is retained for lack of sufficient evidence, not because it is better.
  - Both sigmoid calibrators are valid; both models under-predict on validation (O/E 1.22 and 1.31). Calibration and practical relevance are supporting evidence only (mentor decision D1).
  - Report: `docs/reports/PHASE_5B_3_REPORT.md`; results: `reports/phase5b3_results.json`; figures: `reports/figures/phase5b3_*.png`.
- *Previous phase:* **Phase 5B-2 (parts I and II) is committed in `e4f60ee`** ("Complete Phase 5B-2"; verified as HEAD on 2026-11-14). *(Corrected 2026-11-14: the status below, written before that commit, said "awaiting mentor review; not committed".)*
- *Historical (end of Phase 5B-2 part II):* Phase 5B-2 part II: protocol Section 4.2 step 2, implemented and awaiting mentor review (2026-11-11); not committed.
  - All 28 frozen configurations were fitted once on `T_fit`, and `T_cal` and validation were scored once each.
  - Step-3 candidates under the Section 5.4 rule: **LR-10** (C = 1, balanced; validation AP 0.8536) and **HGB-14** (0.1 / 31 / 20 / balanced; 0.8686).
  - Results: `reports/phase5b2_grid_results.json`; report: `docs/reports/PHASE_5B_2_REPORT.md`, Part II.
  - *Superseded by Phase 5B-3 (2026-11-14):* "No calibration, criterion E1/E2 statistic, champion decision or test evaluation has been run." Calibration, E1, E2 and the champion decision now exist; no test evaluation has been run.
- *Part I of Phase 5B-2, mentor-approved with a scope clarification (E0 and experiment E2 protocol-aligned; E1 and E3 exploratory deviations only, never influencing champion selection):* controlled experiments E0–E3 (LR / HGB × baseline features / + `log1p(Amount)`). Implemented and awaiting mentor review (2026-11-11); not committed.** Report: `docs/reports/PHASE_5B_2_REPORT.md`; results: `reports/phase5b2_results.json`. One a-priori HGB grid point was fitted. No hyperparameter grid, selection, calibrator, criterion E1/E2 statistic or test evaluation has been run. `log1p(Amount)` (E1, E3) is a logged, owner-instructed exploratory deviation from protocol Section 5.5, outside the champion pathway.
  - *Previous phase:* Phase 5B-1 (E2 usability, `T_fit`/`T_cal` partition helper, three-track Phase 4 continuity), committed in `aa4e63a`. Report: `docs/reports/PHASE_5B_1_REPORT.md`; results: `reports/phase5b1_results.json`.
  - *Previous phase:* **Phase 5B-0 — protocol and documentation remediation and reproducibility infrastructure, complete and mentor-approved (2026-11-11).** Phase 5B-0 is committed: implementation in `7c4edcd` (`7c4edcdc400b1f4332c7d961f845662f65685ea9`), environment manifest in `aa67802` (`aa67802353f3646e7b5eb53237f3da8e8d263626`); see `git log` for the current push state.
  - **Phase 5A** (experimental protocol) is approved by the project owner and closed (2026-11-09). The approved protocol is `docs/phase_5a_experimental_protocol.md`, Revision 4 plus closure, committed in `9b6d8e8` (originally `760ccc3`; renamed by the 2026-11-11 attribution rewrite, files identical; see WORK_LOG).
  - Phase 5B-0 adds the implementation clarification addendum (protocol Appendix C), frozen settings, the ranking-score interface, the E2 block and buffer convention, reproducibility tooling and the onboarding documentation. See `docs/reports/PHASE_5B_0_COMPLETION_REPORT.md`.
  - *Superseded by Phase 5B-1 (2026-11-11):* "No Phase 5 model has been fitted or scored, and no Phase 5 experiment or result exists." Phase 5B-1 fitted one model, the Phase 4 configuration on `T_fit`, for the continuity comparison only.
  - Earlier status: the Phase 5 design briefing was approved on 2026-11-08 (committed in `a84f94a`, originally `4c463f4`); see "Approved Phase 5 design decisions" below.
- Phase 4 — Model Development & Evaluation is complete and mentor-approved (2026-11-08). Phase 4a (chronological partitioning) is committed in `37d4521`. Phase 4b (baseline modeling) is committed in `4b5b94b`, and the Phase 4c specification treats it as a completed prerequisite. **Phase 4c (threshold analysis and temporal stability) is approved and complete, committed and pushed in `cffc32c`.** The retrospective documentation remediation of Phases 1–4 was completed on 2026-11-08: Phase 1 is committed in `0459921`, the Phase 2 report in `9b52a8a`, and the Phase 3 report in `ac178c3`. The Phase 4c completion work (common-reference comparison) and the Phase 4 retrospective report are committed in `1f510f7` (the Phase 4 completion commit).
- Documentation: `README.md` (overview and usage), this file (architecture and methodology), `docs/WORK_LOG.md` (chronological history and experiment results), `docs/TECHNICAL_DOCUMENTATION.md` (component reference), and `docs/FINAL_REPORT.md` (pending placeholder). Topic documents: `docs/business_understanding.md` and `docs/validation_strategy.md`. Phase 5 protocol: `docs/phase_5a_experimental_protocol.md` (Revision 4; Appendix C = Phase 5B-0 clarifications). Policies and templates: `docs/result_storage_policy.md`, `docs/templates/phase5_freeze_manifest.template.json`. Dataset instructions: `data/README.md`. Retrospective phase reports: `docs/reports/` (Phase 1: `docs/reports/phase1_foundation.md`; Phase 2: `docs/reports/phase2_data_understanding.md`; Phase 3: `docs/reports/phase3_data_splitting.md`; Phase 4: `docs/reports/phase4_model_development.md`, committed in `1f510f7`; Phase 5B-0: `docs/reports/PHASE_5B_0_COMPLETION_REPORT.md`).
- Data documentation expects `data/raw/creditcard.csv`. Raw data is ignored by Git and must remain unchanged.
- Requirements (Phase 5B-0): `requirements.txt` pins NumPy 2.3.2, pandas 2.3.1, scikit-learn 1.9.1, SciPy 1.17.1, Matplotlib 3.10.5 and seaborn 0.13.2. `requirements-notebook.txt` (optional) adds ipykernel 7.1.0 and an unpinned `jupyter` front end. *Superseded:* the earlier unpinned list included `jupyter`, which is not installed in the verified environment.
- Tests run from the repository root with `python -m unittest discover -s tests -v`, using the activated project environment. They use the standard-library `unittest`; pytest is not installed or required. Setup for new users: `README.md`, "Getting started".
- Verified environment: Python 3.13.6 with the pinned versions above, recorded in `reports/environment_manifest.json`. It is the original developer's local environment, which must not be modified. Other environments are not verified.

## Architecture (as of Phase 5B-2)

| Concern | Module |
|---|---|
| Dataset column roles | `src/config.py`: `DatasetConfig` and the `CREDITCARD` instance |
| Chronological split (primary) | `src/data/split.py` (Phase 4a, unchanged) |
| Stratified random split with duplicate groups kept together (secondary) | `src/data/random_split.py` |
| Preprocessing | `src/features/preprocessing.py`: `StandardScaler` inside the model pipeline |
| Baseline models | `src/models/baselines.py` |
| Metrics | `src/evaluation/metrics.py` |
| Train/evaluate runner | `src/models/experiment.py` (`fit_and_score`, `fit_and_evaluate`); CLI `python -m src.models.run_baselines` |
| Threshold analysis (Phase 4c) | `src/evaluation/threshold.py`; validation time windows in `src/data/temporal_windows.py`; CLI `python -m src.models.run_threshold_analysis` |
| Frozen Phase 5 settings (Phase 5B-0) | `src/models/phase5_settings.py`: seeds, partitions, grids and protocol constants; declarations only |
| Ranking-score interface (Phase 5B-0) | `src/models/ranking_score.py`: `decision_function` score, Section 9.2 ordering key, Platt sign mapping, constancy guard |
| E2 blocks and buffer (Phase 5B-0) | `src/data/validation_blocks.py` |
| `T_fit`/`T_cal` sub-partitions (Phase 5B-1) | `src/data/train_subpartitions.py`: frozen boundary 112,553 \| 112,555; train rows only; integrity and estimability checks |
| E2 usable-split count (Phase 5B-1) | `src/evaluation/e2_usability.py`: validation timestamps and labels only; frozen rules (≥ 10 held-out frauds; ≥ 1,000 usable splits) |
| Phase 4 continuity (Phase 5B-1) | `src/models/phase4_continuity.py`: three score tracks with a required `score_representation`; CLI `python -m src.models.run_phase5b1` |
| `log1p(Amount)` feature (Phase 5B-2) | `src/features/amount_transform.py`: stateless, row-wise; appends `log1p_Amount`, keeps `Amount`; refuses negative or non-finite amounts |
| Fixed-K capacity metrics (Phase 5B-2) | `src/evaluation/capacity.py`: Precision@K, Recall@K, TP/FP, oracle ceiling, Section 9.2 tie-break and boundary-tie report |
| Experiments E0–E3 (Phase 5B-2) | `src/models/phase5b2_experiments.py`: definitions, the a-priori HGB grid point, fitting on `T_fit`, tracks A/B/C with a required `score_representation`, held-out-half stability (descriptive, not criterion E2); CLI `python -m src.models.run_phase5b2` |
| 28-configuration grid (Phase 5B-2, protocol 4.2 step 2) | `src/models/phase5_grid.py`: frozen grid enumeration, builders, single `T_fit` fit with `T_cal` and validation scoring, Section 5.4 selection rule; CLI `python -m src.models.run_phase5b2_grid` (`compute_grid` returns the in-memory score cache) |
| Evidence classes and hypothetical disclosure (Phase 5B-3) | `src/evaluation/evidence_labels.py`: four evidence classes, disclosure text, result and documentation checks |
| Block bootstrap (Phase 5B-3) | `src/evaluation/block_bootstrap.py`: CBB / MBB / stationary replicate weights, weighted AP and TP@K, paired bootstrap, jackknife, dependence diagnostic |
| Calibration (Phase 5B-3) | `src/evaluation/calibration.py`: Platt fit with public APIs only, technical-failure rule, Section 6.5 metrics and reliability tables, bootstraps (A) and (B), isotonic sensitivity |
| Criterion E2 (Phase 5B-3) | `src/evaluation/e2_stability.py`: re-selection among the 28 cached score vectors on each selection half; frozen gate |
| Champion rule (Phase 5B-3) | `src/models/phase5b3_champion.py`: `e1_gate`; `champion_decision(e1, e2)` takes the two gate records only |
| Practical relevance (Phase 5B-3) | `src/evaluation/practical.py`: ΔTP@K at equal alert volume (model-generated); break-even, R-grid sensitivity and analyst-hours (hypothetical) |
| Figures (Phase 5B-3) | `src/visualization/phase5b3_figures.py`: reliability diagrams; labelled scenario figure |
| Phase 5B-3 runner | `src/models/run_phase5b3.py`; CLI `python -m src.models.run_phase5b3` |
| Reproducibility (Phase 5B-0) | `src/reproducibility/dataset.py` (fingerprint check); `src/reproducibility/manifest.py` (environment manifest, freeze-manifest template, result-size policy) |

Both splits return the same ordered categorical `train`/`validation`/`test` labels, so they plug into the same runner. Preprocessing lives inside each scikit-learn `Pipeline`, so `fit` on the training rows is the only place any statistic is learned. The runner refuses to evaluate on the test partition. Phase 4c fits once, scores validation once, and reuses those scores for every threshold and window analysis. Details: `docs/TECHNICAL_DOCUMENTATION.md`.

## Confirmed validation decisions

- Primary validation: chronological 70/15/15, with all rows sharing a timestamp assigned together.
- Train: `Time` 0–132928; 199,364 rows; 384 frauds.
- Validation: `Time` 132929–151328; 42,722 rows; 56 frauds.
- Test: `Time` 151329–172792; 42,721 rows; 52 frauds.
- Keep all duplicate records. Identical feature groups must remain within a single partition. The inspected data had 773 repeated feature groups, 1,081 excess rows, consistent labels, and zero groups crossing the confirmed chronological partitions.
  - *Retrospective qualification (Phase 3 audit, 2026-11-08; report committed in `ac178c3`):* this duplicate key is all columns except `Class`, so it includes `Time`. Because the chronological split is a function of `Time`, zero crossing groups holds by construction and is not independent evidence. Over the model inputs (`V1`–`V28` + `Amount`), 1,335 groups cross the chronological partitions and 2,391 cross the random split. All are non-fraud with consistent labels. They are documented as potential leakage of unmeasured effect, not as leakage or future-data contamination. The decision itself is unchanged. See `docs/reports/phase3_data_splitting.md`, Section 5.
  - *Disclosure:* test fraud counts were known during Phase 3 design. The boundary rule uses only row counts per timestamp, and no model or threshold has been selected on test performance (Phase 3 report, Section 3.4).
- Secondary benchmark: a stratified random split that keeps duplicate feature groups together. It is reported separately and never pooled with chronological results.
- No classification threshold is selected. *Refined in Phase 4c (per the mentor's specification):* F1-maximizing thresholds are now selected on validation data as an **analytical evaluation**. No operational or production threshold has been selected; that still requires agreed costs and review capacity.
- **Partition usage policy** (updated 2026-11-08 to match the approved methodology; it replaces an earlier blanket rule against using validation or test outcomes to select models, thresholds or hyperparameters):
  - **Train:** model fitting and training-related operations. Preprocessing is fitted on training data only.
  - **Validation:** may be used for model selection, hyperparameter tuning, threshold selection and calibration decisions, following the approved Phase 5 protocol. Results selected on validation are development results, not independent performance estimates.
  - **Test:** reserved for final evaluation, after model selection, threshold selection and calibration decisions are frozen. Test outcomes must not influence later model development or selection.

## Approved Phase 4b decisions (mentor approval, 2026-11-07)

These were proposed in the Phase 4b implementation report and approved by the project mentor. They are now project methodology.

1. **Raw `Time` is excluded from the baseline model features.** `Time` is still used for chronological splitting and duplicate grouping. Reason: raw `Time` is elapsed seconds within this specific 48-hour dataset, and the chronological validation period lies entirely outside the training time range. This is *not* a claim that temporal information has no predictive value. Temporal feature engineering (for example, derived time-of-day features) remains a possible future research direction. The baseline features are `V1`–`V28` and `Amount`.
2. **Stratified random split (secondary benchmark):**
   - 70/15/15 train/validation/test, `random_state=42`, stratified by the target class.
   - Duplicate groups are defined by all columns except `Class` and never cross partitions.
   - All original rows are preserved; no raw duplicates are removed.
   - Chronological splitting remains the primary evaluation strategy.
3. **Default 0.5 rule for diagnostic reporting only.**
   - Average precision and ROC-AUC are *ranking metrics*, computed from predicted probabilities.
   - Precision, recall and the confusion matrix are *diagnostic metrics* at each estimator's default `predict()` rule: probability strictly greater than 0.5 for Logistic Regression (scikit-learn's binary `predict` flags a row when its decision function is > 0; no validation score equals exactly 0.5, so the counts are the same under ≥), and always the majority class for the majority baseline.
   - 0.5 is not an optimal or production threshold, and no threshold has been selected.

Phase 4b results are recorded in `docs/WORK_LOG.md` and `reports/phase4b_baseline_results.json`.

## Phase 4c methodology (mentor specification, 2026-11-08)

- **Model and data:** the balanced Logistic Regression only, on the chronological split only. It is trained once on train and scored once on validation with `predict_proba`. The test set is never scored, and the random split is not used for thresholds.
- **Threshold candidates:** every unique validation score. The rule `score >= threshold` is inclusive.
- **Selection:** maximize F1, breaking ties by the lowest threshold. This is an evaluation convention.
- **Full-validation optimum:** a retrospective diagnostic, not an independently validated threshold.
- **Temporal stability:** validation is split into two consecutive windows of about 50% of rows each. The boundary is the one between unique timestamps that minimizes the size imbalance (the earlier boundary on ties), so equal timestamps stay together. The Window 1 max-F1 threshold is frozen and applied unchanged to Window 2, and compared with Window 2's retrospective optimum.
- **Common-reference comparison (descriptive, approved in the Phase 4c design discussion; implemented 2026-11-08):** a separate experiment from the transfer above. The fixed threshold 0.5 and the full-validation max-F1 threshold are each applied independently to Window 1 and Window 2, using the same scores and the inclusive `>=` rule. The full-validation threshold is retrospective, because it was selected using the labels of both windows. Output key `common_reference_thresholds` in `reports/phase4c_threshold_results.json`.
- **Interpretation limits:** 56 validation frauds (23 / 33 per window); the dataset covers about 48 hours; balanced-weighted probabilities are uncalibrated and saturate near 1.0; F1 is not a cost function. Results are in `docs/WORK_LOG.md` and `reports/phase4c_threshold_results.json`.

## Approved Phase 5 design decisions (methodology briefing, recorded 2026-11-08)

> **Status: approved design, now fully specified by the approved protocol** (`docs/phase_5a_experimental_protocol.md`, Revision 4, closed 2026-11-09; clarifications in Appendix C, 2026-11-11). No Phase 5 experiment has been run and no Phase 5 result exists. The briefing's full text is not stored in this repository; this section records the briefing-level decisions. Where the protocol refines them, the protocol governs.
>
> *Superseded (2026-11-09):* the list formerly headed "Awaiting detailed specification" is now specified in the protocol:
> - K values for fixed-K capacity: Section 9.2.
> - The time-based capacity definition: Section 9.3.
> - Cost ratios: Section 8.2.
> - Block length: Sections 7.2 and 7.4.
> - Hyperparameter search space: Section 5.
> - Calibration holdout: Section 6.2 (C-A).
>
> The final decisions are in Section 13.0.

- **Validation design**
  - A temporal validation and tuning protocol.
  - A validation and test-set usage policy.
  - Window 1 → Window 2 transfer evaluation (the Phase 4c temporal windows).
- **Models**
  - HistGradientBoosting is the challenger model. The Phase 4 balanced Logistic Regression is the existing baseline.
  - Champion rule (protocol Section 4.3, Section 13.0):
    - Logistic Regression is the default champion.
    - HGB replaces it only if both E1 and E2 pass.
    - If E2 has fewer than 1,000 usable splits of 2,000, it is not estimable and Logistic Regression is retained.
- **Calibration**
  - Model calibration is part of Phase 5.
  - A temporal calibration holdout has priority (protocol Section 6, C-A: the last ~20% of train, sigmoid).
  - *Superseded by the approved protocol (decision #1b, Section 13.0):* the briefing's "ensemble investigation is the fallback, if needed" no longer applies.
    - On a technical calibration failure, the affected model uses its **uncalibrated scores**. That is the safe alternative.
    - The cross-fitted ensemble (C-F) is a **retrospective sensitivity analysis only**: never a calibration fallback and never primary evidence.
    - Calibration status is decided separately for each model.
- **Statistical comparison**
  - Paired bootstrap evaluation.
  - Temporal-block bootstrap for the online queue evaluation, when feasible. Otherwise: point estimates with sensitivity analysis.
- **Operational evaluation** (every capacity, SLA and cost value below is a **hypothetical** scenario input, not an observed fact; see "Mandatory hypothetical-scenario disclosure")
  - Use case: the Analyst Review Queue (see `docs/business_understanding.md`).
  - Cost-sensitive evaluation with break-even analysis.
  - Review capacity is evaluated both as fixed-K capacity and as time-based capacity.
  - Precision@K and Recall@K.
  - SLA scenarios of 1 hour, 2 hours and 4 hours.

The existing rules still apply: the test partition stays untouched until final evaluation, and the test-partition scope (below) must be acknowledged before it is used. The Phase 1–4 results above are unchanged.

## Phase 5B-4 decisions (project owner, 2026-12-01)

Approved with the Phase 5B-4 scope. All capacity, SLA and R values they refer to are hypothetical [H].

- **D2 — Q3 separately per family** (a documented interpretation of protocol Section 10.3, not a design change): B = 2,000 stratified i.i.d. resamples of W1 and W2, drawn independently, with a fresh `default_rng(0)` per analysis; in each replicate the family's hyperparameters and thresholds are re-selected on the W1 resample and measured on the W2 resample. The replay champion is computed once, outside Q3 (B = 2,000). Q3 covers AP, cost per hour per R and threshold precision / recall / alerts. Queue metrics on W2: point estimates with leave-one-15-min-block-out and leave-one-burst-out ranges (burst = consecutive frauds with gaps ≤ 300 s). A 10-min block version (16 units per window) is a sensitivity for AP and cost only.
- **D3 — empirical cost-minimizing threshold:** candidates are every unique score on the selection rows plus "review none"; inclusive `score >= t`; cost ties go to the higher threshold (fewer alerts). Used in part A (validation) and in the replay (W1).
- **Replay rules (scope):** windows from the unchanged `split_two_time_windows`; no refitting (28 cached score vectors, 28 `T_cal` calibrators); every decision on W1 only; replay outputs under the separate key `temporal_transfer_diagnostic`; W2 label-flip and champion-isolation checks are hard stops.

## Mandatory hypothetical-scenario disclosure (project-wide, mentor decision 2026-11-14)

Every business or operational scenario in this project uses **assumed** parameters. No real investigation cost, financial loss or operational capacity has been provided. Every artifact therefore separates four evidence classes:

| Evidence class | Meaning | Hypothetical? |
|---|---|---|
| `observed_dataset` | Read from the dataset: rows, frauds, timestamps, amounts | no |
| `model_generated` | Computed from fitted models and the data: scores, AP, calibration metrics, bootstrap intervals, the champion gates | no |
| `assumed_scenario_input` | An assumed operational parameter: review-cost ratio R, minutes per review, review capacity, SLA | **yes** |
| `simulated_outcome` | Computed from model results and assumed inputs: break-even ratios, costs in review units, analyst-hours | **yes** |

Simulated savings, hypothetical costs and assumed capacities are never actual business outcomes and must not be presented as such.

- **Where it applies:** README, this file, technical documentation, experiment and business reports, notebooks, the final report, figures and any presentation.
- **How it is enforced:** result blocks carry an `evidence_class`; `require_disclosed` refuses scenario content outside a hypothetical block; `tests/test_hypothetical_disclosure.py` checks result files, living documents, notebooks and the scenario figure.
- **What is not changed:** the labels are not added to `src/models/phase5_settings.py`, so the frozen configuration SHA-256 (`86ab5adb…`) is unchanged. Reports written before 2026-11-14 are preserved as they are; the protocol already marks hypothetical inputs with `[H]`.

## Scope and limits

No hyperparameter tuning has been performed. *Qualified in Phase 5B-2:* the only feature engineering is the exploratory `log1p(Amount)` column of experiments E1/E3 (a logged, owner-instructed deviation from protocol Section 5.5). It is not adopted into any model or into the champion pathway. The data covers about 48 hours and has few fraud cases in validation (56 chronological, 74 random) and test. Independent bootstrap confidence intervals (audit computations, seed 0, 2,000 stratified resamples) for the Phase 4b average precision and the Phase 4c threshold transfer are documented in `docs/reports/phase4_model_development.md` (Sections 3.2 and 5.1). `V1`–`V28` are anonymized PCA components. Label availability timing and the intended operational prediction point remain unspecified. The chronological boundaries in `src/data/split.py` are specific to this dataset. **Test-partition scope (to be acknowledged before final test evaluation):** the test set covers only hour values 18–23 (elapsed hour modulo 24, not clock time) of the second day of one approximately 48-hour dataset, with 42,721 transactions, 52 frauds and prevalence 0.1217%. Validation and test contain no hour values 00–11 (Phase 3 report, Sections 4 and 7). Refer to `docs/validation_strategy.md` for detailed design and leakage controls, and `docs/business_understanding.md` for business framing.

## Handoff state and next task

Phase 4 is complete, mentor-approved and committed on branch `main` (Phase 4c in `cffc32c`; completion work and Phase 4 report in `1f510f7`). The 9.5 MB results file `reports/phase4c_threshold_results.json` stays tracked in Git (project-owner decision, 2026-11-08), and Git history is not rewritten. The retrospective documentation remediation of Phases 1–4 is complete. A model-input duplicate checker is a recorded future improvement and needs separate approval.

The Phase 5 methodology and design briefing is complete, and its decisions are recorded above as approved design. The design documentation is committed in `a84f94a` (originally `4c463f4`). Phase 5A (experimental protocol) is approved and closed (committed in `760ccc3`). *Historical:* the next task recorded here before the protocol was "Phase 5 experimental protocol preparation"; that is done.

*Historical (end of Phase 5B-0):* Phase 5B-0 (protocol and documentation remediation, reproducibility infrastructure) is complete and mentor-approved (2026-11-11), committed in `7c4edcd`, with the environment manifest in `aa67802`. **Next task:** Phase 5B-1, the first implementation and experiment stage of the protocol. It starts only on explicit approval and proceeds with review between stages. Seeds, the ranking score (`decision_function`), the E2 buffer convention and the result-storage policy are frozen before it (protocol Appendix C). Do not write the final report until the project is complete. Keep the test partition untouched until final evaluation. The Phase 4c thresholds are analytical; no operational threshold has been chosen. See `docs/WORK_LOG.md` for details.

**Current state (2026-11-11):** Phase 5B-2 is implemented and awaiting mentor review; it is not committed. Development results (validation only; 56 frauds; track B = `decision_function` on `T_fit`):
- AP: E0 0.8536, E1 0.8539, E2 = E3 0.8686.
- HGB − LR ΔAP: +0.003 in W1 and +0.024 in W2. On the held-out halves of the frozen E2 splits, the median is +0.016 and the difference is positive in 80% of splits (descriptive).
- At the illustrative K grid, all models catch the same frauds within one.
- `log1p(Amount)` has a negligible effect on LR and exactly none on HGB: as a monotone duplicate, it is never used in a split.
- Track C (`predict_proba`) equals track B for all four experiments.
- No model is selected; the champion rule (criteria E1 + E2 after the 28-configuration grid) is unchanged. See `docs/reports/PHASE_5B_2_REPORT.md`.

*Historical (end of Phase 5B-1):* Phase 5B-1 was implemented and awaiting mentor review; it is now committed (`aa4e63a`). Results (development, validation only):
- `T_fit` 159,491 rows / 356 frauds and `T_cal` 39,873 / 28, exactly as in protocol Section 3.1; no timestamp spans both.
- E2: 1,984 of 2,000 splits usable, so E2 is estimable under the pre-registered rule. No E2 statistic has been computed.
- Continuity, validation AP: 0.8397 historical (`predict_proba`, full train, quoted); 0.8536 Phase 5 primary (`decision_function`, `T_fit`); 0.8536 diagnostic (`predict_proba`, same fit).

**Next task (2026-12-01, project complete):** none required. Optional future work is listed in `docs/FINAL_REPORT.md`, Section 11; any new work would start with a requirements discussion. *Superseded:* the next-task paragraph below (mentor review and deployment; done 2026-12-01).

**Next task (2026-12-01, after Phase 5C-d):** mentor review of the dashboard; then the owner deploys it on Streamlit Community Cloud (`docs/REPRODUCIBILITY.md`, Section 9) and the public link is added to the README. *Superseded:* the next-task paragraph below (5C-d plan; approved and implemented 2026-12-01).

**Next task (2026-12-01, after the Phase 5C approval):** the Phase 5C-d requirements plan (read-only Streamlit results dashboard over the committed result JSON files; no raw data, models, rescoring or test-partition access). Plan only until approved. *Superseded:* the next-task paragraph below (mentor review of Phase 5C; approved 2026-12-01).

**Next task (2026-12-01, after Phase 5C):** mentor review of the Phase 5C delivery. *Superseded:* the next-task paragraph below (Phase 5C requirements discussion; approved and done 2026-12-01).

**Next task (2026-12-01, after the Phase 5B-5 approval):** the Phase 5C requirements discussion (final portfolio delivery: final report, executive summary, README, technical documentation, figures, business interpretation, reproducibility). Plan only until approved. *Superseded:* the next-task paragraph below (mentor review of 5B-5; approved 2026-12-01).

**Next task (2026-12-01, after Phase 5B-5c):** mentor review of the final test evaluation (`docs/reports/PHASE_5B_5_REPORT.md`). Phase 5C only on separate approval. The test partition has now been used once and must not be used for any further selection. *Superseded:* the next-task paragraph below (review of 5B-5a/5B-5b; approved 2026-12-01).

**Next task (2026-12-01, after Phase 5B-5a + 5B-5b):** mentor review of the runner and the frozen manifest. Then, on a separate prompt: the step-10 commit (acknowledgment and approval fields only, D2) and Phase 5B-5c (one guarded test run, then the report). *Superseded:* the next-task paragraph below (5B-5 requirements discussion; plan approved 2026-12-01).

**Next task (2026-12-01, after the Phase 5B-4 approval):** the Phase 5B-5 requirements discussion: the freeze manifest (protocol step 9), mentor approval with the test-scope acknowledgment (step 10) and the final test evaluation (step 11). No manifest, code or test-data access until it is approved. The test partition stays untouched until step 11. *Superseded:* the next-task paragraph below (mentor review of Phase 5B-4; approved 2026-12-01).

**Next task (2026-12-01, after Phase 5B-4 technical completion):** mentor review of Phase 5B-4 (report `docs/reports/PHASE_5B_4_REPORT.md`), including the conventions fixed in 5B-4 that were not pre-registered (report Section 10). Then, only on separate approval, Phase 5B-5: the freeze manifest (step 9), mentor approval with the test-scope acknowledgment (step 10) and the final test evaluation (step 11). The test partition stays untouched until then. *Superseded:* the next-task paragraph below (Phase 5B-4 requirements discussion; done and approved 2026-12-01).

**Next task (2026-11-22, after the Phase 5B-3 approval):** requirements discussion for Phase 5B-4, the W1 → W2 temporal replay (protocol step 8). It starts only on separate approval. *Superseded:* "formal mentor approval of Phase 5B-3 (technically completed; approval gate only). Then, only on separate approval, Phase 5B-4 (W1 → W2 temporal replay, protocol step 8)." *Earlier wording (2026-11-14):* mentor review of Phase 5B-3. Then, only on approval, the deferred part of step 5 (time-based queue and per-scenario thresholds, all hypothetical scenarios), the W1 → W2 replay (step 8) and the freeze manifest (step 9). The test partition stays untouched until final evaluation. *Superseded:* "mentor review of Phase 5B-2 part II (the grid and the recorded step-3 candidates LR-10 and HGB-14). Then, only on approval, step 4 (sigmoid calibration on `T_cal`)." (Phase 5B-2 is committed in `e4f60ee`; step 4 is done.) *Superseded:* "mentor review of Phase 5B-2, including the logged `log1p(Amount)` deviation" (approved; step 2 done). *(Earlier text: mentor review of Phase 5B-1.)* Then, only on approval, protocol Section 4.2 step 2 (fit the 28 configurations on `T_fit`, score `T_cal` and validation once each). The test partition stays untouched until final evaluation. Do not write the final report until the project is complete.

## Assumptions

No additional project assumptions are asserted here. Dataset counts and split behavior above are verified by automated real-data tests (`tests/test_split.py`, `tests/test_random_split.py`, `tests/test_baselines.py`). Recheck them if the local CSV changes; its SHA-256 is recorded in `docs/WORK_LOG.md`.
