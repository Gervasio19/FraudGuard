# FraudGuard Technical Documentation

Reference for implemented and tested components. Methodology and status live in `docs/PROJECT_CONTEXT.md`, and experiment history and results in `docs/WORK_LOG.md`. This file describes only code that exists and is covered by tests.

Status (2026-12-01, Phase 5C): covers every implemented stage: Phase 4 (chronological split, baselines, threshold analysis), the Phase 5B-0 infrastructure, 5B-1 to 5B-3 (sub-partitions, grid, calibration, bootstrap, criteria E1/E2, champion rule), 5B-4 (queue, per-R thresholds, W1 → W2 replay), 5B-5 (freeze manifest, guards, the guarded test runner) the Phase 5C post-hoc analysis, figures and read-only verification, and the Phase 5C-d read-only results dashboard (`app/`). Phases up to 5C are committed and mentor-approved; Phase 5C-d is pending mentor review.

## Running

From the repository root, with the project environment activated (setup: `README.md`, "Getting started"):

```bash
python -m unittest discover -s tests -v          # all tests
python -m src.models.run_baselines               # Phase 4b experiments
python -m src.models.run_baselines --data PATH --output PATH --random-state 42
python -m src.models.run_threshold_analysis     # Phase 4c threshold analysis (same options)
python -m src.models.run_phase5b1                # Phase 5B-1 (--output PATH)
python -m src.models.run_phase5b2                # Phase 5B-2 experiments E0-E3 (--output PATH; about 65 s)
python -m src.models.run_phase5b2_grid           # Protocol 4.2 step 2: 28-configuration grid (--output PATH; about 4 min)
python -m src.models.run_phase5b3                # Phase 5B-3: calibration, E1/E2, champion decision (--output PATH, --figures-dir PATH)
python -m src.models.run_phase5b4                # Phase 5B-4: queue, per-R thresholds, W1 -> W2 replay (--output PATH, --figures-dir PATH)
python -m src.models.phase5b5_freeze             # step 9: build the freeze manifest (refuses if it exists or the tree is dirty)
python -m src.models.run_phase5b5_test           # step 11: guarded single test run (already run; now refuses by design)
python -m src.reproducibility.verify_final       # read-only check of the committed final-test record
python -m src.analysis.phase5c_missed_frauds     # Phase 5C post-hoc missed-fraud analysis (verification gate first)
python -m src.visualization.phase5c_figures      # Phase 5C figures from the committed JSON files
streamlit run app/streamlit_app.py               # Phase 5C-d dashboard (needs: pip install -r app/requirements.txt)
```

Every command and its expected output is in `docs/REPRODUCIBILITY.md`.

Both runners read `data/raw/creditcard.csv` by default. They write `reports/phase4b_baseline_results.json` (about 5 seconds) and `reports/phase4c_threshold_results.json` (about 9.5 MB, about 3 seconds).

## Data flow

End to end (Phase 5, protocol Section 4.2 steps 1–11):

```mermaid
flowchart TD
  CSV["data/raw/creditcard.csv<br/>(SHA-256 checked)"] --> SPLIT["split by Time<br/>T_fit / T_cal / validation / test"]
  SPLIT --> GRID["28 configurations fitted on T_fit<br/>scored on T_cal + validation (in memory)"]
  GRID --> SEL["step 3: max validation AP per family<br/>LR-10, HGB-14"]
  SEL --> CAL["step 4: sigmoid on T_cal"]
  CAL --> OPS["step 5: fixed-K, queue, per-R thresholds [H]"]
  CAL --> GATES["steps 6–7: E1 + E2 → champion LR-10"]
  GATES --> REPLAY["step 8: W1 → W2 replay (diagnostic)"]
  OPS --> FREEZE["step 9: freeze manifest"]
  GATES --> FREEZE
  FREEZE --> ACK["step 10: acknowledgment commit"]
  ACK --> TEST["step 11: guarded test run<br/>refit gate → score → label-free hash → join labels → metrics"]
  TEST --> POST["Phase 5C: post-hoc analysis (verified recomputation; descriptive only)"]
```

```
CSV ──► DatasetConfig (column roles)
          │
          ├─► partitions: assign_partitions (chronological)  ─┐  same labels/dtype:
          │               assign_stratified_group_partitions ─┘  train / validation / test
          ▼
   fit_and_evaluate: Pipeline[preprocess ► model].fit(train rows only)
          │          predict_proba / predict on validation rows
          ▼
   compute_binary_metrics ──► results dict / JSON
```

Test rows are never passed to a model.

Phase 4c (chronological split only):

```
fit_and_score(builder=build_logistic_regression) ──► one fit on train, one predict_proba on validation
          │  y_true, y_score (validation index and order preserved)
          ├─► threshold_curve + select_max_f1_threshold        ── full validation (retrospective)
          ├─► split_two_time_windows(validation Time)
          │      ├─ window_1: curve + max-F1 ──► frozen threshold ──► evaluate_threshold(window_2)
          │      └─ window_2: curve + max-F1 (retrospective diagnostic only)
          ▼
   dumps() ──► reports/phase4c_threshold_results.json
```

## `src/config.py`

`DatasetConfig` is a frozen dataclass that holds the column roles for one dataset:

| Field | Meaning |
|---|---|
| `name`, `path` | Identifier and CSV location |
| `target_column`, `positive_label` | Binary label and its fraud value |
| `feature_columns` | Explicit features; `None` means all columns except the target and `excluded_feature_columns` |
| `excluded_feature_columns` | Columns never used as model features |
| `time_column` | Optional timestamp used for chronological splitting |
| `duplicate_group_columns` | `None` means all columns except the target (the Phase 3 definition); `()` disables grouping |

`resolve_feature_columns(df)` and `resolve_duplicate_group_columns(df)` validate the configuration against the data. The target can never be a feature, and a column cannot be both selected and excluded. `CREDITCARD` uses target `Class` and time `Time`, and excludes raw `Time` from the features, giving 29 features: `V1`–`V28` and `Amount`. The exclusion was approved because raw `Time` is elapsed seconds within this 48-hour dataset, so the chronological validation period lies entirely outside the training time range. It is not a claim that temporal information has no predictive value. `Time` is still used for splitting and duplicate grouping.

## `src/data/split.py` (Phase 4a)

- `assign_partitions(df, time_column="Time")`: train for `Time ≤ 132928`, validation for `132929–151328`, test for `≥ 151329`. It returns an ordered categorical Series (`PARTITION_DTYPE`) aligned to `df.index`. Time values must be numeric, finite, non-negative whole seconds.
- `split_partitions(df)`: returns a dict of three frames that keep the original index and order.
- `count_cross_partition_duplicate_groups(df, partitions, feature_columns=None)`: the number of identical-feature groups that span partitions. It should be 0.

The boundaries are constants specific to this dataset.

## `src/data/random_split.py` (Phase 4b)

`assign_stratified_group_partitions(df, target_column, group_columns=None, fractions=(0.70, 0.15, 0.15), random_state=42)`:

1. Group rows by identical `group_columns` values. Group IDs come from `groupby(sort=True)`, so they do not depend on row order.
2. Reject any group containing more than one label.
3. For each class separately, shuffle that class's groups with `numpy.random.default_rng(random_state)`. Then allocate groups in shuffled order by cumulative row count: train up to `round(f_train·n)`, validation up to `round((f_train+f_val)·n)`, and test for the remainder.

The approved configuration is 70/15/15, seed 42, stratified by `Class`, with groups defined by all columns except `Class`. All rows are preserved. The output has the same format as `assign_partitions`. The function is deterministic for a given input and seed and does not modify its input. On the real data with seed 42: train 199,364/344, validation 42,722/74 and test 42,721/74 (rows/frauds), with 0 duplicate groups crossing partitions.

## `src/features/preprocessing.py`

- `build_preprocessor(feature_columns)`: an unfitted `ColumnTransformer` with a `StandardScaler` on the features and `remainder="drop"`. Any column that is not a feature, such as the target or `Time`, cannot reach the model.
- `validate_feature_frame(X, feature_columns)`: raises on non-numeric or boolean features and on NaN or infinite values. There is no imputation or encoding, so such data must be handled explicitly.

## `src/models/baselines.py`

Builders have the signature `(feature_columns, random_state) -> unfitted Pipeline[("preprocess", …), ("model", …)]`. They are registered in `BASELINE_BUILDERS`:

| Key | Estimator | Settings |
|---|---|---|
| `majority_class` | `DummyClassifier` | `strategy="prior"`: always predicts the training majority class; its probability is the training prior |
| `logistic_regression_balanced` | `LogisticRegression` | `class_weight="balanced"`, `C=1.0`, `solver="lbfgs"`, `max_iter=1000`, `random_state` |

The settings are fixed and untuned.

## `src/evaluation/metrics.py`

`compute_binary_metrics(y_true, y_score, y_pred, positive_label=1)` returns `n_rows`, `n_positive`, `prevalence`, `average_precision`, `roc_auc`, `precision`, `recall`, `n_predicted_positive`, and `confusion_matrix` (`tn`/`fp`/`fn`/`tp`). Undefined values are NaN (`null` in JSON):

- precision when there are no positive predictions;
- recall and average precision when there are no positives;
- ROC-AUC when only one class is present.

The metrics fall into two groups:

- **Ranking metrics:** `average_precision` and `roc_auc`, computed from `y_score`, the positive-class probability.
- **Diagnostic metrics:** `precision`, `recall` and `confusion_matrix`, computed from `y_pred`, the estimator's default `predict()`. That is probability strictly greater than 0.5 for Logistic Regression (scikit-learn's binary `predict` uses decision function > 0), and always the majority class for the majority baseline.

0.5 is not an optimal or production threshold.

## `src/models/experiment.py`

- `fit_and_score(df, partitions, config, builder, random_state, evaluation_partition="validation")` fits one pipeline on the `train` rows and calls `predict_proba` once on the evaluation rows. It returns a `ScoredModel` with the fitted `pipeline`, `evaluation_rows`, `y_true`, `y_score` (a Series aligned to the evaluation index, in original row order), `convergence_warnings` and `n_iter`. It applies the same validation and test-partition refusal as `fit_and_evaluate`. Added in Phase 4c by extracting code from `fit_and_evaluate`; Phase 4b output is unchanged.
- `fit_and_evaluate(df, partitions, config, builders, random_state, evaluation_partition="validation")` calls `fit_and_score` for each builder, then `predict` for the diagnostic metrics. It resolves the features from `config` and validates them. It fits each pipeline on the `train` rows and scores the evaluation rows. It returns `{model: {"metrics", "convergence_warnings", "n_iter"}}`. It raises if the evaluation partition is `test` or `train`, if the partitions are misaligned or use unknown labels, or if training contains no positives.
- `summarize_partitions(df, partitions, config)` reports rows, positives and prevalence per partition, plus the cross-partition duplicate-group count.

## `src/models/run_baselines.py`

`run(config, random_state)` runs Experiment A (chronological) and Experiment B (stratified random) and returns a JSON-ready dict. The dict contains the dataset SHA-256, feature list, model settings, split settings, library versions, partition summaries and per-model validation metrics; the two experiments are kept separate. `main()` is the CLI.

## `src/evaluation/threshold.py` (Phase 4c)

All functions validate their inputs. They reject empty inputs, length mismatches, non-numeric or non-finite scores, scores outside [0, 1], and missing labels. They accept a `positive_label`.

- `threshold_candidates(y_score)`: unique scores, ascending (`numpy.unique`).
- `threshold_curve(y_true, y_score)`: one row per candidate, returned as columns (`CURVE_COLUMNS`): `threshold`, `tp`, `fp`, `tn`, `fn`, `precision`, `recall`, `f1`, `n_predicted_positive`, `alert_rate`. Counts are exact: TP at threshold `t` is the number of positives with score ≥ `t`, found by binary search over the sorted scores, in O(n log n).
- `evaluate_threshold(y_true, y_score, threshold)`: the same row for one fixed threshold, which need not be a candidate.
- `select_max_f1_threshold(curve)`: the row with maximal F1, choosing the lowest threshold on ties. It raises if F1 is undefined everywhere.

Definitions:

- Decision rule: `score >= threshold`.
- `F1 = 2TP / (2TP + FP + FN)`. This equals `2PR/(P+R)` whenever both are defined. Because it is one division of integers, equal F1 values compare exactly equal, so ties are detected reliably.
- Undefined values are NaN (JSON `null`): precision when there are no predicted positives, recall when there are no positives, and F1 when either is undefined. F1 is 0 when TP = 0 and both precision and recall are defined.

## `src/data/temporal_windows.py` (Phase 4c)

`split_two_time_windows(times)` returns a `TimeWindows` object with these fields:

- `labels`: ordered categorical `window_1`/`window_2`, aligned to `times.index`;
- `window_1_end_time`, the inclusive end of window 1, and `window_2_start_time`;
- `n_window_1` and `n_window_2`.

The boundary is chosen among the gaps between consecutive unique timestamps to minimize `|n_W1 − n_W2|`, taking the earliest on ties. Rows with equal timestamps always share a window. The function raises on non-Series or non-numeric input, on NaN or infinite values, and on fewer than two distinct timestamps.

## `src/models/run_threshold_analysis.py` (Phase 4c)

- `analyse(df, config, random_state, builder)` runs the whole protocol in memory. The `builder` parameter lets tests record which rows reach each call.
- `run(config, random_state)` loads `config.path` and calls `analyse`.
- `dumps(output)` writes strict JSON: NaN becomes `null`, `allow_nan=False` is enforced, and floats keep full precision. Each threshold-curve column is written on one line.
- `main()` is the CLI.

Top-level output keys:

- `dataset`, `model`, `evaluation_protocol`, `environment`;
- `full_validation`: `partition_summary`, `selected_threshold`, `metrics`, `threshold_curve`;
- `temporal_windows`: `boundary_time` (inclusive end of window 1), `window_2_start_time`, the window sizes, and `window_1`/`window_2` analyses;
- `threshold_transfer`: `transferred_threshold`, `source_selection_f1`, `metrics`, `retrospective_optimum`, and `f1_difference` (transferred − retrospective).
- `common_reference_thresholds` (added 2026-11-08; descriptive, separate from `threshold_transfer`): `role`, `note`, `decision_rule` (`y_score >= threshold`), `window_prevalence`, and `thresholds` with two entries, `fixed_0_5` and `full_validation_max_f1` (retrospective). Each has `threshold`, `description`, and `window_1`/`window_2` rows in the `evaluate_threshold` format. The rows are computed from the scores already in memory; nothing is refitted or rescored.

## Phase 5B-0 infrastructure (no model is fitted by any of these modules)

### `src/models/phase5_settings.py`
Frozen, pre-registered Phase 5 configuration: seeds (model `random_state` 42, E2 split seed 42, `T_cal` calibrator-bootstrap seed 42, conditional bootstrap seed 0, other bootstraps 0), `T_fit`/`T_cal` and window boundaries, model grids, ranking-score method, calibration rules, bootstrap, E2, operational and champion-rule constants. `pre_registered_configuration()` returns a JSON-ready deep copy. The module only declares values (protocol Revision 4 and Appendix C).

### `src/models/ranking_score.py`
- `ranking_scores(estimator, X, positive_label=1)`: float64 `decision_function` of a fitted binary estimator. No `predict_proba` fallback; negated if the positive label is `classes_[0]`; rejects non-binary, unknown-label, mis-shaped or non-finite output.
- `ranking_order(scores, times, positions)`: indices under the protocol Section 9.2 key (score descending, `Time` ascending, file position ascending; exact comparison).
- `protocol_platt_parameters(a_, b_)` gives `(A, B) = (-a_, -b_)`; `calibrated_logits(s, A, B)` gives `A*s + B`; `is_numerically_constant(z)` is SD (ddof=0) < 1e-8 or any non-finite value.
- `reliability_bin_index(p)` gives reliability-bin indices for the edges `RELIABILITY_BIN_EDGES` = (0, 1e-6, …, 1e-1, 1): bins `[e_k, e_k+1)`, with the last bin `[0.1, 1.0]` closed. Values outside [0, 1] are rejected (protocol Appendix C8).

### `src/data/validation_blocks.py`
E2 block convention (protocol Appendix C, item C4):
- `block_edges(start, end_inclusive, 900)` builds half-open blocks; the final block may be partial (400 s on validation).
- `assign_blocks(times, edges)` gives each timestamp's block index.
- `heldout_keep_mask(times, edges, selection_blocks, 300)` keeps held-out rows outside the buffer zones `[a-300, a) U [b, b+300)`.
- `draw_selection_blocks(n_splits, n_blocks, n_selection, seed)` draws from one sequential `default_rng(seed)`, each split as `sorted(rng.choice(...))`.

### `src/reproducibility/dataset.py`
`python -m src.reproducibility.dataset [--data PATH]`: SHA-256 of the raw file bytes against `76274b69…98551a89`. Exit 0 ok, 1 missing, 2 mismatch. Never parses rows. `verify_dataset` returns a record with a repository-relative path.

### `src/reproducibility/manifest.py`
- `python -m src.reproducibility.manifest environment` writes `reports/environment_manifest.json`: Python and package versions, dataset status, Git commit and dirty flag, seeds, and the SHA-256 of the pre-registered configuration.
- `python -m src.reproducibility.manifest template` writes `docs/templates/phase5_freeze_manifest.template.json`.
- `python -m src.reproducibility.manifest check-size FILE...` checks files against the size policy.
- `validate_freeze_manifest` checks structure, drift against the settings and absolute paths. For `status: frozen` it also requires every step-9 field.
- `write_result_json` enforces strict JSON, no absolute paths, the 5 MB target and the 10 MB hard limit (`docs/result_storage_policy.md`).

## Phase 5B-1 modules

### `src/data/train_subpartitions.py`
- `assign_train_subpartitions(times)` labels training rows `t_fit` (`Time` ≤ 112,553) or `t_cal` (112,555 ≤ `Time` ≤ 132,928). It returns an ordered categorical Series in input order and reads no label. It refuses any `Time` > 132,928 (validation or test rows), any timestamp strictly between 112,553 and 112,555, and negative, fractional or non-finite timestamps.
- `check_temporal_integrity(times, labels)` requires both sides non-empty, `max(T_fit Time) < min(T_cal Time)` and no shared timestamp. It returns the time ranges.
- `summarize_subpartitions(labels, y)` gives rows, frauds, non-frauds and prevalence per side, with `estimable` = at least one positive and one negative. The protocol sets no other minimum. `require_estimable` raises otherwise.

### `src/evaluation/e2_usability.py`
- `split_counts(times, y, edges, draws)` gives per-split counts of selection-half, buffered held-out and buffer-dropped rows and frauds. It uses `heldout_keep_mask` and raises on any timestamp outside the edges.
- `usability_decision(heldout_frauds)`: a split is usable iff held-out frauds ≥ 10; E2 is estimable iff at least 1,000 splits are usable.
- `e2_usability(times, y)` runs the frozen procedure: 21 blocks from 132,929, 2,000 draws with `default_rng(42)`, a 300-s buffer. It returns settings, per-block counts, the decision and distribution diagnostics. Inputs are validation timestamps and labels only.

### `src/models/phase4_continuity.py`
- `build_continuity_lr(max_iter)`: StandardScaler + `LogisticRegression(C=1, class_weight="balanced", solver="lbfgs", random_state=42)`. L2 is the scikit-learn default; `penalty=` is not passed because it is deprecated in scikit-learn ≥ 1.8.
- `quote_phase4_historical(path)` reads track 1 from `reports/phase4b_baseline_results.json` (read-only).
- `fit_phase5_tracks(fit_rows, validation_rows, config)` fits once on `T_fit` through `experiment.fit_and_score`, refitting with `max_iter` 5,000 only on a convergence warning. It scores validation with `decision_function` (track 2, primary) and `predict_proba` (track 3, diagnostic), and returns AP, ROC-AUC and tie/saturation diagnostics.
- `validate_score_tracks(tracks)` requires the three tracks, each with `score_representation`, `role`, `fit_rows`, `source` and `metrics`. Representations must match the frozen `reporting.phase4_continuity_comparison`.
- `continuity_comparison(historical, phase5)` assembles the tracks and the differences 2−1, 3−1 and 2−3.

### `src/models/run_phase5b1.py`
`python -m src.models.run_phase5b1 [--output PATH]`:
1. Checks the dataset SHA-256 and aborts on mismatch.
2. Reads the CSV and removes test rows (`drop_test_rows`) straight after the label-free chronological assignment.
3. Runs the partition step, including descriptive model-input twin counts across `T_fit`/`T_cal`/validation, then E2 usability, then continuity.
4. Writes strict JSON with provenance (dataset, Git, versions, seeds, configuration SHA-256) via `write_result_json`.

`compute(df, config, phase4b_path)` is the pure core used by the tests.

## Phase 5B-2 modules

### `src/features/amount_transform.py`
- `log1p_amount(values)` returns `log1p` as float64. It refuses negative, missing or infinite amounts; `log1p(0) = 0`.
- `add_log1p_amount(df)` returns a copy with `log1p_Amount` appended. `Amount`, the index and the row order are kept, and the input is not modified. It is stateless (no fitted parameter), so applying it per partition cannot leak.

### `src/evaluation/capacity.py`
- `fixed_k_metrics(y, scores, times, positions, k)` reviews exactly K rows in the protocol Section 9.2 order (`ranking_order`: score ↓, `Time` ↑, file position ↑; label-free).
- It returns TP, FP (legitimate alerts), Precision@K, Recall@K (NaN when there is no fraud), the alert share, the oracle recall ceiling and the boundary-tie report: `n_tied_at_boundary`, inside/outside counts, frauds in the tied group, `[tp_min, tp_max]`, expected TP under a random tie order, and `tie_sensitive`.
- It refuses K < 1, a non-integer or boolean K, and K > n. `fixed_k_table` applies it over a K grid.

### `src/models/phase5b2_experiments.py`
- `EXPERIMENTS` (E0–E3), `FEATURE_SETS` (`baseline` = the frozen 29 model features; `baseline_plus_log1p_amount` = 30) and `CONTRASTS` (each isolates one factor).
- `HGB_PARAMS` is one frozen grid point: 0.1 / 31 / 20 / balanced, `max_iter` 300, `early_stopping=False`, `l2_regularization` 1.0, `max_bins` 255. `build_hgb` is a column selector followed by `HistGradientBoostingClassifier` (no scaler).
- `prepare_frames` refuses fit rows after 112,553 (`T_cal`, validation, test) and scoring rows outside the validation period. It adds `log1p_Amount` only for E1 and E3.
- `fit_experiment` fits once through `experiment.fit_and_score`; LR reuses `build_continuity_lr` and the refit rule. It returns the `decision_function` (track B) and `predict_proba` (track C) scores of the same fit, the default `predict()`, fit information and wall-clock runtime.
- `evaluate_track` gives full-validation and per-window AP, ROC-AUC, fixed-K tables and score diagnostics. `default_rule_diagnostic` reports the alerts of the default `predict()` rule.
- `validate_experiment_tracks` requires tracks A/B/C for every experiment, each with the frozen `score_representation`. Only track A of E1–E3 may be `not_applicable`.
- `heldout_half_stability` gives the AP of each fixed experiment on the buffered held-out half of each usable frozen E2 split, with contrast distributions. It is descriptive and is not criterion E2.

### `src/models/run_phase5b2.py`
`python -m src.models.run_phase5b2 [--output PATH]`:
1. Checks the dataset SHA-256.
2. Removes test rows (`run_phase5b1.drop_test_rows`).
3. Fits E0–E3 on `T_fit` and asserts identical validation rows.
4. Refits each HGB once and compares scores (determinism).
5. Evaluates tracks A/B/C, the contrasts, AP rankings and held-out halves.
6. Writes strict JSON with provenance.

`runtime_seconds` is the only non-reproducible key. `compute(df, config, phase4b_path, phase5b1_path, check_hgb_determinism)` is the pure core used by the tests.

### `src/models/phase5_grid.py` (protocol Section 4.2 step 2)
- `grid_configurations()` returns the 28 frozen configurations (`LR-01`…`LR-12`, `HGB-01`…`HGB-16`) as the Cartesian product of `pre_registered_configuration()["models"][family]["grid"]`, in key order.
- `build_pipeline(family, params, features, seed, max_iter)` takes every fixed value from the frozen settings. For LR, `penalty` is not passed (L2 is the default).
- `check_row_roles` refuses rows outside `T_fit`, `T_cal` and validation.
- `fit_configuration` fits once on `T_fit` through `fit_and_score`, with the LR refit at 5,000 on a convergence warning. It scores validation and `T_cal` with `decision_function` and `predict_proba`, and returns the scores, fit information and runtime.
- `select_within_family` applies Section 5.4: max validation AP; ties within 1e-12 → simpler (`simplicity_key`). It also reports the spread.

### `src/models/run_phase5b2_grid.py`
- `compute_grid(df, config, check_hgb_determinism)` removes test rows, fits all 28 configurations (each HGB twice; it aborts on non-determinism) and returns the **in-memory score cache** for later stages.
- `summarize(run, config, ...)` gives track B/C metrics (fixed-K, windows) per configuration, track A on LR-10, the 28-row table (AP, ROC-AUC, Recall@100), the step-3 record and continuity with the Part I experiments.
- Wall-clock fields (`runtime_seconds`, `hgb_determinism.*.second_fit_seconds`) are the only non-reproducible values.

## Phase 5B-3 modules (calibration, criteria E1 and E2, champion decision)

Mentor decisions D1–D8 (2026-11-14) govern this phase. E1 and E2 are the only champion gates; calibration and practical relevance are supporting evidence.

### `src/evaluation/evidence_labels.py` (mandatory hypothetical disclosure)
- Four evidence classes: `observed_dataset`, `model_generated`, `assumed_scenario_input`, `simulated_outcome`. The last two are **hypothetical**: no real investigation cost, financial loss or operational capacity was provided to the project.
- `labelled(evidence_class, payload)` builds a result block; hypothetical blocks also get `hypothetical: true` and the fixed disclosure text.
- `require_disclosed(result, sections)` refuses a result whose sections lack a class, or whose scenario keys (`SCENARIO_KEYS`, for example assumed cost ratios or analyst-hours) sit outside a hypothetical block. A block inherits the nearest enclosing class.
- `undisclosed_sections(markdown)` lists documentation sections that use a scenario term without the word "hypothetical" or the protocol's `[H]` mark; `notebook_markdown` does the same for notebooks.
- The labels are **not** added to `src/models/phase5_settings.py`, so the frozen configuration hash is unchanged.

### `src/evaluation/block_bootstrap.py` (protocol Sections 7.2–7.4)
- Blocks are time intervals in whole seconds. A replicate concatenates ⌈T/L⌉ blocks and truncates the last, so the resampled duration is exactly T.
- Schemes: `cbb` (circular, primary), `mbb` (moving blocks, sensitivity), `stationary` (geometric lengths with mean L, truncated at T; sensitivity).
- `iter_replicate_weights` yields an integer weight per original row; one fresh `default_rng(seed)` per analysis, with a fixed and tested draw order.
- `RankedScores` gives weighted AP (tied scores as one step, equal to scikit-learn on the expanded resample) and weighted TP@K under the Section 9.2 key.
- `paired_block_bootstrap` evaluates every model on identical weights (pairing). `interval_summary` gives the percentile 95% interval, drops and counts zero-fraud replicates, and reports the centring bias.
- `block_jackknife` (delete-one-block standard error), `stratified_iid_bootstrap` (Phase 4 continuity only) and `status_dependence` (the Section 7.4 TP/FN/discordant diagnostic) are cross-checks; they select nothing.

### `src/evaluation/calibration.py` (protocol Sections 6.3–6.5)
- `fit_platt` fits `p = expit(A·s + B)` against Platt's smoothed targets with a damped Newton method (Lin, Lin and Weng 2007) on standardized scores. It uses public NumPy and SciPy functions only, **no scikit-learn private API** (decision D6). It reports failures (no positives, constant scores, non-convergence) instead of raising.
- `classify_calibrator` / `primary_calibrator` apply the technical-failure rule on `T_cal` alone: fit failure, slope A ≤ 0, or numerically constant logits (population SD < 1e-8). A failed model keeps its uncalibrated scores.
- `calibration_metrics`: O/E with the Garwood interval, intercept and slope with profile-likelihood intervals, Brier score, Brier skill, log loss from logits. No ECE.
- `decade_reliability` uses the frozen decade bins with Clopper–Pearson intervals; bins with fewer than 5 observed or 5 expected frauds are flagged "not interpretable". `k_derived_score_edges` takes scores only (no labels).
- `tcal_calibrator_bootstrap` is bootstrap (A): CBB of `T_cal`, refitting only the sigmoid; invalid categories are counted, and at least 90% valid replicates are required.
- `calibration_evaluation_bootstrap` is bootstrap (B): CBB of validation for frozen probability vectors. Direct metrics are never excluded; a negative slope is a kept result.
- `isotonic_probabilities` is the isotonic sensitivity; it never replaces the sigmoid.

### `src/evaluation/e2_stability.py` (criterion E2, protocol Section 7.5)
- `e2_selection_aware` reuses the frozen blocks, buffer, seed and usability rule. On each usable split it re-selects the best LR and HGB among all 28 cached score vectors on the selection half (Section 5.4 rule) and evaluates the pair on the buffered held-out half.
- `e2_gate`: at least 1,000 usable splits, held-out split-stability frequency ≥ 90% (ΔAP = 0 is not positive) and median held-out ΔAP > 0. Below 1,000 usable splits nothing is computed.
- A selection half without any fraud raises an error, because the protocol does not define that case.

### `src/models/phase5b3_champion.py`
- `e1_gate` requires the CBB 95% lower bound of ΔAP to be > 0 at 10, 15 and 30 minutes.
- `champion_decision(e1, e2)` has exactly two parameters. Calibration, Precision@K, business scenarios, the replay and test data cannot enter the decision.

### `src/evaluation/practical.py` (supporting evidence only)
- `fixed_k_comparison` (model-generated): TP/FP per model and ΔTP@K at equal alert volume.
- `scenario_inputs` (assumed) and `scenario_outcomes` (simulated) are **hypothetical**: break-even ratios K/TP and R\* = ΔAlerts/ΔTP where defined, costs in review units over the frozen R grid, and analyst-hours at the frozen 5/10/15 minutes per review. No numeric AP threshold exists and no operating point is selected.

### `src/visualization/phase5b3_figures.py`
- `reliability_figure`: log-scaled reliability diagram on the frozen decade bins.
- `fixed_k_scenario_figure`: frauds caught at fixed K (model-generated) beside analyst-hours under assumed review minutes; its title carries the hypothetical label.

### `src/models/run_phase5b3.py`
- `analyse(run, config, replicates, recorded_grid, figures_dir)` runs every step from the in-memory score cache of `compute_grid`. It stops if the recomputed grid differs from `reports/phase5b2_grid_results.json`.
- The K-derived reliability edges are computed from validation scores before validation labels are used for any calibration metric.
- The result is refused by `require_disclosed` unless every section carries an evidence class.
- `Replicates` holds the replicate counts; real runs use `frozen_replicates()` (5,000 / 2,000 / 2,000 / 5,000). Smaller values are for synthetic tests only.

## Phase 5B-4 modules (step 5 completion and the W1 → W2 replay)

### `src/evaluation/queue.py` (protocol Sections 9.3–9.5)
- `simulate_queue` runs the online priority queue with the Section 9.3 event ordering (first slot t0 + Δ; inclusive SLA; expiry before selection; idle slots lost; expired vs censored at period end; optional drain). It reads scores, `Time` and file position only, never a label.
- `queue_metrics` adds the labels: recall within SLA, precision, delays (mean, P90), expired and censored counts, peak backlog, value captured, drain sensitivity. `oracle_scores` gives the label-as-score ceiling.
- `bucketed_top_k` / `bucketed_metrics`: the Section 9.4 cross-check (validation only).

### `src/evaluation/cost_thresholds.py` (Sections 6.6, 8.2) — scenario inputs are hypothetical [H]
- `select_cost_threshold` is owner decision D3: candidates are the unique scores plus "review none"; the rule is `score >= t`; cost ties go to the higher threshold.
- `bayes_alert_mask` alerts when the calibrated logit is at least logit(1/R). `per_r_thresholds` reports both thresholds, break-even R and the classical FP/FN appendix.

### `src/models/phase5b4_replay.py` and `src/models/run_phase5b4.py`
- W1-only decisions, the replay champion, Q1/Q2 measurement on W2, the Q3 procedure bootstrap per family (D2), and the W2 queue with leave-one-15-min-block-out and leave-one-burst-out ranges (`queue_with_ranges`, `fraud_bursts`: gaps ≤ 300 s).
- The runner stops if any recomputed score summary or calibrator differs from the records, or if flipping W2 labels changes a frozen W1 decision.

## Phase 5B-5 modules (freeze manifest and the final test)

### `src/models/phase5b5_plan.py`
- The frozen test plan as code: headline H1–H3 (D11), the failed-run rule (D12), decisions D1–D12, carry-forward checks CF1–CF4, the not-run list and the test replicate counts.
- The conventions block. The manifest validator requires the manifest's copies to equal this module.

### `src/reproducibility/manifest.py` (freeze-manifest schema 2)
- `validate_freeze_manifest(manifest, require_acknowledgement)` checks the step-9 decisions: pair, champion, calibrators, validation K edges, empirical and Bayes thresholds per R, pinned file hashes, a clean tree. The acknowledgment fields must be all empty or all complete.
- `differences_outside_acknowledgement` implements D2: the step-10 commit may change only five fields.

### `src/models/phase5b5_freeze.py`
- Builds `reports/phase5_freeze_manifest.json` from the pinned 5B-2/5B-3/5B-4 result files, with cross-checks. It fits nothing.

### `src/models/phase5b5_guard.py`
- `check_preconditions` is the refusal matrix, run before any data read: the manifest is committed, frozen, valid and acknowledged; changes since the freeze commit are in acknowledgment fields only; the tree is clean; guarded code is unchanged since the code commit; pinned files match; the run lock permits the attempt.
- `RunLock` is the two-phase lock: started → label_free_done → labels_joined → completed / failed, with the D12 rerun rules.
- `SealedLabels` raises on any label access until the label-free stage is hashed and `labels_joined` is recorded.

### `src/models/run_phase5b5_test.py`
- `execute` splits by `Time` and seals the test labels, then:
  1. refits LR-10 and HGB-14 and applies the refit gate D8 (exact summaries and A/B);
  2. scores test once;
  3. writes and hashes the label-free stage (test K edges, alert and reviewed-set hashes, CF1 drift);
  4. joins the labels;
  5. computes the headline and secondary metrics, re-checking every set against its label-free hash.
- `guarded_run` wraps it with the preconditions, the lock and the final write.

## Phase 5C modules

### `src/analysis/phase5c_missed_frauds.py` — post-hoc, exploratory, after test results were seen
- **Verification gate, before any test label is read:**
  1. refit gate D8;
  2. the rebuilt label-free stage equals the committed one;
  3. after release, test AP and TP@K equal the final results exactly.
- It stops on any mismatch. The run lock, the manifest and the final results are only read (SHA-256 checked before and after).
- **Output:** a descriptive profile (time, amount, burst, rank, calibrated p) of the frauds missed by both models at K = 500 and K = 100, on test and validation, plus exact PR points. Nothing in `src/models` imports it.

### `src/visualization/phase5c_figures.py`
- Four figures from the committed JSON files only: fixed-K recall (validation vs test), AP summary with intervals, test PR curves, and the missed-fraud plot.

### `src/reproducibility/verify_final.py`
- A read-only check, with no data read, that the manifest is valid and acknowledged, the lock shows one completed attempt with the right markers, and the label-free, final-result and manifest hashes agree.

## Phase 5C-d dashboard (`app/`)

A read-only Streamlit app for viewers. It reads only four committed result files and never imports `src/`, scikit-learn, data or runner code (enforced by `tests/test_dashboard.py`).

| File | Role |
|---|---|
| `app/streamlit_app.py` | Entry point: puts the repository root on `sys.path`, then `st.navigation` with five pages |
| `app/results.py` | Standard-library loader. Whitelist `FILES`: `phase5_final_test_results.json`, `phase5b3_results.json` (validation fixed-K and AP), `phase5b4_results.json` (validation queue [H]), `phase5c_posthoc_missed_frauds.json`. `get(name, "dotted.path")` raises `ResultsError` naming the file and key; page builders (`headline`, `fixed_k_rows`, `queue_rows`, `cost_rows`, `calibration`, `posthoc`, `disclosure`) return plain rows |
| `app/ui.py` | Palette (LR-10 #257de0, HGB-14 #f47230, oracle / no review grey #7a7a7a, dashed), the [H] banner, scope tags such as "(test, 52 frauds)", the `guarded` page wrapper (a missing file or key becomes `st.error`, not a traceback), Altair line charts |
| `app/views/*.py` | One `render()` per page: overview, fixed_k, operations (two [H] tabs), calibration, missed_frauds |
| `app/requirements.txt` | Deployment dependencies: `streamlit==1.67.0` only (it brings pandas and Altair). Streamlit Community Cloud reads this file because it sits next to the entry point |

**Page data sources:**
- **Overview:** final `headline.H1/H2/H3`, `test_scope`, `ranking`, `champion_record`; 5B-3 `e1_conditional_bootstrap.observed`.
- **Fixed-K:** final `fixed_k.by_model`; 5B-3 `fixed_k_comparison.by_model`.
- **Operations [H]:** final `time_based_queue`, `cost`; 5B-4 `step5_time_based_queue`.
- **Calibration:** final `calibration.by_model.*.test` and `carry_forward_checks.CF3_under_prediction`.
- **Missed frauds:** the post-hoc file (label, groups, per-fraud rank and time, validation comparison, limitations).

## Result files

| File | Stage | Evidence classes | Size |
|---|---|---|---|
| `reports/phase4b_baseline_results.json` | Phase 4b | model-generated | 5 KB |
| `reports/phase4c_threshold_results.json` | Phase 4c | model-generated | 9.1 MB (documented exception) |
| `reports/phase5b1_results.json` | 5B-1 | observed, model-generated | 14 KB |
| `reports/phase5b2_results.json`, `phase5b2_grid_results.json` | 5B-2 | model-generated | 123 KB, 792 KB |
| `reports/phase5b3_results.json` | 5B-3 | all four (scenarios labelled [H]) | 318 KB |
| `reports/phase5b4_results.json` | 5B-4 | all four (scenarios labelled [H]) | 444 KB |
| `reports/phase5_freeze_manifest.json` | step 9–10 | decisions only, no metrics | 30 KB |
| `reports/phase5b5_label_free_stage.json`, `phase5b5_run_lock.json` | step 11 | label-free record; lock | 32 KB, 1 KB |
| `reports/phase5_final_test_results.json` | step 11 (final) | all four (scenarios labelled [H]) | 403 KB |
| `reports/phase5c_posthoc_missed_frauds.json` | Phase 5C (post-hoc) | observed, model-generated | 61 KB |
| `reports/environment_manifest.json` | 5B-0 | environment record | 3 KB |

## Adding a dataset

1. Add a `DatasetConfig` with the target, the features or exclusions, and optionally a time column and duplicate-group columns.
2. Provide partitions. The random split works for any config. A chronological split for a new dataset needs its own documented boundaries, because the `split.py` constants are specific to the credit-card data.
3. Call `fit_and_evaluate(df, partitions, config, BASELINE_BUILDERS, seed)`. `run_baselines.run` currently wires up both credit-card experiments: A (chronological split) and B (stratified random split).

Feature columns must be numeric and finite. Categorical encoding and imputation are not implemented.

## Tests

| File | Tests | Covers |
|---|---:|---|
| `tests/test_split.py` | 36 | Chronological boundaries, grouping, preservation, input validation, documented real-data counts |
| `tests/test_random_split.py` | 23 | Proportions, stratification, duplicate groups, conflicting labels, determinism and row-order independence, input validation, real-data counts for seed 42 |
| `tests/test_baselines.py` | 38 | Config resolution, train-only scaler fitting, model invariance to validation/test changes, test rows never scored, refusal to evaluate on test, baseline behavior, LR probabilities and reproducibility, hand-checked metrics, compatibility with both splits, end-to-end CLI run, real-data result regression |
| `tests/test_threshold.py` | 29 | Unique candidates, inclusive `>=` rule, hand-calculated precision/recall/F1/confusion counts, brute-force count check, undefined values, lowest-threshold tie-break, rejection of invalid inputs; window boundary balance, earliest-boundary ties, timestamp integrity, alignment, determinism, invalid timestamps |
| `tests/test_threshold_analysis.py` | 21 | One fit on train only; one `predict_proba` on validation only; test rows never used; windows partition validation chronologically; Window 1 threshold transferred unchanged and independent of Window 2 labels; transfer metrics recomputed independently; common-reference thresholds (0.5 and full-validation max-F1) recomputed independently per window, with window counts summing to full-validation counts; reproducibility; strict JSON with NaN as null; full float precision; end-to-end CLI run; real-data result regression |
| `tests/test_phase5_settings.py` | 16 | Approved seed values; strict-JSON configuration; grid sizes; boundaries consistent with Phase 4a; 21 validation blocks with a 400-s final block; seeded split draws (determinism, prefix stability, NumPy 2.3.2 snapshot) |
| `tests/test_validation_blocks.py` | 18 | Half-open block edges; out-of-period and fractional timestamps rejected; buffer boundary seconds (a-301 kept, a-300 dropped, b dropped, b+300 kept); >= 301-s separation; no overlap; partial final block as held-out and as selection; no buffer beyond period edges; equal timestamps |
| `tests/test_ranking_score.py` | 36 | `decision_function`-only interface on stub estimators; no `predict_proba` fallback; label orientation; unfitted scikit-learn API checks; `expit` saturation and its effect on AP; Section 9.2 ordering key; Platt sign mapping against the installed calibrator; numerical-constancy guard below, exactly at and above 1e-8, plus a ddof-sensitive case; reliability-bin assignment (`TestReliabilityBins`: edges start their bins, values just below an edge stay lower, lower-tail bin, closed last bin with p = 1.0, partition of [0, 1], rejection of out-of-range values); **`TestSyntheticFittedIntegration` (5 tests; mentor-requested):** small LR, HGB and sigmoid-calibrator fits on *generated* data only, confirming `classes_[1]` orientation, `predict_proba = expit(decision_function)`, negation for a first-sorted positive label, sklearn `a_ < 0` ⇔ protocol A > 0, calibrator input = `decision_function`, and A ≤ 0 under a reversed association. It never reads the dataset |
| `tests/test_phase5b1.py` | 34 | Phase 5B-1: frozen `T_fit`/`T_cal` boundaries and refusals; order/index/equal-timestamp preservation; integrity and estimability checks; usability boundaries (9/10 frauds, 999/1,000 splits); hand-computed buffer case; conservation; frozen draws; score-track validator; read-only historical quote; `T_fit`-only fit and AP recomputation; test-label/feature invariance of the runner with a validation-label control; real-data `T_fit`/`T_cal` counts and E2 regression against `reports/phase5b1_results.json` |
| `tests/test_phase5b2.py` | 41 | Phase 5B-2: `log1p` values, zero handling, immutability, statelessness and refusals; experiment and feature-set definitions (no `Time`; pairs differ only by `log1p_Amount`; LR = Phase 4; HGB = frozen grid point); refusal of non-`T_fit`/non-validation rows; scaler fitted on `T_fit` only; identical validation rows; track B/C scores equal the pipeline outputs; E0 = Phase 5B-1 primary; HGB determinism; E3 ≡ E2 mechanism; hand-computed P@K/R@K, tie-break and tie range, label-free order, K edge cases; track validator; windows; held-out halves equal the `e2_usability` count; synthetic test-isolation invariance with a validation-label control; real-data quoted track A, E0 continuity and full recomputation against `reports/phase5b2_results.json` |
| `tests/test_phase5b2_grid.py` | 18 | Grid = frozen product (12 + 16) with every fixed value applied and no deprecated `penalty=`; frozen features; row-role refusals; `T_fit`-only fit; `T_cal`/validation scores equal pipeline outputs; LR-10/HGB-14 reproduce the Part I builders; convergence-refit rule; Section 5.4 tie-break (LR, HGB) and refusals; synthetic end-to-end with test-isolation invariance; real-data counts, continuity, 16/16 HGB determinism and reproducible selection |
| `tests/test_phase5b3_calibration.py` | 24 | Phase 5B-3 calibration: Platt recovery and optimality, equivalence with the public `CalibratedClassifierCV` + `FrozenEstimator`, weights, scale invariance, separation, failure classification; Garwood, Clopper–Pearson, Brier, log loss, profile intervals, reliability bins, label-free K edges; bootstraps (A) and (B) |
| `tests/test_phase5b3_bootstrap.py` | 20 | Block bootstrap schemes, exact duration, pinned seeded draws, inclusion weights; weighted AP / TP@K equal the expanded resample; pairing and zero-fraud handling; jackknife; dependence diagnostic; E1 gate; champion truth table and two-input signature |
| `tests/test_phase5b3_e2.py` | 11 | E2 gate boundaries; re-selection on the selection half only; held-out-label independence of the selection; not-estimable path; undefined case refused |
| `tests/test_phase5b3_run.py` | 19 | Runner end to end on synthetic data (evidence classes, gates-only decision, test isolation, rerun identity, figures, grid-mismatch stop); practical relevance by hand; recorded-results regression |
| `tests/test_phase5b4_step5.py` | 24 | Queue toy cases Q1–Q5, label-free reviewed sets, backlog, bucketed top-k, D3 threshold rule, Bayes and break-even identities, part-A runner hard stops |
| `tests/test_phase5b4_replay.py` | 16 | W2 label-flip invariance, champion isolation, procedure bootstrap, leave-one-out ranges |
| `tests/test_phase5b5_guard.py` | 28 | Refusal matrix in temporary Git repositories, D12 lock and rerun rules, sealed labels |
| `tests/test_phase5b5_runner.py` | 21 | Freeze builder cross-checks; synthetic `execute`: headline, sections, label sentinel, label permutation, hard stops, end-to-end guarded run |
| `tests/test_phase5c_posthoc.py` | 10 | Post-hoc verification gate (stops before labels), group definitions, PR points vs AP, isolation, `verify_final` |
| `tests/test_dashboard.py` | 11 | Dashboard loader against the JSON files; missing file, invalid JSON and missing key; import and file-name isolation of `app/`; no currency symbol; [H] banners; exact Streamlit pin; smoke test of every page via `streamlit.testing` with the registry numbers, the labels and a missing-file case (skipped without Streamlit) |
| `tests/test_delivery_consistency.py` | 4 | Key numbers in README / executive summary / final report equal the result files (registry in `tests/delivery_registry.py`, shared with the dashboard test); scope and H1 context rule (full scope, short tag "test" + fraud count, or a scoped section; revised at the Phase 5C approval); stated test count |
| `tests/test_hypothetical_disclosure.py` | 13 | Evidence classes; scenario content outside hypothetical blocks rejected; living documents, Phase 5B-3 work-log entries, notebooks and the scenario figure disclose hypothetical scenarios; frozen hash unchanged |
| `tests/test_reproducibility.py` | 29 | Dataset check (missing, mismatch, ok, exit codes) on temporary files; strict JSON; absolute-path detection; no personal paths in code and onboarding docs; size policy; exact pins; environment manifest; freeze-manifest schema 2: template, drift guard, frozen-status rules, acknowledgment rules |

Real-data tests are skipped when `data/raw/creditcard.csv` is absent. `TestSyntheticFittedIntegration` is the only Phase 5B-0 test that fits models, and only on synthetic arrays. Phase 5B-1 tests fit the continuity LR on synthetic data; none reads a test-partition label. Phase 5B-2 tests fit E0–E3 on synthetic data, plus one real-data recomputation that removes test rows first. The grid tests fit all 28 configurations on synthetic data only. The Phase 5B-3 tests fit the 28 configurations and the calibrators on synthetic data; their real-data checks read the recorded result file only. The 5B-4, 5B-5 and 5C tests fit models on synthetic data only. The full suite has 540 tests (421 after Phase 5B-3; 461 after 5B-4; 515 after 5B-5; 529 after 5C). The four dashboard smoke tests need Streamlit (`pip install -r app/requirements.txt`) and are skipped without it.
