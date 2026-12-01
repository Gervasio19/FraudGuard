# Phase 5B-4 Report — Step 5 Completion and the W1 → W2 Decision Replay

> **Status (2026-12-01): COMPLETED — MENTOR APPROVED (2026-12-01).** Mentor review completed and approved on 2026-12-01, with one documentation correction (the test count in Section 9, now corrected to 461). Implementation in `90cbe1a` (part A) and `14a5905` (part B, report, docs); 461/461 tests pass; reproducibility verified. The four conventions not pre-registered in the protocol are approved (Section 10). Mentor findings and the carry-forward items for 5B-5 are in Section 11. LR-10 remains the champion. Phases 5B-5 (freeze manifest, test evaluation) and 5C have not started.
> *Superseded status (technical closure, `c69d89e`):* TECHNICALLY COMPLETED — MENTOR REVIEW PENDING. Committed in two commits (part A, then part B with this report); formal mentor approval pending; four conventions pending mentor review.
> **Result type:** development results on validation (42,722 rows, 56 frauds). No test row was fitted, scored or used. **The champion is unchanged: LR-10** (decided in Phase 5B-3 by E1 + E2 only).
> **Results file:** `reports/phase5b4_results.json`. **Figures:** `reports/figures/phase5b4_*.png`.
> **Evidence labels:** every number below is `observed_dataset`, `model_generated`, `assumed_scenario_input` or `simulated_outcome`. The last two are **hypothetical [H]**. Capacities, SLAs and the review-cost ratio R are assumed, not observed. Costs are in review units, not money.

## 1. Scope and governing decisions

Protocol Section 4.2, **step 5** (the part deferred in 5B-3 by decision D3: time-based queue and per-scenario thresholds) and **step 8** (the W1 → W2 decision replay, Section 10). Approved by the project owner on 2026-12-01 with two decisions:

| # | Owner decision (2026-12-01) | How it is applied |
|---|---|---|
| D2 | Run Q3 **separately per family**. B = 2,000 stratified i.i.d. resamples of W1 and W2, drawn independently, fresh `default_rng(0)` per analysis. In each replicate, re-select the family's hyperparameters and thresholds on the W1 resample and measure on the W2 resample. Replay champion computed once, outside Q3 (B = 2,000). Q3 covers AP, cost/hour per R and threshold precision / recall / alerts. Queue on W2: point estimates with leave-one-15-min-block-out and leave-one-burst-out ranges (burst = consecutive frauds with gaps ≤ 300 s). 10-min block sensitivity (16 units) for AP and cost only | **A documented interpretation of Section 10.3, not a design change.** `procedure_bootstrap` in `src/models/phase5b4_replay.py` |
| D3 | Empirical cost thresholds: candidates = every unique score on the selection rows plus "review none"; inclusive `score >= t`; cost ties go to the **higher** threshold (fewer alerts). Same rule in part A | `select_cost_threshold` in `src/evaluation/cost_thresholds.py`; the replay's fast path is tested equal to it |

Not changed: the frozen configuration (SHA-256 `86ab5adb…`), the champion, any earlier result file, the test partition.

## 2. Implementation [V]

| Module | Role |
|---|---|
| `src/evaluation/queue.py` | Section 9.3 online queue (label-free simulation; metrics separate), oracle, drain; Section 9.4 bucketed top-k |
| `src/evaluation/cost_thresholds.py` | Operating curves, D3 threshold rule, Bayes rule on calibrated logits, break-even, classical FP/FN appendix |
| `src/models/phase5b4_replay.py` | W1-only decisions, replay champion, Q1/Q2 measurement, Q3 procedure bootstrap, W2 queue with leave-one-out ranges |
| `src/visualization/phase5b4_figures.py` | Two planned figures (queue recall vs capacity; cost/hour vs R), hypothetical label in the title |
| `src/models/run_phase5b4.py` | Runner; CLI `python -m src.models.run_phase5b4` |

**Order of operations (hard stops never worked around):**
1. NumPy must be 2.3.2; the dataset SHA-256 must match.
2. The 28 configurations are refitted on `T_fit` (scores are never stored on disk). Every recorded per-configuration summary in `reports/phase5b2_grid_results.json` must be reproduced **exactly** (strict-JSON equality, no tolerance): validation and per-window AP, ROC-AUC, fixed-K rows with tie reports, and the validation and `T_cal` score diagnostics. **All 28 matched.** *(The approved scope said "the 28 score vectors must match the grid file"; the file stores summaries, not vectors, so the summaries are the comparison.)*
3. Platt calibrators are fitted on `T_cal` for **all 28** configurations (so any W1-selected configuration has its own). LR-10 and HGB-14 must equal the 5B-3 record exactly; they do. All 28 are valid.
4. The champion is quoted read-only from `reports/phase5b3_results.json` (LR-10, challenger HGB-14).
5. Part A on full validation; then part B, written under the separate key `temporal_transfer_diagnostic`.
6. Runtime safeguards (hard stops): the W2 label-flip check on the real data and the champion-isolation check (Section 8).

Runtime is about 4 minutes: grid recompute about 110 s, Q3 and its 10-min sensitivity about 80 s, everything else under 20 s.

## 3. Part A — time-based queue on validation [assumed_scenario_input → simulated_outcome] — **HYPOTHETICAL**

> **HYPOTHETICAL.** Capacities c ∈ {5, 10, 20, 50} reviews/hour and SLAs s ∈ {1, 2, 4} h are frozen **assumed** protocol grids [H]. The queue outputs are simulated outcomes, not operational results.

Event ordering exactly as Section 9.3 (first slot at t₀ + Δ, inclusive SLA boundary, expiry before selection, idle capacity lost, expired vs censored at τ_last + Δ, censored counted as not caught). The pre-registered toy cases Q1–Q5 (Section 12.2) pass. Validation period: `Time` 132,929–151,328 (5.11 h).

**Frauds reviewed within SLA, out of 56 (validation, development):**

| c [H] | Budget (slots = matched K) | LR-10 (s = 1 / 2 / 4 h) | HGB-14 | Oracle (labels as scores) | Fixed-K at matched K: LR / HGB / oracle |
|---:|---:|---|---|---|---|
| 5 | 25 | 25 / 25 / 25 | 24 / 25 / 25 | 25 / 25 / 25 | 25 / 25 / 25 |
| 10 | 51 | 41 / 41 / 41 | 40 / 40 / 40 | 45 / 45 / 45 | 44 / 45 / 51 |
| 20 | 102 | 48 / 47 / 47 | 48 / 48 / 48 | 56 / 56 / 56 | 49 / 48 / 56 |
| 50 | 255 | 51 / 51 / 51 | 51 / 51 / 51 | 56 / 56 / 56 | 51 / 51 / 56 |

- **Price of the time constraint (Section 9.5, recall gap fixed-K − queue):** it appears only at c = 10 [H]: 3 frauds for LR-10, 5 for HGB-14 and 6 for the oracle. Bursts (up to 16 frauds/hour, Section 9.1) exceed 10 reviews/hour, so even perfect ranking loses 6 frauds. At c = 5 the budget binds for every model; at c ≥ 20 the queue and fixed-K agree within 2.
- **The two models are operationally indistinguishable in the queue:** they differ by at most one fraud in every scenario.
- **Losses (s = 1 h):** at c = 10, LR-10 loses 8 frauds to expiry and 7 to censoring at the period end; the drain sensitivity recovers 5 of them (46/56). The oracle loses none to expiry at c ≥ 10.
- **Detection delay of reviewed frauds (s = 1 h):** mean 10 min (P90 24 min) for LR-10 at c = 10; 4 (9) min at c = 20; 1 (2) min at c = 50.
- **Backlog:** every transaction is a candidate, so the eligible backlog is about 8,700 rows in every scenario (all rows inside the SLA window). The informative quantity is the fraud backlog (peak 4–28 frauds for the two models, in the results file).
- **SLA 4 h is weakly identified** on a 5.11 h period (Section 9.3), and SLA barely matters here: the queue is capacity-bound, not deadline-bound.
- **Bucketed top-k cross-check (Section 9.4)** over start offsets 0/15/30/45 min agrees with the online queue within 3 frauds at s ≤ 2 h (for example c = 10, s = 1 h: LR-10 40–43, HGB-14 41–43, oracle 45–47 vs online 41, 40, 45). At s = 4 h bucketing is up to 5 frauds more generous, because it ranks a whole 4-hour bucket retrospectively.
- **Figure:** `reports/figures/phase5b4_queue_recall.png` (hypothetical label in the title).

Conventions fixed in 5B-4 (in code, before the corresponding results were computed; approved by the mentor on 2026-12-01, Section 10): matched budget K = number of queue slots; bucket edges `t₀ + o + j·S`, half-open, clipped to the period, with `floor(c·length/3600)` reviews for a partial bucket at either end; peak backlog = eligible unreviewed rows after expiry, before selection; P90 delay = NumPy linear interpolation.

## 4. Part A — per-R thresholds on validation [assumed_scenario_input → simulated_outcome] — **HYPOTHETICAL**

> **HYPOTHETICAL.** R ∈ {5, 10, 20, 50, 100, 200, 500} is the assumed cost of a missed fraud in review units [H]. Cost = alerts + R·FN. Values are simulated, in review units per hour of traffic (5.11 h).

| R [H] | LR-10 empirical: alerts / TP / cost per h | LR-10 Bayes p\* = 1/R: alerts / TP / cost per h | HGB-14 empirical | HGB-14 Bayes | No review, cost per h |
|---:|---|---|---|---|---:|
| 5 | 49 / 44 / 21.3 | 46 / 43 / 21.7 | 55 / 47 / 19.6 | 44 / 42 / 22.3 | 54.8 |
| 10 | 93 / 49 / 31.9 | 53 / 44 / 33.8 | 55 / 47 / 28.4 | 47 / 43 / 34.6 | 109.6 |
| 20 | 93 / 49 / 45.6 | 59 / 44 / 58.5 | 113 / 51 / 41.7 | 59 / 47 / 46.8 | 219.1 |
| 50 | 122 / 50 / 82.6 | 65 / 46 / 110.5 | 113 / 51 / 71.0 | 71 / 48 / 92.2 | 547.8 |
| 100 | 178 / 51 / 132.7 | 80 / 47 / 191.7 | 113 / 51 / 119.9 | 83 / 48 / 172.8 | 1,095.7 |
| 200 | 178 / 51 / 230.5 | 101 / 49 / 293.7 | 262 / 52 / 207.8 | 128 / 51 / 220.7 | 2,191.3 |
| 500 | 411 / 52 / 471.7 | 247 / 51 / 537.5 | 262 / 52 / 442.6 | 317 / 52 / 453.3 | 5,478.3 |

- **The empirical thresholds are fitted to these 56 frauds:** their costs are optimistic in-sample values. The Bayes thresholds use no validation label. Every minimum was unique (no D3 tie was triggered on validation).
- **Bayes vs empirical gap (a calibration diagnostic, Section 6.6):** the Bayes rule raises fewer alerts than the empirical optimum at every R ≥ 10 for LR-10. This is consistent with the 5B-3 finding that both calibrators under-predict validation risk (O/E > 1): p\* = 1/R is then applied to probabilities that are too low.
- **Break-even R (= alerts/TP = 1/precision) at the empirical thresholds:** 1.1–7.9 for LR-10 and 1.2–5.0 for HGB-14; reviewing beats no review in every scenario.
- **Bayes alert counts** (LR 46–247, HGB 44–317) equal the 5B-3 record, a cross-check of the calibrators.
- **Classical FP/FN appendix** (cost = FP + R·FN, Bayes 1/(1+R), break-even FP/TP): the same empirical thresholds were chosen at every R for both models; the Bayes rule adds at most two alerts. Full table in `step5_per_r_thresholds.by_model.*.appendix_classical_fp_fn`.
- **Figure:** `reports/figures/phase5b4_cost_per_hour.png` (hypothetical label in the title).

These are development results and inputs to the later freeze manifest (step 9). **None of them is a champion input**, and none is an operating-point recommendation.

## 5. Part B — temporal-transfer diagnostic (does not affect the champion)

> **What this is, and is not.**
> - It checks the **W1-trained decision procedure**, NOT the full-validation champion. LR-10 was selected with all validation rows; only test can evaluate it independently.
> - The difference between W1 in-sample values and Q1 mixes **selection optimism, the prevalence shift (0.108% → 0.154%) and genuine drift**. One transfer cannot separate them.
> - Scope: W2 is 2.51 h within one afternoon. A good transfer shows stability over ~2.5 h, not long-term robustness.
> - Nothing was refitted: the 28 cached score vectors and the 28 `T_cal` calibrators are reused.
> - Q2 is a retrospective oracle chosen with W2 labels: **not deployable** and never a model's performance. Regret is ≥ 0 by construction.

Windows (unchanged `split_two_time_windows`) [observed_dataset]: W1 `Time` 132,929–142,280 (2.60 h, 21,362 rows, **23 frauds**, 0.108%); W2 142,281–151,328 (2.51 h, 21,360 rows, **33 frauds**, 0.154%). One fraud is 4.3 recall points in W1 and 3.0 in W2.

### 5.1 Hyperparameters and ranking [model_generated]

| Family | W1-selected | W1 AP (in-sample, optimistic) | **Q1: AP on W2** | Q3 range (95%, i.i.d.) | Q3 10-min blocks | Q2 retrospective oracle, not deployable | Regret | Material? |
|---|---|---:|---:|---|---|---|---:|---|
| LR | **LR-12** (C = 10, balanced) | 0.808 | **0.892** | [0.798, 0.969] | [0.805, 0.960] | LR-01, 0.893 | 0.001 | no (band [0, 0.036]) |
| HGB | **HGB-14** | 0.811 | **0.916** | [0.812, 0.976] | [0.818, 0.974] | HGB-14, 0.916 | 0.000 | no (band [0, 0.058]) |

- W1 selects **LR-12, not LR-10**, for the LR family (W1 AP 0.808; spread max − median 0.087). Re-selection is unstable: across the Q3 replicates the LR choice was LR-12 37%, LR-03 34%, LR-10 19%, LR-01 7%; HGB-14 31%, HGB-10 29%, HGB-06 17%, HGB-08 13%.
- AP rises from W1 to W2 for both families. With prevalence rising from 0.108% to 0.154%, AP is expected to rise even without any change in ranking quality, so the rise is **not** evidence of improvement.
- **Ranking stability (prevalence-insensitive):** ROC-AUC W1 → W2 is 0.957 → 0.997 (LR-12) and 0.953 → 0.997 (HGB-14), from 23 and 33 frauds.

### 5.2 Replay champion and agreement [model_generated] (descriptive only)

- W1 ΔAP (HGB-14 − LR-12) = +0.003, 95% paired stratified i.i.d. interval [−0.034, +0.051] (B = 2,000, seed 0). The lower bound is not > 0, so the **replay champion is LR (LR-12)**.
- **Agreement with the full-validation champion: same family (LR), different configuration** (LR-12 vs LR-10). ΔAP on W2 of the W1-selected pair: +0.025 (HGB − LR).
- This never feeds back: the champion record is read before the replay and verified unchanged after it (Section 8).

### 5.3 Thresholds and alert volume [K: model_generated; R: simulated_outcome — HYPOTHETICAL]

**K-equivalent thresholds** (frozen on W1 as the score of the K-th ranked W1 row; on W2 the policy is `score >= t`). No W1 threshold had a tie (one row at each t).

| K (scaled) | LR-12 alerts W1 → W2 (per hour) | W2 ratio | LR-12 W2 precision / recall | HGB-14 alerts W1 → W2 (per hour) | W2 ratio | HGB-14 W2 precision / recall |
|---:|---|---:|---|---|---:|---|
| 13 | 13 → 21 (5.0 → 8.4) | 1.67 | 1.00 / 0.64 (21/33) | 13 → 22 (5.0 → 8.8) | 1.75 | 1.00 / 0.67 (22/33) |
| 25 | 25 → 33 (9.6 → 13.1) | 1.36 | 0.79 / 0.79 (26/33) | 25 → 32 (9.6 → 12.7) | 1.32 | 0.88 / 0.85 (28/33) |
| 50 | 50 → 58 (19.2 → 23.1) | 1.20 | 0.52 / 0.91 (30/33) | 50 → 49 (19.2 → 19.5) | 1.01 | 0.59 / 0.88 (29/33) |
| 125 | 125 → 97 (48.1 → 38.6) | 0.80 | 0.32 / 0.94 (31/33) | 125 → 124 (48.1 → 49.3) | 1.03 | 0.26 / 0.97 (32/33) |
| 250 | 250 → 205 (96.2 → 81.6) | 0.85 | 0.16 / 0.97 (32/33) | 250 → 220 (96.2 → 87.5) | 0.91 | 0.15 / 0.97 (32/33) |

- **Alert-volume drift:** at small K the frozen thresholds raise 32–75% more alerts per hour in W2. At K = 13 the extra W2 alerts are all frauds (precision 1.00), consistent with W2's higher fraud rate. At large K, volume falls by 15–20% for LR-12 and stays within 10% for HGB-14. The Q3 alert ranges are wide (for example LR-12, K = 25: 21–46 alerts), so a fixed threshold does not guarantee a fixed workload over 2.5 h.

> **HYPOTHETICAL (R [H]).** Empirical cost thresholds frozen on W1 (rule D3), measured on W2; cost per hour in review units (simulated).

| R [H] | LR-12: **Q1 cost/h** [Q3] · alerts/h W1 → W2 · TP/33 | Regret/h (retrospective oracle, not deployable), band | HGB-14: **Q1 cost/h** [Q3] · alerts/h W1 → W2 · TP/33 | Regret/h, band |
|---:|---|---|---|---|
| 5 | **25.5** [19.5, 35.4] · 7.7 → 11.5 · 26 | 1.2, [0.0, 11.5] | **22.7** [17.1, 32.6] · 8.9 → 12.7 · 28 | 0.4, [0.0, 9.5] |
| 20 | **67.2** [28.2, 111.4] · 7.7 → 11.5 · 26 | 25.9, [0.4, 72.8] | **52.5** [28.6, 97.1] · 8.9 → 12.7 · 28 | 21.5, [0.4, 58.1] |
| 100 | **112.6** [32.2, 447.3] · 36.6 → 33.0 · 31 | 7.6, [3.6, 381.7] | **211.7** [52.1, 409.0] · 8.9 → 12.7 · 28 | 148.8, [6.8, 323.9] |
| 500 | **430.9** [32.6, 2,197.1] · 36.6 → 33.0 · 31 | 158.4, [4.8, 1,946.2] | **250.3** [51.3, 1,801.2] · 51.2 → 51.3 · 32 | 28.2, [6.4, 1,560.9] |

All seven R values are in the results file. **No cost regret is material** at any R for either family: every observed regret lies inside the 95% band of the per-replicate regrets, so it is "not distinguishable from selection optimism and sampling noise". The Q3 ranges span an order of magnitude at large R, because a threshold chosen on 23 W1 frauds is fragile. The 10-min block sensitivity gives ranges of the same order. The HGB-14 cost at R = 50–100 exceeds its cost at R = 200, because the W1 rule kept the tight threshold up to R = 100 and missed 5 W2 frauds: an example of the selection noise Q3 measures.

**Bayes thresholds (derived, no labels) [H]:** W1 → W2 alerts per hour rise at small R (LR-12, R = 5: 6.9 → 11.1) and are stable at R = 100–200 for HGB-14 (16.2 → 16.3, 24.6 → 25.5).

### 5.4 Calibration transfer [model_generated]

| | O/E W1 (23 frauds) | O/E W2 (33 frauds) | Brier W1 → W2 |
|---|---|---|---|
| LR-12 | 1.22, Garwood [0.78, 1.83] | 1.22, [0.84, 1.71] | 0.00036 → 0.00042 |
| HGB-14 | 1.32, [0.83, 1.98] | 1.30, [0.90, 1.83] | 0.00038 → 0.00041 |

Both models under-predict in both windows by a similar factor (consistent with 5B-3). O/E did **not** move with prevalence: mean predicted probability rose with the observed rate. Brier rises with prevalence, as expected. Every interval contains 1.

### 5.5 Queue on W2 [assumed_scenario_input → simulated_outcome] — **HYPOTHETICAL**

> **HYPOTHETICAL.** Assumed capacities and SLA ≤ 2 h (4 h excluded: never binding in a 2.5-hour window). Ranges are leave-one-out ranges, not confidence intervals; the period is kept fixed when rows are left out. Leave-one-burst-out removes the fraud rows of one burst (14 bursts in W2).

| c [H] | LR-12 recall (s = 1 h), TP/33 | leave-one-15-min-block-out | leave-one-burst-out | HGB-14 recall (s = 1 h), TP/33 | Oracle |
|---:|---|---|---|---|---|
| 5 | 0.36 (12) | [0.36, 0.46] | [0.38, 0.41] | 0.36 (12) | 0.36 (12) |
| 10 | 0.70 (23) | [0.66, 0.79] | [0.66, 0.77] | 0.67 (22) | 0.76 (25) |
| 20 | 0.88 (29) | [0.86, 0.94] | [0.86, 0.93] | 0.88 (29) | 1.00 (33) |
| 50 | 0.94 (31) | [0.92, 0.97] | [0.93, 0.97] | 0.97 (32) | 1.00 (33) |

s = 2 h gives the same TP in every row. The queue transfers in the same pattern as on full validation: capacity-bound at c ≤ 10, near the oracle at c ≥ 20, and the two families within one fraud.

## 6. Interpretation

- **Part A:** under every assumed capacity, the online queue catches nearly as many frauds as retrospective fixed-K, except at c = 10, where bursts cost 3–6 frauds. LR-10 and HGB-14 are within one fraud of each other everywhere. This agrees with 5B-3: the +0.015 validation AP difference does not show up as additional frauds caught.
- **Part B:** the W1-trained procedure transfers to W2 without material regret in AP or in cost, for both families. But re-selection is unstable (LR-12 vs LR-10; four LR configurations each win more than 5% of replicates), alert volume at a frozen threshold moves by up to 75% in 2.5 h, and the Q3 cost ranges are wide. With 23 W1 frauds, these are the expected limits of any decision tuned on 2.5 hours.
- **Nothing here bears on the champion.** The replay champion (LR) happens to agree in family with LR-10; had it disagreed, the champion would be the same.

## 7. Reproducibility [V]

- Seeds: replay champion, Q3 and the 10-min sensitivity each use a fresh `default_rng(0)` (Addendum C3 "other bootstraps"). Both families' Q3 analyses therefore draw identical resamples (paired); no cross-analysis independence is claimed.
- Recorded in the JSON: NumPy 2.3.2, scikit-learn 1.9.1, SciPy 1.17.1, pandas 2.3.1, Python 3.13.6; dataset SHA-256 `76274b69…`; frozen configuration SHA-256; git state.
- **Rerun identity:** a second CLI run reproduced `reports/phase5b4_results.json` exactly except `runtime_seconds`, and both figures byte for byte.
- Part A sections are identical between the part A commit and the final file.
- Observation: when the score cache is reloaded from a pickle, the Platt fit of LR-10 differed by 1 ulp (≈ 1 × 10⁻¹⁶), from BLAS sensitivity to memory alignment. The production path (fresh fit, no pickle) matches the 5B-3 record exactly, and the hard stop stays exact. Only a development helper used the pickle.
- The result file is about 0.45 MB (target 5 MB). It stores no per-row or per-replicate arrays.

## 8. Leakage, isolation and test-set protection [V]

- **Test partition:** rows with `Time` > 151,328 are removed by time alone before any label is read (42,721 rows); nothing from test is fitted, scored or evaluated.
- **W2 label-flip test (hard stop):** the runner rebuilds W1 from a copy of validation with every W2 label flipped and re-makes every W1 decision (hyperparameters, cost thresholds, K thresholds, Bayes thresholds, replay champion). All are identical. `w1_decisions` takes W1 arrays only; W2 is not an argument. A synthetic test also confirms that the flip does reach the W2 measurements.
- **Champion isolation (hard stop + tests):** the champion block is a function of `reports/phase5b3_results.json` only, written before the replay and compared after it. Replay outputs live under `temporal_transfer_diagnostic`. Tests tamper with the replay outputs (replay champion, Q1 values) and flip W2 labels; the recorded champion stays LR-10.
- **Labels in the queue:** the simulation reads scores, times and file positions only; a test permutes labels and checks that the reviewed set is unchanged.

## 9. Tests [V]

| File | Tests | Covers |
|---|---:|---|
| `tests/test_phase5b4_step5.py` | 24 | Pre-registered queue cases Q1–Q5; label-free reviewed set; one review per busy slot; backlog vs brute force; oracle ≥ model; slot spacing; bucket edges and proration; D3 rule (review none, ties to higher threshold, inclusive ≥), classical formulation, weighted = expanded sample, operating curve = Phase 4c `threshold_curve`, Bayes and break-even identities; synthetic runner: evidence classes, no currency symbols, 12 scenarios, matched budget, score-mismatch and calibrator-mismatch hard stops, champion quoted not recomputed |
| `tests/test_phase5b4_replay.py` | 16 | W2 label flip (decisions and replay champion unchanged, W2 measurement changed); champion isolation under tampered replay outputs and flipped W2 labels; presentation order Q1 → Q3 → oracle; W2 queue excludes 4 h; fast paths = reference D3 rule, fixed-K and brute force; bursts (300 s inclusive); materiality band; class-stratified weights; 16 ten-minute units per real window; Q3 reproducibility; recorded-file checks |
| `tests/test_hypothetical_disclosure.py` | 13 (extended) | This report and the 5B-4 work-log entries added to the disclosure checks |

Full suite: **461/461** with `-W error::FutureWarning` (445 after part A; 421 before 5B-4; +40 in 5B-4 = 24 in part A + 16 in part B).

*Correction (2026-12-01, mentor review):* this line first said "485/485". That number was an arithmetic error in the report: it added all 40 new 5B-4 tests to the after-part-A total of 445, which already included part A's 24. No tests were missing or skipped. Counts checked by `unittest` collection (no rerun): 421 at `c96edb9`, 445 at `90cbe1a`, 461 at `14a5905`, unchanged since (documentation-only commits). The work log already said 461.

## 10. Deviations, interpretations and limitations

- **Interpretation D2** (owner): Q3 per family, as listed in Section 1. Logged as a documented interpretation of Section 10.3, not a design change.
- **Decision D3** (owner): the empirical threshold rule. It refines Section 6.6, which named the threshold but not its candidates or tie rule.
- **Score-match wording:** the grid file stores summaries, not score vectors; the exact match is on the summaries (Section 2).
- **Four conventions not pre-registered in the protocol — APPROVED by the mentor (2026-12-01).** Each was fixed in code before the corresponding results were computed. *(Superseded status: pending mentor review; none approved yet.)*
  1. **Matched-budget K:** the recall gap vs fixed-K (Section 9.5) uses K = the queue's number of review slots (25 / 51 / 102 / 255 on validation).
  2. **Partial-bucket proration (Section 9.4):** bucket edges `t₀ + o + j·S`, half-open, clipped to the period; a partial bucket at either end gets `floor(c·length/3600)` reviews.
  3. **Leave-one-out definitions (W2 queue ranges):** leave-one-burst-out removes only the fraud rows of one burst; leave-one-block-out removes all rows of one 15-min W2 block (11 blocks, the last 48 s); the clock (period and slots) is kept in both.
  4. **Per-replicate regret (Q3 band):** Q2 in each replicate is the W2-resample oracle: max family AP on the W2 resample, and the W2-resample cost-optimal threshold for the replicate-selected configuration.

  Related implementation details, also approved on 2026-12-01 (peak backlog, P90 interpolation, 10-min whole-block i.i.d. sensitivity): peak backlog = eligible unreviewed rows after expiry and before selection; P90 delay by NumPy linear interpolation; the 10-min sensitivity resamples whole blocks i.i.d. (16 per window, last partial) and drops zero-fraud replicates (none occurred); cost per hour divides by the nominal window duration.
- **Sample size:** 23 W1 frauds and 33 W2 frauds. Every replay range is wide and every rate moves in 3–4-point steps.
- **i.i.d. resampling** ignores temporal dependence; the 10-min block version is a sensitivity with only 16 units.
- **Scenarios:** every capacity, SLA and R is hypothetical; costs are in review units, not money.
- **Not done (out of scope):** the freeze manifest (step 9), mentor approval and test-scope acknowledgment (step 10), the final test evaluation (step 11), Phase 5C.

## 11. Mentor review (2026-12-01)

**Status: COMPLETED — MENTOR APPROVED** (2026-12-01), with one documentation correction (Section 9 test count, applied). *Earlier status at technical closure:* TECHNICALLY COMPLETED — MENTOR REVIEW PENDING.

**Mentor findings (recorded as given):**
- **Methodology:** follows protocol Sections 9.3–9.5, 6.6 and 10, with owner decisions D2 and D3.
- **Leakage controls are adequate:** the W2 label-flip hard stop, champion isolation, the label-free queue, and test rows removed by time before any label is read.
- **Interpretation is honest:** Q1, Q3 and the oracle are kept separate; the AP rise from W1 to W2 is attributed to prevalence, not to improvement; the instability of the LR configuration selection and the alert-volume drift are clearly disclosed.
- **Conventions (Section 10):** all four non-pre-registered conventions are approved (matched-budget K = queue slots; partial-bucket proration with `floor(c·length/3600)`; the leave-one-burst-out and leave-one-block-out definitions with the clock kept; per-replicate regret via the W2-resample oracle), together with the related implementation details (peak-backlog definition, P90 by linear interpolation, 10-min whole-block i.i.d. sensitivity).

**Carry-forward items for Phase 5B-5 — to be reported on test, not tuned:**
1. Alert-volume drift at frozen thresholds, especially at small K.
2. Unstable LR configuration selection (W1 selects LR-12; the full-validation champion is LR-10).
3. Under-prediction (O/E ≈ 1.2–1.3) and the gap between Bayes and empirical thresholds.
4. LR-10 and HGB-14 are operationally within one fraud of each other.

No code, experiment, result, threshold, calibration parameter or test-partition access changed in this review.
