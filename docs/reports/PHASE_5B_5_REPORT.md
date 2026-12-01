# Phase 5B-5 Report — Freeze Manifest, Test-Scope Acknowledgment and the Final Test Evaluation

> **Status (2026-12-01): COMPLETED — MENTOR APPROVED (2026-12-01).** Mentor findings in Section 7. The test partition is now **closed**.
> *Superseded status (technical completion, `87b548c`):* TECHNICALLY COMPLETED — MENTOR REVIEW PENDING. Protocol Section 4.2 steps 9–11. Runner and synthetic tests in `ca103cf` (5B-5a); frozen manifest in `e270220` (5B-5b, step 9); test-scope acknowledgment and approval in `d84c447` (step 10); the single guarded test run (step 11, 5B-5c) completed on its **first attempt** with no guard refusal, no hard stop and no deviation. 515/515 tests pass. Formal mentor review of the test results is pending and not claimed.
> **Result type:** **final** results on the test partition (42,721 rows, 52 frauds), scored once with the frozen pipelines. **The champion is unchanged: LR-10.** Test results never feed back into any decision.
> **Results file:** `reports/phase5_final_test_results.json` (402,517 bytes; under the 5 MB target). Label-free stage: `reports/phase5b5_label_free_stage.json`. Run lock: `reports/phase5b5_run_lock.json`. Manifest: `reports/phase5_freeze_manifest.json`.
> **Evidence labels:** every number below is `observed_dataset`, `model_generated`, `assumed_scenario_input` or `simulated_outcome`. The last two are **hypothetical [H]**: capacities, SLAs and the review-cost ratio R are assumed, not observed, and costs are in review units, not money. No hypothetical scenario below is an observed business outcome.

## 1. Test-scope statement (acknowledged at step 10) [observed_dataset]

The test partition represents **hour values 18–23 (elapsed hour modulo 24, not clock time) of the second day** of one approximately 48-hour dataset: `Time` 151,329–172,792, **42,721 transactions, 52 frauds, prevalence 0.1217%**. The run confirmed all three figures (rows, frauds, elapsed hours 18–23) against the Phase 3 record before reporting.

The project owner (Nguyen Minh Duc) explicitly acknowledged on 2026-12-01, recorded in commit `d84c447`:
- the test covers hour values 18–23 of day 2 only: 42,721 rows, 52 frauds, prevalence 0.1217%;
- **18 of the 52 frauds fall in one elapsed hour (hour 42)**, so test intervals are wide and results depend heavily on that burst;
- the test fraud counts were known when the split was designed (Phase 3);
- the test cannot show long-term robustness and cannot change the champion.

Any result below describes model behaviour in that window at that prevalence. It does not describe night-time traffic, other days, or production performance.

## 2. Pre-registered headline (decision D11) [model_generated; tag: final]

Fixed in the manifest before any test scoring. The report leads with exactly these three results; everything after Section 2 is secondary or descriptive.

| # | Quantity | Test result | 95% interval | Validation (development) for context |
|---|---|---|---|---|
| **H1** | LR-10 average precision (uncalibrated `decision_function`) | **0.695** | CBB 15-min, B = 5,000: **[0.497, 0.860]** | 0.854 |
| **H2** | LR-10 at K = 50 | **TP 37: P@50 = 0.740, R@50 = 0.712** | tie range TP [37, 37] (no boundary ties) | TP 44 of 56 |
| **H2** | LR-10 at K = 100 | **TP 41: P@100 = 0.410, R@100 = 0.788** | tie range TP [41, 41] (no boundary ties) | TP 49 of 56 |
| **H3** | Paired ΔAP = AP(HGB-14) − AP(LR-10) | **+0.053** (0.748 − 0.695) | CBB 10 min **[−0.016, +0.124]**; 15 min **[−0.016, +0.119]**; 30 min **[−0.018, +0.115]** | +0.015 |

**H3 statement (decision D7, fixed before any test result):** *Confirmatory comparison on test; the champion decided at step 7 is unchanged (test never feeds back).*

- Every H3 interval in the envelope contains 0. The share of replicates with ΔAP ≤ 0 is 16.5% / 16.9% / 18.8% at 10 / 15 / 30 min. This is **no evidence of a difference** at this sample size, not evidence of equivalence. It is also not a probability that HGB is better.
- No replicate had zero frauds (0 of 5,000 dropped at every block length).

## 3. Secondary results

### 3.1 Ranking and the paired comparison [model_generated]

| | LR-10 | HGB-14 | DummyClassifier (prior), reference |
|---|---|---|---|
| Average precision | 0.6951 | 0.7478 | 0.00122 (= test prevalence; constant score fitted on `T_fit`) |
| ROC-AUC (context only) | 0.975 | 0.962 | 0.5 by construction |
| AP cross-check against scikit-learn (recorded, not a gate) | difference 1.1e-16 | difference 0 | — |

Conditional paired bootstrap of ΔAP (observed +0.0528), 95% percentile intervals:

| Block length | CBB (B = 5,000, primary) | MBB (B = 2,000) | Stationary (B = 2,000) |
|---|---|---|---|
| 5 min | [−0.018, +0.131] | [−0.017, +0.130] | [−0.017, +0.124] |
| 10 min | [−0.016, +0.124] | [−0.015, +0.123] | [−0.017, +0.123] |
| 15 min | [−0.016, +0.119] | [−0.017, +0.120] | [−0.018, +0.120] |
| 30 min | [−0.018, +0.115] | [−0.017, +0.115] | [−0.016, +0.113] |

- **Cross-checks.** In the 15-min block jackknife (24 blocks), ΔAP stays between +0.002 and +0.061 whenever any one block is left out; the jackknife SE is 0.051. The stratified i.i.d. continuity interval is [−0.023, +0.129].
- **Agreement across schemes.** All schemes and lengths agree to within about 0.01 on each bound.
- **Interval width.** LR-10's own AP interval is wide, [0.497, 0.860] at CBB 15 min. HGB-14's is [0.578, 0.868].

### 3.2 Fixed-K grid [model_generated; analyst-hours are hypothetical [H]]

Exact K under the Section 9.2 key. No K is tie-sensitive on test.

| K | LR-10 TP | P@K | R@K | HGB-14 TP | P@K | R@K | Oracle recall ceiling | ΔTP (HGB − LR), paired CBB 15 min |
|---|---|---|---|---|---|---|---|---|
| 25 | 24 | 0.960 | 0.462 | 25 | 1.000 | 0.481 | 0.481 | +1 [−2, +3] |
| 50 | 37 | 0.740 | 0.712 | 38 | 0.760 | 0.731 | 0.962 | +1 [−3, +4] |
| 100 | 41 | 0.410 | 0.788 | 39 | 0.390 | 0.750 | 1.000 | −2 [−3, 0] |
| 250 | 42 | 0.168 | 0.808 | 42 | 0.168 | 0.808 | 1.000 | 0 [−3, +2] |
| 500 | 42 | 0.084 | 0.808 | 43 | 0.086 | 0.827 | 1.000 | +1 [−2, +3] |

- **Recall plateaus at about 81–83%.** Even at K = 500 (about 84 alerts per hour), LR-10 misses 10 of the 52 frauds and HGB-14 misses 9. These frauds score below the 500th-ranked row (Section 3.5, last K-band). On validation, K = 500 caught 52 of 56.
- **Fraud value captured.** At K = 50 it is 0.575 (LR) and 0.609 (HGB); from K = 250 on, 0.619 and 0.721. With the single largest fraud amount removed from both numerator and denominator (the approved leave-largest-out convention), these become 0.438 / 0.483 and 0.496 / 0.631. The largest fraud is reviewed by both models from K = 50 on, so one transaction moves the value share by 10–14 points.
- **Workload.** The fixed-K alert rate is K / 5.96 h: 4.2, 8.4, 16.8, 41.9 and 83.9 alerts per hour. FP per TP at K = 100 is 1.44 (LR) and 1.56 (HGB). Analyst-hours under the assumed review minutes are in `fixed_k_workload` and are **hypothetical [H]**.

### 3.3 Time-based queue [assumed_scenario_input → simulated_outcome] — **HYPOTHETICAL [H]**

Twelve assumed (capacity c per hour, SLA s) scenarios, Section 9.3 event ordering, queue clock = first and last test `Time`. Ranges are leave-one-15-min-block-out (24 blocks) and leave-one-burst-out (19 fraud bursts, sizes 1–9). **They are not confidence intervals.** The SLA 4 h rows are weakly identified on a 5.96 h period (D10).

| c / h | SLA | LR-10 TP (recall) | LR recall, block range | LR recall, burst range | HGB-14 TP (recall) | Oracle TP | HGB − LR |
|---|---|---|---|---|---|---|---|
| 5 | 1 h | 24 (0.462) | 0.429–0.533 | 0.429–0.522 | 23 (0.442) | 29 | −1 |
| 5 | 2 h | 27 (0.519) | 0.490–0.600 | 0.490–0.587 | 24 (0.462) | 29 | −3 |
| 5 | 4 h | 28 (0.538) | 0.538–0.622 | 0.549–0.609 | 27 (0.519) | 29 | −1 |
| 10 | 1 h | 34 (0.654) | 0.630–0.717 | 0.605–0.717 | 33 (0.635) | 47 | −1 |
| 10 | 2 h | 37 (0.712) | 0.674–0.756 | 0.667–0.740 | 36 (0.692) | 52 | −1 |
| 10 | 4 h | 37 (0.712) | 0.694–0.776 | 0.689–0.761 | 38 (0.731) | 52 | +1 |
| 20 | 1 h | 40 (0.769) | 0.739–0.816 | 0.733–0.800 | 41 (0.788) | 52 | +1 |
| 20 | 2 h | 41 (0.788) | 0.761–0.816 | 0.756–0.820 | 40 (0.769) | 52 | −1 |
| 20 | 4 h | 41 (0.788) | 0.761–0.816 | 0.756–0.820 | 41 (0.788) | 52 | 0 |
| 50 | 1 h | 42 (0.808) | 0.778–0.837 | 0.778–0.840 | 42 (0.808) | 52 | 0 |
| 50 | 2 h | 42 (0.808) | 0.778–0.837 | 0.778–0.840 | 42 (0.808) | 52 | 0 |
| 50 | 4 h | 42 (0.808) | 0.778–0.837 | 0.778–0.840 | 42 (0.808) | 52 | 0 |

- **Capacity binds at the low end.** At c = 5 per hour, about 29 review slots cannot cover the burst: even the oracle catches only 29 of 52. At c = 10 the oracle reaches 47 with a 1 h SLA and 52 with 2–4 h, while the models reach 33–38.
- **Above c = 20, the models hit their ranking ceiling.** It is about 42 frauds, not a capacity limit (compare the fixed-K plateau).
- **Drain sensitivity** adds frauds only at SLA 4 h. LR goes 28 → 33 at c = 5; HGB goes 27 → 30 at c = 5 and 38 → 40 at c = 10.

### 3.4 Cost per R at the frozen thresholds [assumed_scenario_input → simulated_outcome] — **HYPOTHETICAL [H]**

Cost per hour in review units = (alerts + R · missed frauds) / 5.96 h. Thresholds are the ones frozen on validation (empirical: owner rule D3; Bayes: p\* = 1/R on the frozen `T_cal` sigmoid). **No test optimum or regret is computed (D4).** The ranges in brackets are the leave-one-15-min-block-out range of the empirical cost per hour.

| R [H] | LR-10 empirical: alerts / TP / cost per h [block range] | LR-10 Bayes: alerts / TP / cost per h | HGB-14 empirical: alerts / TP / cost per h | HGB-14 Bayes: alerts / TP / cost per h | No review, cost per h |
|---|---|---|---|---|---|
| 5 | 38 / 34 / 21.5 [19.0–21.5] | 34 / 33 / 21.6 | 47 / 38 / 19.6 | 42 / 37 / 19.6 | 43.6 |
| 10 | 84 / 39 / 35.9 [31.7–35.9] | 42 / 35 / 35.6 | 47 / 38 / 31.4 | 45 / 38 / 31.0 | 87.2 |
| 20 | 84 / 39 / 57.7 [50.2–57.7] | 54 / 38 / 56.0 | 100 / 39 / 60.4 | 53 / 38 / 55.9 | 174.4 |
| 50 | 101 / 41 / 109.2 [91.7–109.2] | 61 / 39 / 119.3 | 100 / 39 / 125.8 | 63 / 38 / 128.0 | 436.1 |
| 100 | 147 / 41 / 209.2 [174.4–209.0] | 73 / 39 / 230.3 | 100 / 39 / 234.8 | 79 / 38 / 248.1 | 872.2 |
| 200 | 147 / 41 / 393.7 [325.4–393.5] | 92 / 40 / 418.0 | 198 / 41 / 402.2 | 107 / 41 / 386.9 | 1,744.3 |
| 500 | 338 / 42 / 895.3 [724.7–894.3] | 213 / 42 / 874.3 | 198 / 41 / 955.7 | 234 / 41 / 961.7 | 4,360.8 |

- At every assumed R, both thresholds of both models cost far less per hour than no review. Most of the remaining cost comes from the 10–11 frauds that no threshold reaches.
- Neither threshold type wins at every R. For LR-10, empirical is cheaper at R = 5 and R = 50–200, Bayes at R = 10, 20 and 500. For HGB-14, Bayes is cheaper at R = 10, 20 and 200, empirical at R = 50, 100 and 500, and they are equal at R = 5. The differences are small next to the leave-one-out ranges (CF3, Section 4).

### 3.5 Calibration (frozen C-A sigmoid only; D9) [model_generated]

| | LR-10 | HGB-14 | Validation for context (LR / HGB) |
|---|---|---|---|
| O/E (52 observed / Σp) | **1.311** (E = 39.7) | **1.292** (E = 40.2) | 1.221 / 1.308 |
| O/E, exact Poisson (Garwood) 95% | [0.979, 1.720] | [0.965, 1.694] | |
| O/E, CBB 15 min, B = 5,000 | [1.106, 1.576] | [1.088, 1.498] | |
| Calibration intercept (profile 95%; CBB) | 0.78 [0.33, 1.18]; [0.31, 1.12] | 0.72 [0.26, 1.14]; [0.22, 1.09] | 0.59 / 0.74 |
| Calibration slope (profile 95%; CBB) | 1.06 [0.92, 1.21]; [0.76, 1.38] | 1.05 [0.93, 1.19]; [0.93, 1.23] | 1.25 / 1.33 |
| Brier skill vs constant prevalence (CBB) | 0.596 [0.409, 0.733] | 0.633 [0.444, 0.766] | 0.702 / 0.698 |
| Log loss | 0.00338 | 0.00297 | |

- **Ranking preserved.** AP on the calibrated logits equals AP on the raw scores.
- **Paired difference.** The LR − HGB difference in Brier and in log loss has an interval containing 0.
- **No failed fits.** Every calibration-evaluation replicate had frauds and fitted; no replicate had a slope ≤ 0.
- **Reliability.** In both models, the only interpretable decade bin (≥ 5 observed and expected frauds) is [0.1, 1]: observed rate 0.83 vs mean p 0.74 (LR), 0.84 vs 0.73 (HGB). In the test K-derived bands (edges computed label-free before the join), the top 25 hold 24 and 25 frauds. The 26–50 band holds 13 frauds in both models against 7.0 (LR) and 10.5 (HGB) expected. Below the 500th row, 10 (LR) and 9 (HGB) frauds sit against about 6 expected. Most bins are flagged "not interpretable" and are not summarized into a single number.
- 52 positives cannot separate miscalibration of roughly 25–30% from noise. ECE is not reported.

## 4. Carry-forward checks CF1–CF4 (decision D6; descriptive, no cutoffs, nothing tuned)

**CF1: alert-volume drift** [model_generated for K; simulated_outcome [H] for R]. Computed in the label-free stage, before the join.

| Frozen threshold | Test / validation alerts per hour, LR-10 | HGB-14 |
|---|---|---|
| Validation score@K, K = 25 / 50 / 100 / 250 / 500 | 0.86 / 0.67 / 0.77 / 0.75 / 0.73 | 0.93 / 0.79 / 0.79 / 0.66 / 0.75 |
| Empirical cost thresholds, R = 5 … 500 [H] | 0.66–0.77 | 0.65–0.76 |

The drift reverses sign relative to the W1 → W2 replay (+32–75% there). On test the frozen thresholds raise **fewer** alerts per hour, about 65–93% of the validation rate. Part of this is plain traffic volume: test has 7,166 transactions per hour against 8,359 on validation (ratio 0.86, [observed_dataset]). The rest is a lower share of high scores (the test K-derived edges sit slightly below validation's, e.g. LR score@50 = 9.51 vs 10.43). The small-K instability flagged in 5B-4 is visible again: K = 50 moves most for LR (0.67).

**CF2: LR configuration instability.** A validation-stage limitation: W1 selected LR-12, full validation LR-10 (5B-4). No other LR configuration was scored on test, so test cannot speak to it.

**CF3: under-prediction and the Bayes-vs-empirical gap.** Test O/E is 1.31 (LR) and 1.29 (HGB), against 1.22 and 1.31 on validation. The CBB 15-min intervals [1.11, 1.58] and [1.09, 1.50] exclude 1, while the Garwood intervals only just include it. Both calibrated models keep **under-predicting fraud by about 30%** on test, consistent with validation. Cost per hour of empirical minus Bayes, by R [H]: LR −0.2, +0.3, +1.7, −10.1, −21.1, −24.3, +21.0; HGB 0.0, +0.3, +4.5, −2.2, −13.3, +15.3, −6.0. There is no consistent sign: the gap is a calibration diagnostic, not evidence that either rule is better.

**CF4: operational equivalence.**
- **Fixed K:** ΔTP@K (HGB − LR) is +1, +1, −2, 0, +1 at K = 25 … 500. Every paired CBB interval contains 0.
- **Queue [H]:** the difference is −3 to +1 frauds over the 12 scenarios. It is within one fraud in 11 of 12; the exception is c = 5 per hour with a 2 h SLA (−3, favouring LR).

The two models remain operationally within about one fraud of each other, as on validation, even though HGB's test AP is 0.053 higher.

## 5. Interpretation and limitations

**What the test says.**
- **Development optimism.** The frozen champion LR-10 ranks frauds clearly better than chance on unseen hours: AP 0.695 against a 0.0012 baseline, and 37 of the top 50 alerts are frauds. Its AP is well below the validation value (0.854). The direction is expected: validation AP was the selection statistic, so it is optimistic by construction.
- **Other contributors to the drop.** Test prevalence is lower (0.122% vs 0.131%), and AP falls with prevalence. A group of about 10 frauds scores like ordinary traffic. One test window cannot separate these causes from genuine drift.
- **HGB vs LR.** HGB-14 has the higher test AP (+0.053), and the leave-one-block-out jackknife keeps the sign. But every pre-registered H3 interval contains 0. At equal alert volume the models differ by at most two frauds. Under D7 the champion stays LR-10. This is a pre-registered rule applied as written, not a finding that LR is better: the test does not establish a difference in either direction.

**Limitations (stated plainly).**
- **52 frauds, one 6-hour window, one burst.** 18 of the 52 frauds fall in elapsed hour 42, and the largest of the 19 fraud bursts has 9 frauds. All intervals are wide (H1 spans 0.36 in AP), and the queue and cost ranges move by one fraud per burst. Block bootstraps with 12–36 blocks are approximate and possibly anti-conservative.
- **Scope.** Evening hours of day 2 only: no night traffic, no other days, no production evidence. The test fraud counts were known when the split was designed.
- **Conditional uncertainty only.** The CBB intervals treat the frozen pair as fixed. On test this is the confirmatory comparison because no selection used test, but it does not cover how a different development sample would have chosen.
- **Hypothetical scenarios.** Every capacity, SLA, R, cost and analyst-hour figure is an assumed input or a simulated outcome [H], not an observed business result.
- **Label sealing.** Sealing was enforced in code: labels were sealed at the split and readable only after the label-free hash and the `labels_joined` marker. It is not memory isolation: `pandas` read the full CSV, test labels included, before the split. Nothing can prove that no person ever looked at the CSV.
- **Inherited issues:** the dataset-level PCA look-ahead (Phase 2) and the model-input duplicates (Phase 3) are unchanged.

## 6. Reproducibility and leakage record [V]

| Item | Value |
|---|---|
| Code commit recorded in the manifest | `ca103cf` (runner, schema 2, guards; 515 tests) |
| Freeze commit (manifest first added; step 9) | `e270220` |
| Acknowledgment commit (step 10; D2 diff check: only the five acknowledgment fields changed) | `d84c447`, commit time 2026-12-01 14:31:02 UTC |
| Manifest SHA-256 / git blob at the run | `00f6766142b1070af40fc92ed544b67df5287bf4323a8452159416ac06de6902` / `d929d3be` |
| Guarded code changed since `ca103cf` | none (first attempt) |
| Pinned development files | 5 files, SHA-256 verified before the run |
| Dataset SHA-256 | `76274b69…51a89`, matched; NumPy 2.3.2 |
| Run lock (one attempt) | `started` 14:31:10Z → `label_free_done` 14:31:23Z → `labels_joined` 14:31:23Z → `completed` 14:34:04Z |
| Run start after the acknowledgment commit | yes (8.6 s later; checked by the runner) |
| Label-free stage SHA-256 (recorded in the lock before the join) | `54af42f453a68deb758af16cabebb1c6e505d5bee5168499d0592a73179dd848` |
| Final results SHA-256 | `0961bd9d6d29632634e1a84f2e9d4d9d29e96455960b6124c147afa989cdd8e9` |
| Refit gate D8 | passed: validation and `T_cal` summaries and both calibrators (A, B) identical to the records |
| Post-join checks | every fixed-K reviewed set, queue reviewed set and threshold alert set matched its label-free hash; test K edges unchanged |
| Seeds | models 42; bootstraps fresh `default_rng(0)` per analysis |
| Runtime | about 3 minutes (refit 11 s, paired bootstrap 60 s, queue 47 s, calibration 53 s) |

**Safeguards.**
- **Before any data was read:** the refusal matrix (Section 3 of the 5B-5a design).
- **D3 sealed labels:** the labels could be read only after the label-free stage was written and hashed and `labels_joined` was recorded.
- **D8 refit gate:** passed before any test row was scored.
- **Run once:** a completed lock means the run is never repeated (D12).

**Deviations: none.**
- No guard refused and no hard stop fired.
- No rerun.
- No frozen value, metric list, headline or wording was changed after the labels were joined.

**Tests.** 515/515 pass (`unittest`, `-W error::FutureWarning`), rerun after the test. The 5B-5 suites are synthetic only. After the run (lock already `completed`), this report was added to the documents checked by `tests/test_hypothetical_disclosure.py`; no test was added or removed, and no runner code changed.

## 7. Mentor review (2026-12-01)

**Status: COMPLETED — MENTOR APPROVED** (2026-12-01). *Earlier status:* pending.

**Mentor findings (recorded as given):**
- **Execution:** steps 9–11 were executed exactly as pre-registered: one attempt, lock `completed`; the label-free hash was recorded before the join and re-verified; the run started after the acknowledgment commit; no deviation.
- **Interpretation:** honest and correctly hedged. The headline (H1–H3) leads. The AP drop from 0.85 to 0.70 is explained by selection optimism on validation, the hour-42 burst and hard-to-detect frauds. H3 is reported as "no evidence of a difference", not as equivalence or LR superiority. The block-bootstrap intervals are flagged as approximate and possibly anti-conservative. The hypothetical labels are kept.

**Key final findings carried into Phase 5C:**
1. A recall ceiling of about 81%: about 10 test frauds score like normal traffic.
2. LR-10 and HGB-14 are operationally within 1–2 frauds of each other.
3. Persistent under-prediction: O/E ≈ 1.3, and the CBB interval excludes 1.
4. Test alert volume is below validation's, partly because of lower traffic.

**The test partition is now closed.** It must never be re-scored for development, tuning, model changes or threshold changes.

Not started: Phase 5C. `docs/FINAL_REPORT.md` remains a placeholder.
