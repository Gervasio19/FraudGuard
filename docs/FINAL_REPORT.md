# FraudGuard Final Report

> **Status: COMPLETED — MENTOR APPROVED (2026-12-01).** Mentor findings: the documentation set is complete and consistent; the post-hoc analysis (Section 7) is correctly gated and labelled, and the pattern it shows (9 of 52 test frauds and 4 of 56 validation frauds scored as ordinary traffic) is a data/feature limitation, stated without generalisation.
>
> Written in Phase 5C. It summarizes Phases 1–5. Every number comes from a committed result file and is tagged with its partition. `tests/test_delivery_consistency.py` checks the key figures against the JSON files.
> **Evidence classes.** Every table, figure and statement belongs to one of four classes: `observed_dataset` (counted from the data), `model_generated` (computed from fitted models and data), `assumed_scenario_input` and `simulated_outcome`. The last two are **hypothetical [H]**: capacities, SLAs, review minutes and the review-cost ratio R are assumed, not observed. Costs are in review units, never money. No hypothetical scenario here is an actual business outcome or saving.

## 1. Abstract

FraudGuard ranks card transactions by fraud risk on the public 2013 European card dataset (284,807 transactions over two days, 492 frauds). The project's focus is evaluation discipline rather than model novelty:
- a time-ordered split with an untouched test partition;
- a pre-registered protocol and an incumbent-by-default champion rule;
- calibration on a separate holdout;
- block-bootstrap uncertainty;
- a freeze manifest committed before the single test run.

The champion, a balanced Logistic Regression (**LR-10**), reached a test average precision of **0.695** (95% CBB 15-min interval [0.497, 0.860]; test: 52 frauds, ~6 evening hours of one day, 2013 public dataset). It ranked 37 of the 52 test frauds into its top 50 alerts. A tuned HistGradientBoosting challenger (**HGB-14**) scored +0.053 higher, but every pre-registered interval for the difference contains 0. In practice the two models catch the same frauds within one or two. Even at 500 alerts, the two models caught only 81–83% (42–43 of 52; LR-10 and HGB-14) of the test frauds; the rest score like ordinary traffic. Both calibrated models under-predict fraud: about 30% more frauds occurred than their probabilities predicted (O/E ≈ 1.3).

## 2. Problem and data [observed_dataset]

- **Task:** rank transactions so that a limited review team sees the most likely frauds first. It is a ranking problem with extreme imbalance (0.17% fraud overall), so the primary metric is **average precision (AP)**, not accuracy.
- **Data:** Kaggle `mlg-ulb/creditcardfraud`, SHA-256 `76274b69…51a89`.
  - `Time` is seconds elapsed since the first transaction. Its "hour" is elapsed hour modulo 24, not clock time.
  - `V1`–`V28` are anonymized PCA components. They are consistent with a PCA fitted on the full two days, an inherited look-ahead that cannot be fixed.
  - `Amount` is the transaction amount; `Class` is the label.
- **Features:** the 29 features `V1`–`V28` and `Amount`. `Time` is excluded as a feature, because test times lie entirely outside the training range.

## 3. Validation design

```mermaid
flowchart LR
  A["Train 0–132,928 s<br/>T_fit 0–112,553 (fit)<br/>T_cal 112,555–132,928 (calibration)"] --> B["Validation 132,929–151,328 s<br/>56 frauds: selection, calibration check,<br/>thresholds, E1/E2, W1→W2 replay"]
  B --> C["Freeze manifest<br/>(step 9, e270220)"] --> D["Acknowledgment<br/>(step 10, d84c447)"] --> E["Test 151,329–172,792 s<br/>52 frauds: scored once (step 11)"]
```

| Partition | `Time` (s) | Rows | Frauds | Prevalence | Role |
|---|---|---|---|---|---|
| Train (`T_fit`) | 0–112,553 | 159,491 | 356 | 0.223% | fit |
| Train (`T_cal`) | 112,555–132,928 | 39,873 | 28 | 0.070% | sigmoid calibration only |
| Validation | 132,929–151,328 | 42,722 | 56 | 0.131% | selection and development results |
| Test | 151,329–172,792 | 42,721 | 52 | 0.122% | final evaluation, used once |

- **Why chronological:** a model is used on future transactions, so it must be judged on later data. A random split was kept only as a secondary Phase 4 benchmark.
- **Test scope [observed_dataset]:** the test partition covers elapsed hours 18–23 of day 2 only. **18 of the 52 test frauds fall in one elapsed hour (hour 42).** The test fraud counts were known when the split was designed. Validation and test contain no night hours, which have the highest fraud rate.
- **Leakage controls:**
  - the scaler is fitted inside the pipeline on `T_fit`;
  - the calibrator sees `T_cal` only;
  - test rows are removed by `Time` before any label is read in every development runner;
  - every tie-break uses score, `Time` and file position only;
  - a label-flip test guards the window replay;
  - the final runner seals the test labels until a label-free stage is hashed.

## 4. Model development (validation; development results)

| Stage | What was done | Outcome |
|---|---|---|
| Phase 4b | Majority baseline and balanced LR on full train | LR validation AP 0.840 (`predict_proba`) |
| Phase 4c | Threshold curves and Window 1 → Window 2 transfer | No threshold selected; transfer limits documented |
| Phase 5A | Pre-registered protocol (Revision 4) | Grids, champion rule, calibration, bootstrap, cost and queue design fixed before any Phase 5 fit |
| 5B-2 | 28 configurations (12 LR, 16 HGB) on `T_fit` | Max validation AP: LR-10 0.854 (median 0.804), HGB-14 0.869 (median 0.830) |
| 5B-3 | Sigmoid calibration on `T_cal`; champion gates | E1 fails (CBB lower bounds −0.011 to −0.009 at 10/15/30 min); E2 fails (stability frequency 0.77 < 0.90) |
| 5B-3 | Champion rule | **LR-10 retained**: "no sufficient evidence for replacement", not "LR is better" |
| 5B-4 | Step-5 operations on validation; W1 → W2 replay (diagnostic only) | Thresholds per R frozen; the models are within one fraud in every queue scenario [H] |
| 5B-5 | Freeze manifest, acknowledgment, single guarded test run | One attempt, no deviation (Section 5) |

The champion rule keeps the simpler, Phase-4-validated LR unless HGB passes **both** gates:
- **E1:** the conditional paired block-bootstrap ΔAP interval is above 0 at 10, 15 and 30 min.
- **E2:** in 2,000 repeated held-out block splits, HGB wins at least 90% of the time and the median held-out ΔAP is above 0.

The rule was fixed before any score existed. It is deliberately conservative: validation ΔAP is biased toward the larger HGB grid (winner's curse), and only 56 validation frauds were available.

## 5. Final test results (final; scored once)

**Headline (pre-registered as D11 before any test scoring) [model_generated]:**

| # | Result |
|---|---|
| H1 | LR-10 test AP **0.695**, 95% CBB 15-min interval **[0.497, 0.860]** (validation 0.854) |
| H2 | LR-10: K = 50 → 37 frauds (P@50 0.74, R@50 0.71); K = 100 → 41 frauds (P@100 0.41, R@100 0.79); no ties at either cutoff |
| H3 | ΔAP = AP(HGB-14) − AP(LR-10) = 0.748 − 0.695 = **+0.053**; CBB 10 / 15 / 30 min: [−0.016, +0.124] / [−0.016, +0.119] / [−0.018, +0.115]. Confirmatory comparison on test; the champion decided at step 7 is unchanged (test never feeds back). |

![AP with intervals](../reports/figures/phase5c_ap_summary.png)
*Figure 1 (model-generated). AP with 95% CBB 15-min intervals on validation (56 frauds) and test (52 frauds, ~6 evening hours of one day, 2013 public dataset); right: the pre-registered test ΔAP envelope.*

**Secondary results [model_generated]:**
- **Reference:** a prior-only DummyClassifier has AP 0.0012 (the test prevalence). ROC-AUC (context only) is 0.975 for LR-10 and 0.962 for HGB-14.
- **Fixed K (Figure 2):** recall stops at **42 of 52 (81%)** for LR-10 and 43 of 52 for HGB-14, even at K = 500. On validation, K = 500 caught 52 of 56.
- **Calibration:** O/E (observed / expected frauds) is 1.31 for LR-10 and 1.29 for HGB-14. The CBB 15-min intervals [1.11, 1.58] and [1.09, 1.50] exclude 1, so both models under-predict fraud. Calibration slopes are 1.06 and 1.05.
- **Uncertainty:** block bootstraps with 12–36 blocks are approximate and possibly anti-conservative. Each interval is conditional on the frozen pair.

![Fixed-K recall](../reports/figures/phase5c_fixed_k_recall.png)
*Figure 2 (model-generated). Recall@K on validation and test with the oracle ceiling.*

![Test PR curves](../reports/figures/phase5c_test_pr_curves.png)
*Figure 3 (model-generated). Test precision-recall curves (52 frauds, ~6 evening hours of one day, 2013 public dataset), from the verified recomputation of Section 7.*

**Why test AP is below validation AP (descriptive; one test window cannot separate the causes):**
- validation AP was the selection statistic, so it is optimistic by construction;
- test prevalence is lower (0.122% vs 0.131%), and AP falls with prevalence;
- about 10 test frauds score like ordinary traffic (Section 7);
- 18 of the 52 frauds sit in one hour, so a single burst moves every figure.

## 6. Operational and business interpretation

This section turns the model results into the questions an operations lead would ask. **Model-generated** numbers come from the frozen models on observed data. Everything that depends on an assumed capacity, SLA, review time or cost ratio is **hypothetical [H]**: an assumed scenario input with a simulated outcome, never an observed business result. All figures in this section are on test (52 frauds, ~6 evening hours of one day, 2013 public dataset) unless marked validation.

### 6.1 How many alerts, and how many frauds do they catch? [model_generated]

Reviewing the top K transactions of the whole test period:

| K (alerts) | Alerts per hour of traffic | LR-10 frauds caught (precision) | HGB-14 frauds caught (precision) |
|---|---|---|---|
| 25 | 4.2 | 24 (0.96) | 25 (1.00) |
| 50 | 8.4 | 37 (0.74) | 38 (0.76) |
| 100 | 16.8 | 41 (0.41) | 39 (0.39) |
| 250 | 41.9 | 42 (0.17) | 42 (0.17) |
| 500 | 83.9 | 42 (0.08) | 43 (0.09) |

**Reading:**
- Most of the value is in the first 50–100 alerts. Beyond K = 100, each extra fraud costs many more false alarms.
- Fixed K is retrospective (it ranks the whole period at once), so it is an upper reference for a real-time process.
- **Fraud value captured** at K = 50 is 0.58 of the total fraud amount for LR-10 and 0.61 for HGB-14. Without the single largest fraud amount, the figures are 0.44 and 0.48: one transaction moves the value share by 10–14 points.

### 6.2 What does a review team of a given size catch? — **HYPOTHETICAL [H]**

A simulated real-time queue [simulated_outcome]:
- Alerts arrive in time order. An assumed team reviews c alerts per hour [assumed_scenario_input], always taking the highest-scored eligible alert.
- An alert expires if it is not reviewed within the assumed SLA.

| Assumed capacity [H] | SLA 1 h [H] | SLA 2 h [H] | Oracle (labels as scores), SLA 2 h |
|---|---|---|---|
| 5 reviews per hour | LR 24 / HGB 23 | LR 27 / HGB 24 | 29 |
| 10 reviews per hour | 34 / 33 | 37 / 36 | 52 |
| 20 reviews per hour | 40 / 41 | 41 / 40 | 52 |
| 50 reviews per hour | 42 / 42 | 42 / 42 | 52 |

Frauds caught within the SLA, out of 52 (simulated, hypothetical).

**Reading [H]:**
- At 5 reviews per hour the team is the bottleneck: the ~6-hour period has only 29 review slots for 52 frauds, so even perfect ranking catches 29.
- From 20 reviews per hour on, the ranking is the bottleneck: both models stop near 42.
- The two models differ by at most one fraud in 11 of 12 assumed scenarios.
- The leave-one-15-min-block-out ranges move recall by up to about 0.06 (report `PHASE_5B_5_REPORT.md`, Section 3.3).

### 6.3 When is reviewing worth it? Cost per review-cost ratio R — **HYPOTHETICAL [H]**

**Assumed cost model [assumed_scenario_input]:**
- every alert costs 1 review unit;
- a missed fraud costs R units;
- R ∈ {5, …, 500} is an assumed ratio, not a measured loss.

The thresholds were frozen on validation and applied unchanged to test.

| Assumed R [H] | LR-10, frozen empirical threshold: alerts / frauds / cost per hour [H] | No review, cost per hour [H] |
|---|---|---|
| 5 | 38 / 34 / 21.5 | 43.6 |
| 20 | 84 / 39 / 57.7 | 174.4 |
| 100 | 147 / 41 / 209.2 | 872.2 |
| 500 | 338 / 42 / 895.3 | 4,360.8 |

**Reading [H]:**
- Under every assumed R, reviewing at the frozen threshold costs far less per hour, in review units, than no review.
- The remaining cost is dominated by the ~10 frauds that no threshold reaches.
- The Bayes threshold (calibrated p ≥ 1/R) and the empirical threshold trade places across R; neither is consistently better. These are simulated outcomes under assumed costs, not savings.

### 6.4 Alert volume over time [model_generated]

- Frozen thresholds raised **fewer** alerts per hour on test than on validation: 65–93% of the validation rate.
- Part of this is traffic: test had 7,166 transactions per hour against 8,359 on validation [observed_dataset].
- In the earlier W1 → W2 replay, the same kind of thresholds raised 32–75% **more** alerts.
- **Operational reading:** a fixed score threshold does not fix the workload, so alert volume needs monitoring.

### 6.5 Calibration and decisions [model_generated]

- About 30% more frauds occurred on test than both models' calibrated probabilities predicted (O/E ≈ 1.3, CBB interval excludes 1), as on validation (1.22 and 1.31); equivalently, the predicted totals are about 24% too low.
- A probability threshold such as p ≥ 1/R [H] therefore alerts less than a cost-minimizing rule would intend.
- Ranking metrics (AP, K, queue) are unaffected, because calibration is monotone.

### 6.6 What would not transfer to production [H where stated]

- **Data scope:** two days in 2013, test = six evening hours of one day; no night traffic, no seasonality, no newer fraud patterns.
- **Labels:** delayed and imperfect chargeback labels in practice; here labels are complete and immediate.
- **Features:** anonymized PCA components, fitted on the full two days.
- **Hypothetical inputs:** every capacity, SLA, review time and cost ratio above is assumed [H].
- **Prevalence:** a deployment would see a different prevalence and would need its own calibration check.
- **Deployment would also need:** monitoring of alert volume and O/E, periodic recalibration, and a rule for when to retrain. These were not built here: there are no stored models or serving system. The read-only results dashboard (Phase 5C-d, `app/`) shows only the committed result files.

## 7. Post-hoc analysis of frauds missed by both models

**Label: post-hoc, exploratory, after test results were seen.** It describes the final test result and never fed back into any model, threshold, champion or headline.

**Method.**
- Test scores were never stored, so the frozen pipeline was recomputed without any change. A verification gate ran before any label was read:
  - the D8 refit gate;
  - the label-free stage rebuilt and identical to the committed one;
  - test AP and TP@K reproduced exactly.
- The run lock, the manifest and the final results file were only read; their SHA-256 was checked before and after.
- **Definition:** a fraud is "missed by both" if it ranks below position 500 for both models, i.e. it is never caught at any frozen K. K = 100 is a secondary cut.

**Findings (test: 52 frauds, ~6 evening hours of one day, 2013 public dataset) [model_generated]:**

| | Missed by both at K = 500 | Caught by at least one |
|---|---|---|
| Frauds | **9 of 52** | 43 |
| Median amount | 19.95 | 4.90 |
| Amount range | 0.00–1,096.99 | 0.00–1,504.93 |
| In elapsed hour 42 | 3 | 15 |
| In a multi-fraud burst | 8 | 36 |
| Median rank, LR-10 / HGB-14 | 4,991 / 3,617 | 23 / 22 |
| Highest calibrated p, LR-10 / HGB-14 | 0.0012 / 0.0005 | 1.00 / 0.97 |

- The 9 are spread over elapsed hours 42–47, not concentrated in the burst hour: 15 of the 18 hour-42 frauds were caught.
- They are not marginal misses: their median rank is in the thousands, and both models give them probabilities near the base rate.
- 4 of the 8 burst members share a burst with a fraud that was caught. The models see them as ordinary transactions, not as near-misses.
- Amounts are not unusually small: the median 19.95 compares with 16.00 for legitimate test transactions.
- Validation shows the same picture on a smaller scale: **4 of 56** validation frauds were missed by both at K = 500, all members of multi-fraud bursts, and 4 of 4 shared a burst with a caught fraud.
- At K = 100, 11 test frauds and 7 validation frauds are missed by both.

![Missed frauds](../reports/figures/phase5c_missed_frauds.png)
*Figure 4 (model-generated; post-hoc, exploratory, after test results were seen). Best rank of each test fraud over time; crosses mark the 9 frauds missed by both models at K = 500.*

**Limits:** the groups were defined after the results were seen, and the counts (9 and 4) are too small for any pattern to generalize. No model, threshold or feature change is proposed or evaluated here; ideas are listed in Section 11.

## 8. Limitations

1. **Small and narrow test set:** 52 frauds in six evening hours of one day; 18 in one hour. All intervals are wide; H1 spans 0.36 in AP.
2. **One dataset, two days, 2013:** no evidence about other periods, merchants, regions or current fraud.
3. **Inherited data issues:** PCA consistent with a full-period fit (look-ahead); duplicate feature rows (all non-fraud, negligible AP effect); time information inside the V-features.
4. **Selection:** validation results are optimistic by selection. Only test is selection-free, and only conditional on the frozen pair.
5. **Uncertainty methods:** block bootstraps with 12–36 blocks are approximate and possibly anti-conservative. Leave-one-out ranges are not confidence intervals.
6. **Hypothetical operations:** capacities, SLAs, review minutes and R are assumed [H]; no real cost or capacity was provided.
7. **Label sealing was enforced in code, not memory:** `pandas` read the whole CSV, test labels included. Nothing can prove that no person ever looked at the file.
8. **Champion rule power:** with 56 validation frauds, a genuinely better HGB could still fail E1 and E2.

## 9. Reproducibility

Every result is a committed JSON file, written under the storage policy (≤ 5 MB target; the 9.1 MB Phase 4c file is a documented exception). Step-by-step instructions, commands, expected outputs and runtimes are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

- **Seeds:** models 42; bootstraps use a fresh `default_rng(0)` per analysis (E2 and the `T_cal` bootstrap use 42).
- **Pinned environment:** Python 3.13, NumPy 2.3.2, scikit-learn 1.9.1.
- **Freeze record:**
  - The freeze manifest `reports/phase5_freeze_manifest.json` holds every frozen decision and pins the development files by SHA-256.
  - The run lock records the single test run: started → label_free_done → labels_joined → completed.
  - `python -m src.reproducibility.verify_final` checks this record without reading data.
- **Test suite:** 540 `unittest` tests, synthetic wherever a fit is involved.
- **Live results dashboard:** [https://minhduc-fraudguard.streamlit.app/](https://minhduc-fraudguard.streamlit.app/) (Phase 5C-d). Read-only, built only from the committed result JSON files; source in `app/`; the free app may take about 30 seconds to wake up.

## 10. Methodological lessons

- **Selection optimism is real and measurable.** Validation AP 0.854 became 0.695 on test for the same frozen model. The pre-registered gates kept a +0.015 validation advantage from promoting the more complex model.
- **Pre-registration changes what a result means.** Because the headline, thresholds and wording were frozen before scoring, the test result is a confirmation of a decision, not a search.
- **Calibration and ranking are different questions.** The same model can rank well (AP) and still under-predict probabilities (O/E ≈ 1.3).
- **Uncertainty must respect time.** Frauds come in bursts, so i.i.d. resampling understates uncertainty; block bootstraps and leave-one-burst-out ranges are the honest default here.
- **Operations depend on assumptions.** Capacity and cost results are only as good as the assumed inputs, so they are labelled hypothetical everywhere.

## 11. Future work (optional; ideas only, none was tested)

- Investigate the transactions that score like ordinary traffic (Section 7) on new data, for example features that describe a card's or a burst's recent history, which this dataset does not provide.
- Evaluate on more periods (rolling-origin evaluation) to measure drift in alert volume and calibration.
- Monitoring and periodic recalibration rules for alert volume and O/E.
- A cost model with measured review cost and loss, replacing the assumed R [H].

## 12. Further reading

- Phase reports: `docs/reports/` (Phases 1–4 retrospective reports; `PHASE_5B_0` … `PHASE_5B_5`).
- Protocol: `docs/phase_5a_experimental_protocol.md`.
- Executive summary: [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md).
- Live results dashboard: [https://minhduc-fraudguard.streamlit.app/](https://minhduc-fraudguard.streamlit.app/).
- Technical documentation: [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md).
- Work log: `docs/WORK_LOG.md`.
