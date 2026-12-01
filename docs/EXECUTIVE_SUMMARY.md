# FraudGuard — Executive Summary

**What it is.** An end-to-end study of ranking card transactions by fraud risk so that a limited review team sees the most likely frauds first. Built on the public 2013 European card dataset (284,807 transactions over two days, 492 frauds). The emphasis is on trustworthy evaluation: a time-ordered split, decisions fixed in advance, and a test set used exactly once.

## Results

- **Detection.** On the held-out test period (52 frauds, ~6 evening hours of one day, 2013 public dataset), the chosen Logistic Regression model put 37 of the 52 frauds (71%) into its top 50 alerts and 41 (79%) into its top 100.
- **Ranking quality.** Average precision was 0.695 (95% interval [0.497, 0.860]; test: 52 frauds, ~6 evening hours of one day, 2013 public dataset), against 0.0012 for a model that ranks at random.
- **Simple model kept.** A more complex gradient-boosting model scored higher by +0.053 in average precision on the same 52 frauds (~6 evening hours of one day, 2013 public dataset), but the pre-registered intervals for that difference all include zero. In practice the two models caught the same frauds within one or two.
- **Ceiling.** About 81% of the frauds were reachable at any tested alert volume (52 frauds, ~6 evening hours of one day, 2013 public dataset). 9 of the 52 test frauds (~6 evening hours of one day, 2013 public dataset) looked like ordinary transactions to both models (post-hoc, exploratory, after test results were seen).
- **Probabilities.** About 30% more frauds occurred on test than both models' probabilities predicted (52 frauds, ~6 evening hours of one day, 2013 public dataset), so probability-based rules need recalibration before use.

![Fixed-K recall](../reports/figures/phase5c_fixed_k_recall.png)
*Recall at a fixed number of alerts, validation and test (model-generated; test: 52 frauds, ~6 evening hours of one day, 2013 public dataset).*

## What it would take to use — **HYPOTHETICAL [H]**

Under assumed inputs only, with simulated outcomes:
- **Capacity:** a team reviewing about 20 alerts per hour [H] would catch close to the model's ceiling within a 1–2 hour SLA [H]. At 5 reviews per hour [H], there are fewer review slots than frauds, so even perfect ranking would miss many.
- **Value:** under every assumed review-cost ratio R [H], reviewing at the frozen thresholds cost far less per hour (in review units, not money) than no review.

None of these are observed business results.

## Limitations

1. **Narrow evidence.** The test covers six evening hours of one day in 2013 (52 frauds, 18 of them in one hour), so all intervals are wide and nothing here shows long-term or production performance.
2. **Data.** The features are anonymized PCA components of a public dataset; deployment would need its own data, labels and monitoring.
3. **Assumptions.** Capacities, SLAs and costs are assumed [H].

**More:** [Final report](FINAL_REPORT.md) · [README](../README.md) · [Reproducibility guide](REPRODUCIBILITY.md)
