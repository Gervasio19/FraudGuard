"""Overview: headline results H1–H3 with intervals and the test scope."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import results, ui

DOCS = f"{ui.REPO_URL}/blob/main/docs"


@ui.guarded
def render() -> None:
    st.title("FraudGuard: final results")
    st.markdown(
        "**How to read this dashboard.** FraudGuard ranks card transactions by fraud risk so that a review team "
        "with limited time sees the most likely frauds first. Every number here was computed once by the project "
        "and saved in its result files; nothing is recalculated. Pages and controls marked **[H]** use assumed "
        "inputs (review capacity, time limits, cost ratios) and show simulated outcomes, not real business results.")
    st.markdown(f"[GitHub repository]({ui.REPO_URL}) · [Final report]({DOCS}/FINAL_REPORT.md) · "
                f"[Executive summary]({DOCS}/EXECUTIVE_SUMMARY.md)")

    h = results.headline()
    n = h["n_frauds"]
    st.info(f"**Test scope:** {n} frauds among {h['n_rows']:,} transactions, ~6 evening hours of one day, "
            "2013 public dataset. The test period was scored once, after every decision had been frozen.")

    k50, k100 = h["k_rows"][50], h["k_rows"][100]
    lo, hi = h["ap_interval"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Average precision, champion LR-10 (H1)", f"{h['ap']:.3f}",
              help="Area under the precision-recall curve; 1 is perfect ranking.")
    c1.caption(f"95% interval {ui.interval(lo, hi)} (15-minute block bootstrap). "
               f"A random ranking scores {h['dummy_ap']:.4f}.")
    c2.metric("Frauds in the top 50 alerts (H2)", f"{k50['tp']} of the {n}",
              help="LR-10; precision and recall at a fixed number of alerts.")
    c2.caption(f"{round(100 * k50['recall_at_k'])}% of the test frauds; top 100 alerts: {k100['tp']} "
               f"({round(100 * k100['recall_at_k'])}%).")
    env = h["delta_envelope"]["15"]
    c3.metric("Challenger HGB-14 minus LR-10, average precision (H3)", ui.signed(h["delta_ap"]))
    c3.caption(f"95% interval [{ui.signed(env['lower'])}, {ui.signed(env['upper'])}] (15-minute blocks); "
               f"HGB-14 AP {h['ap_by_model']['HGB-14']:.3f}. Every pre-registered interval includes zero.")

    st.markdown(
        f"**Champion: {h['champion']}** (class-balanced Logistic Regression). It was chosen on validation before the "
        f"test; the challenger failed both pre-registered promotion gates. The H3 comparison is "
        f"{h['delta_label']}. On validation (development, {h['validation_n_frauds']} frauds) LR-10's average "
        f"precision was {h['validation_ap']['LR']:.3f}.")
    st.caption(f"All figures above: model-generated {ui.tag('test', n)}, except the validation figure.")

    st.subheader("Limitations")
    st.markdown(
        f"- **Narrow evidence:** {n} test frauds in about six evening hours of one day; 18 of them fall in a "
        "single hour. Intervals are wide, and nothing here shows long-term or production performance.\n"
        "- **Data:** anonymized PCA features of a public 2013 dataset; a deployment would need its own data, "
        "labels and monitoring.\n"
        "- **Assumptions:** every capacity, time limit and cost ratio on the [H] pages is assumed.")

    st.subheader("Evidence classes")
    st.dataframe(pd.DataFrame([
        ("observed_dataset", "Counted from the dataset (rows, frauds, timestamps)", "no"),
        ("model_generated", "Computed from fitted models and the data (AP, recall, calibration, intervals)", "no"),
        ("assumed_scenario_input", "Assumed operational input (capacity, time limit, review-cost ratio R)",
         "yes [H]"),
        ("simulated_outcome", "Computed from model results and assumed inputs (queue recall, cost per hour)",
         "yes [H]"),
    ], columns=["class", "meaning", "hypothetical"]), hide_index=True, width="stretch")
    ui.footer()
