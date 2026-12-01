"""Calibration: do the frozen probabilities match the observed fraud counts on test?"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import results, ui


@ui.guarded
def render() -> None:
    st.title("Calibration")
    st.markdown(
        "Ranking quality and probability accuracy are separate questions. **O/E** compares the observed number of "
        "frauds with the number the calibrated probabilities predicted: 1 means they agree, above 1 means more "
        "frauds occurred than predicted.")
    cal = results.calibration()
    n = cal["LR-10"]["oe"]["observed"]
    columns = st.columns(2)
    for column, model in zip(columns, results.MODELS):
        c = cal[model]
        oe = c["oe"]
        with column:
            st.subheader(model)
            st.metric("Observed / expected frauds (O/E)", f"{oe['ratio']:.2f}")
            st.caption(
                f"Observed {oe['observed']}, expected {oe['expected']:.1f}. 95% Garwood interval "
                f"{ui.interval(*oe['garwood_95_ratio'], digits=2)}; 15-minute block bootstrap "
                f"{ui.interval(*c['oe_cbb_15_min'], digits=2)}. Validation O/E {c['validation_oe']:.2f}.")
            st.caption(
                f"Calibration intercept {c['intercept']['estimate']:.2f} "
                f"{ui.interval(*c['intercept']['profile_likelihood_95'], digits=2)}, slope "
                f"{c['slope']['estimate']:.2f} {ui.interval(*c['slope']['profile_likelihood_95'], digits=2)}; "
                f"Brier skill {c['brier_skill']:.3f}.")
    st.markdown(
        f"About {round(100 * (cal['LR-10']['oe']['ratio'] - 1))}% more frauds occurred on test than the LR-10 "
        f"probabilities predicted, as on validation, so probability thresholds would need recalibration before "
        f"any use. Method: {cal['method']}. Limit: {cal['small_sample_limit']}.")

    rows = []
    for model in results.MODELS:
        for b in cal[model]["bins"]:
            if b["interpretable"]:
                rows.append({"model": model, "bin": b["bin"], "alerts in bin": b["n_rows"],
                             "mean predicted probability": b["mean_predicted_probability"],
                             "observed fraud rate": b["observed_rate"],
                             "lower 95%": b["clopper_pearson_95"][0], "upper 95%": b["clopper_pearson_95"][1]})
    df = pd.DataFrame(rows)
    domain = list(results.MODELS)
    base = alt.Chart(df).encode(
        x=alt.X("mean predicted probability:Q", title="mean predicted probability (calibrated)",
                scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("model:N", scale=ui.model_color(domain), legend=alt.Legend(orient="bottom")))
    points = base.mark_point(filled=True, size=70).encode(
        y=alt.Y("observed fraud rate:Q", title="observed fraud rate", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%")),
        shape=alt.Shape("model:N", legend=alt.Legend(orient="bottom")), tooltip=list(df.columns))
    bars = base.mark_rule(strokeWidth=2, opacity=0.5).encode(y="lower 95%:Q", y2="upper 95%:Q")
    diagonal = alt.Chart(pd.DataFrame({"p": [0, 1]})).mark_line(color=ui.COLOR[results.ORACLE],
                                                               strokeDash=[4, 3]).encode(x="p:Q", y="p:Q")
    st.altair_chart((diagonal + bars + points).properties(height=360), width="stretch")
    st.caption(f"Reliability by alert group (top 25, next 25, …): observed rate vs predicted probability, with "
               f"95% Clopper-Pearson intervals; dashed line = perfect calibration. Model-generated "
               f"{ui.tag('test', n)}; groups too small to interpret are omitted.")
    ui.footer()
