"""Operations [H]: simulated review queue (capacity × SLA) and review cost per hour (R). Hypothetical."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import results, ui


@ui.guarded
def render() -> None:
    st.title("Operations [H]")
    queue_disclosure = results.disclosure("final", "time_based_queue")
    cost_disclosure = results.disclosure("final", "cost")
    ui.hypothetical_banner(queue_disclosure)
    queue_tab, cost_tab = st.tabs(["Review queue [H]", "Review cost [H]"])
    with queue_tab:
        ui.hypothetical_banner(queue_disclosure)
        _queue()
    with cost_tab:
        ui.hypothetical_banner(cost_disclosure)
        _cost()
    ui.footer()


def _queue() -> None:
    st.markdown(
        "Alerts enter a queue as transactions arrive. Analysts review the highest-scored waiting alert at a fixed "
        "**capacity** (reviews per hour, assumed [H]); an alert not reviewed within the **SLA** (hours, assumed [H]) "
        "expires. The oracle ranks by the true labels and shows the limit set by capacity alone.")
    df = pd.DataFrame(results.queue_rows())
    n_by = df.groupby("partition")["n_frauds"].first().to_dict()
    c1, c2 = st.columns(2)
    capacity = c1.selectbox("Capacity, reviews per hour (assumed [H])", sorted(df["capacity"].unique()), index=2)
    sla = c2.radio("SLA, hours (assumed [H])", sorted(df["sla_hours"].unique()), horizontal=True)

    chart_df = df[(df["partition"] == "test") & (df["sla_hours"] == sla)][["model", "capacity", "recall", "tp"]]
    st.altair_chart(ui.line_chart(chart_df, "capacity", "recall", "capacity, reviews per hour (assumed [H], log scale)",
                                  "recall within SLA (simulated [H])", x_log=True), width="stretch")
    st.caption(f"Share of frauds reviewed within a {sla}-hour SLA by capacity; simulated outcome [H] "
               f"{ui.tag('test', n_by['test'])}.")

    sel = df[(df["capacity"] == capacity) & (df["sla_hours"] == sla)].copy()
    sel["frauds caught"] = [f"{tp} of {n}" for tp, n in zip(sel["tp"], sel["n_frauds"])]
    sel["recall"] = sel["recall"].map(lambda v: f"{v:.0%}")
    sel["precision"] = sel["precision"].map(lambda v: f"{v:.2f}")
    for key in ("tp_range_15min_blocks", "tp_range_bursts"):
        sel[key] = sel[key].map(lambda r: f"{r[0]}–{r[1]}" if isinstance(r, list) else "")
    st.dataframe(sel[["partition", "model", "slots", "reviewed", "frauds caught", "recall", "precision",
                      "tp_range_15min_blocks", "tp_range_bursts"]].rename(columns={
                          "tp_range_15min_blocks": "caught, leave-one-15-min-block-out range",
                          "tp_range_bursts": "caught, leave-one-burst-out range"}),
                 hide_index=True, width="stretch")
    st.caption(f"Capacity {capacity} per hour, SLA {sla} h (assumed [H]); simulated outcome [H] "
               f"{ui.tag('validation', n_by['validation'])} and {ui.tag('test', n_by['test'])}. "
               "Ranges are sensitivity ranges, not confidence intervals.")
    if bool(sel["weakly_identified"].any()):
        st.caption("A 4-hour SLA is weakly identified on a test period of about 6 hours.")


def _cost() -> None:
    st.markdown(
        "**R** is the assumed cost of one missed fraud divided by the cost of one review (assumed [H]). Each model "
        "flags transactions above a threshold: either the threshold frozen on validation (empirical) or the "
        "probability rule p* = 1/R (Bayes). Without review every fraud is missed. Costs are in **review units** "
        "per hour (simulated [H]); there is no money in this project.")
    df = pd.DataFrame(results.cost_rows())
    n = int(df["n_frauds"].iloc[0])
    no_review = (df[df["model"] == "LR-10"].groupby("R")["no_review_cost_per_hour"].first().reset_index()
                 .rename(columns={"no_review_cost_per_hour": "cost_per_hour"}).assign(model=ui.NO_REVIEW,
                                                                                    rule=ui.NO_REVIEW))
    chart_df = pd.concat([df[["model", "rule", "R", "cost_per_hour"]], no_review], ignore_index=True)
    chart = ui.line_chart(chart_df, "R", "cost_per_hour", "review-cost ratio R (assumed [H], log scale)",
                          "cost per hour, review units [H] (log)", dash="rule", x_log=True,
                          y_log=True, y_percent=False, y_domain=None)
    st.altair_chart(chart, width="stretch")
    st.caption(f"Cost per hour by threshold rule; grey = no review. Simulated outcome [H] {ui.tag('test', n)}.")

    r = st.select_slider("Review-cost ratio R (assumed [H])", options=sorted(df["R"].unique()), value=20.0)
    sel = df[df["R"] == r].copy()
    sel["frauds caught"] = [f"{tp} of {n_}" for tp, n_ in zip(sel["tp"], sel["n_frauds"])]
    sel["recall"] = sel["recall"].map(lambda v: f"{v:.0%}")
    for col in ("cost_per_hour", "no_review_cost_per_hour"):
        sel[col] = sel[col].map(lambda v: f"{v:.1f}")
    st.dataframe(sel[["model", "rule", "alerts", "frauds caught", "recall", "cost_per_hour",
                      "no_review_cost_per_hour"]].rename(columns={
                          "cost_per_hour": "cost per hour (review units)",
                          "no_review_cost_per_hour": "no review, cost per hour (review units)"}),
                 hide_index=True, width="stretch")
    st.caption(f"R = {r:g} (assumed [H]); simulated outcome [H] {ui.tag('test', n)}.")
