"""Missed frauds: the post-hoc, exploratory analysis of test frauds both models rank like ordinary traffic."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import results, ui


@ui.guarded
def render() -> None:
    p = results.posthoc()
    st.title("Missed frauds (post-hoc)")
    st.warning(f"**{ui.POSTHOC_TITLE}.** This page is {p['label']}: {p['role']}.")
    if not p["gate_passed"]:
        raise results.ResultsError("the post-hoc verification gate did not pass; nothing is shown.")
    st.caption("The recomputation passed its verification gate (frozen pipeline reproduced exactly) before any "
               "test label was read.")
    test, val = p["test"], p["validation"]
    n, n_val = test["n_frauds"], val["n_frauds"]
    prim, sec = test["primary"], test["secondary"]
    missed, caught = prim["missed_by_both"], prim["caught_by_at_least_one"]

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Missed by both models at K = {prim['k']}", f"{missed['n']} of the {n}")
    c1.caption(f"Test, {n} frauds. At K = {sec['k']}: {sec['missed_by_both']['n']} of the {n}.")
    c2.metric("Median rank of the missed frauds", f"{missed['median_rank']['LR-10']:,.0f} / "
                                                   f"{missed['median_rank']['HGB-14']:,.0f}")
    c2.caption("LR-10 / HGB-14, out of 42,721 test transactions: not near-misses.")
    c3.metric("Validation, missed by both", f"{val['primary']['missed_by_both']['n']} of {n_val}")
    c3.caption(f"Validation (development, {n_val} frauds), same definition.")

    def describe(group: dict) -> dict:
        hours = group["elapsed_hours"]
        return {"frauds": group["n"], "median amount": f"{group['amount']['median']:.2f}",
                "amount range": f"{group['amount']['min']:.2f}–{group['amount']['max']:,.2f}",
                "median rank LR-10": f"{group['median_rank']['LR-10']:,.0f}",
                "median rank HGB-14": f"{group['median_rank']['HGB-14']:,.0f}",
                "max probability LR-10": f"{group['max_calibrated_probability']['LR-10']:.4f}",
                "in a multi-fraud burst": group["n_in_multi_fraud_burst"],
                "in elapsed hour 42": hours.get("42", 0)}

    table = pd.DataFrame([{"group": f"missed by both (K = {prim['k']})", **describe(missed)},
                          {"group": "caught by at least one", **describe(caught)}])
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"Test, {n} frauds; amounts in dataset units (median legitimate amount "
               f"{test['context_amount_legitimate']['median']:.2f}). {missed['n_in_burst_with_a_caught_member']} "
               f"of the missed frauds share a burst with a caught fraud. {p['data_note']}.")

    rows = [{"elapsed hour": r["time"] / 3600, "best rank": min(r["rank"].values()), "amount": r["amount"],
             "group": "missed by both" if r["missed_by_both_k500"] else "caught by at least one"}
            for r in test["frauds"]]
    df = pd.DataFrame(rows)
    groups = ["caught by at least one", "missed by both"]
    chart = alt.Chart(df).mark_point(filled=True, size=80).encode(
        x=alt.X("elapsed hour:Q", title="elapsed time since the first transaction (hours; not clock time)",
                scale=alt.Scale(zero=False)),
        y=alt.Y("best rank:Q", title="best rank (1 = top alert, log scale)",
                scale=alt.Scale(type="log", reverse=True)),
        color=alt.Color("group:N", scale=alt.Scale(domain=groups, range=[ui.COLOR[results.ORACLE],
                                                                         ui.NEUTRAL_DARK]),
                        legend=alt.Legend(orient="bottom")),
        shape=alt.Shape("group:N", scale=alt.Scale(domain=groups, range=["circle", "cross"]),
                        legend=alt.Legend(orient="bottom")),
        tooltip=list(df.columns))
    rule = alt.Chart(pd.DataFrame({"K": [prim["k"]]})).mark_rule(strokeDash=[4, 3], color=ui.NEUTRAL_DARK).encode(
        y="K:Q")
    st.altair_chart((chart + rule).properties(height=360), width="stretch")
    st.caption(f"Each test fraud by time and its better rank over LR-10 and HGB-14; dashed line = K = {prim['k']}. Post-hoc "
               f"{ui.tag('test', n)}.")

    st.subheader("Limitations of this analysis")
    st.markdown("\n".join(f"- {item}" for item in p["limitations"]))
    st.markdown("Ideas it suggests are listed only as future work in the final report; none was tested.")
    ui.footer()
