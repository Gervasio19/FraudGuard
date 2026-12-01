"""Fixed-K explorer: recall and precision at a fixed number of alerts, validation vs test, with the oracle."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import results, ui


@ui.guarded
def render() -> None:
    st.title("Fixed-K explorer")
    st.markdown(
        "A review team checks the **K** highest-scored transactions. Recall at K is the share of all frauds in "
        "the period that land in those K alerts. The grey oracle line ranks by the true labels: it is the best "
        "possible recall at each K, not a model.")
    df = pd.DataFrame(results.fixed_k_rows())
    n_by = df.groupby("partition")["n_frauds"].first().to_dict()

    left, right = st.columns(2)
    for column, partition, title in ((left, "validation", "Validation (development)"),
                                     (right, "test", "Test (final, scored once)")):
        part = df[df["partition"] == partition][["model", "k", "recall", "tp"]]
        with column:
            st.subheader(title)
            st.altair_chart(ui.line_chart(part, "k", "recall", "alerts reviewed, K (top-ranked transactions)",
                                          "recall at K"), width="stretch")
            st.caption(f"Recall at K, LR-10, HGB-14 and the oracle ceiling; model-generated "
                       f"{ui.tag(partition, n_by[partition])}.")

    test500 = df[(df["partition"] == "test") & (df["k"] == df["k"].max())].set_index("model")
    caught = " and ".join(f"{int(test500.loc[m, 'tp'])} of {n_by['test']} ({round(100 * test500.loc[m, 'recall'])}%, "
                          f"{m})" for m in results.MODELS)
    st.markdown(
        f"**Plateau:** even at {int(df['k'].max())} alerts, the models caught only {caught} of the test frauds. "
        "The remaining frauds score like ordinary transactions (see the post-hoc page).")

    st.subheader("Compare at one K")
    k = st.select_slider("Number of alerts K", options=sorted(df["k"].unique()), value=100)
    table = df[(df["k"] == k)].copy()
    table["recall"] = table["recall"].map(lambda v: f"{v:.0%}")
    table["precision"] = table["precision"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    table["frauds caught"] = [("" if pd.isna(tp) else f"{int(tp)} of {n}") for tp, n in zip(table["tp"],
                                                                                           table["n_frauds"])]
    st.dataframe(table[["partition", "model", "frauds caught", "precision", "recall", "tie_sensitive"]],
                 hide_index=True, width="stretch")
    st.caption(f"Model-generated {ui.tag('validation', n_by['validation'])} and {ui.tag('test', n_by['test'])}. "
               "Tie-sensitive means tied scores at the K boundary could change the count.")
    ui.footer()
