"""Shared dashboard helpers: palette, labels, banners, error handling and chart builders."""

from __future__ import annotations

import functools

import altair as alt
import pandas as pd
import streamlit as st

from app import results

NO_REVIEW = "no review"
COLOR = {"LR-10": "#257de0", "HGB-14": "#f47230", results.ORACLE: "#7a7a7a", NO_REVIEW: "#7a7a7a"}
NEUTRAL_DARK = "#333333"
REPO_URL = "https://github.com/Gervasio19/FraudGuard"
POSTHOC_TITLE = "POST-HOC, EXPLORATORY, AFTER TEST RESULTS WERE SEEN"
READ_ONLY = "Built only from committed result files; no data, no models, no rescoring."


def tag(partition: str, n_frauds: int) -> str:
    """Short scope tag for captions, e.g. '(test, 52 frauds)'."""
    return f"({partition}, {n_frauds} frauds)"


def signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


def interval(lo: float, hi: float, digits: int = 3) -> str:
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def hypothetical_banner(text: str) -> None:
    st.warning(f"**[H] Hypothetical.** {text} Costs are in review units, never money.")


def guarded(render):
    """Show a clear error instead of a traceback when a result file or key is missing."""

    @functools.wraps(render)
    def page() -> None:
        try:
            render()
        except results.ResultsError as error:
            st.error(f"This page cannot be shown: {error}")
        except (KeyError, IndexError, TypeError, ValueError) as error:
            st.error(f"This page cannot be shown: a result file has an unexpected structure ({error!r}).")

    return page


def model_color(domain: list[str]) -> alt.Scale:
    return alt.Scale(domain=domain, range=[COLOR[m] for m in domain])


def line_chart(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, *, series: str = "model",
               dash: str | None = None, x_log: bool = False, y_log: bool = False, y_percent: bool = True,
               y_domain: tuple | None = (0, 1)) -> alt.Chart:
    domain = [m for m in COLOR if m in set(df[series])]
    x_scale = (alt.Scale(type="log", domain=[float(df[x].min()), float(df[x].max())], nice=False) if x_log
               else alt.Scale(zero=False))
    y_axis = alt.Axis(format=".0%") if y_percent else alt.Axis()
    y_scale = alt.Scale(type="log") if y_log else alt.Scale(domain=list(y_domain)) if y_domain else alt.Scale()
    encoding = {
        "x": alt.X(f"{x}:Q", title=x_title, scale=x_scale),
        "y": alt.Y(f"{y}:Q", title=y_title, axis=y_axis, scale=y_scale),
        "color": alt.Color(f"{series}:N", title=series, scale=model_color(domain),
                           legend=alt.Legend(orient="bottom")),
        "tooltip": [alt.Tooltip(c) for c in df.columns],
    }
    if dash:
        encoding["strokeDash"] = alt.StrokeDash(f"{dash}:N", title=dash, legend=alt.Legend(orient="bottom"))
    else:  # reference lines (oracle, no review) are dashed as well as grey
        df = df.assign(line=df[series].map(lambda s: "reference" if s in (results.ORACLE, NO_REVIEW) else "model"))
        encoding["strokeDash"] = alt.StrokeDash("line:N", legend=None, scale=alt.Scale(
            domain=["model", "reference"], range=[[1, 0], [4, 3]]))
    return (alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2)
            .encode(**encoding).properties(height=320))


def footer() -> None:
    st.divider()
    st.caption(READ_ONLY + f" Source code and result files: [{REPO_URL}]({REPO_URL}).")
