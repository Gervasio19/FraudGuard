"""FraudGuard results dashboard (Phase 5C-d): read-only, built only from committed result JSON files.

Run from the repository root::

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # Streamlit puts only app/ on the path
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.views import calibration, fixed_k, missed_frauds, operations, overview  # noqa: E402

st.set_page_config(page_title="FraudGuard results", layout="wide")
st.navigation([
    st.Page(overview.render, title="Overview", url_path="overview", default=True),
    st.Page(fixed_k.render, title="Fixed-K explorer", url_path="fixed-k"),
    st.Page(operations.render, title="Operations [H]", url_path="operations"),
    st.Page(calibration.render, title="Calibration", url_path="calibration"),
    st.Page(missed_frauds.render, title="Missed frauds (post-hoc)", url_path="missed-frauds"),
]).run()
