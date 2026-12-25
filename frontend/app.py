"""Inspectra AI - Streamlit UI. Run: streamlit run frontend/app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `frontend.*` imports work

from frontend import style  # noqa: E402
from frontend.views import assets, dashboard, inspections, workspace  # noqa: E402

st.set_page_config(page_title="Inspectra AI", page_icon="🔎", layout="wide")

PAGES = {"Dashboard": dashboard.render, "Assets": assets.render,
         "Inspections": inspections.render, "Workspace": workspace.render}

style.apply()
ICONS = {"Dashboard": ":material/space_dashboard:", "Assets": ":material/dns:",
         "Inspections": ":material/fact_check:", "Workspace": ":material/troubleshoot:"}
st.sidebar.html(style.BRAND)
options = [p for p in PAGES if p != "Workspace" or st.session_state.get("inspection_id")]
if st.session_state.get("nav") not in options:
    st.session_state["nav"] = "Dashboard"
st.sidebar.radio("Navigate", options, key="nav", label_visibility="collapsed",
                 format_func=lambda p: f"{ICONS[p]} {p}",
                 on_change=lambda: st.session_state.pop("asset_id", None))
st.sidebar.caption("Synthetic demo data only. AI answers are labelled; "
                   "the inspector confirms every finding.")
# The slot is always there, so a message coming or going never moves the page below it. When it
# moved, the browser rebuilt the workspace tabs and jumped back to Overview.
flash = st.empty()
if message := st.session_state.pop("flash", None):
    flash.success(message)
PAGES[st.session_state["nav"]]()
