import streamlit as st

from frontend import api_client as api
from frontend.tabs import copilot, evidence, findings, metrics, overview, reports
from frontend.ui import call, progress_steps, status_badge


def render() -> None:
    iid = st.session_state["inspection_id"]
    inspection = call(lambda: api.get_inspection(iid))
    if not inspection:
        return
    st.header(f"{inspection['inspection_code']} · {inspection['title']}", anchor=False)
    st.markdown(f"{status_badge(inspection['status'])} "
                f":gray[Inspector: {inspection['inspector_name']}]")
    progress_steps(inspection["status"])
    tabs = st.tabs(["Overview", "Evidence", "AI Copilot", "Findings", "Reports", "Metrics"])
    with tabs[0]:
        overview.render(inspection)
    with tabs[1]:
        evidence.render(inspection)
    with tabs[2]:
        copilot.render(inspection)
    with tabs[3]:
        findings.render(inspection)
    with tabs[4]:
        reports.render(inspection)
    with tabs[5]:
        metrics.render(inspection)
