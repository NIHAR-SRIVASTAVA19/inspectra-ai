import streamlit as st

from frontend import api_client as api
from frontend import steps
from frontend.tabs import copilot, evidence, findings, metrics, overview, reports
from frontend.ui import call, progress_steps, status_badge

SCREENS = {steps.EVIDENCE: evidence.render, steps.COPILOT: copilot.render,
           steps.FINDINGS: findings.render, steps.REPORT: reports.render,
           steps.METRICS: metrics.render}


def render() -> None:
    iid = st.session_state["inspection_id"]
    inspection = call(lambda: api.get_inspection(iid))
    if not inspection:
        return
    files = call(lambda: api.list_evidence(iid)) or []
    found = call(lambda: api.list_findings(iid)) or []
    state = (inspection["status"], files, found)
    locked, now = steps.locked(*state), steps.current(*state)

    st.header(f"{inspection['inspection_code']} · {inspection['title']}", anchor=False)
    st.markdown(f"{status_badge(inspection['status'])} "
                f":gray[Inspector: {inspection['inspector_name']}]")
    progress_steps(steps.STEPS, now, finished=inspection["status"] == "completed")
    steps.apply_go_to(iid)
    # Every tab is drawn on every run, open or not: a voice call lives inside the copilot tab and
    # would be dropped if that tab were left out.
    tabs = st.tabs([steps.OVERVIEW, *steps.STEPS], key=steps.tab_key(iid), on_change="rerun")
    with tabs[0]:
        overview.render(inspection, now)
    for tab, step in zip(tabs[1:], steps.STEPS, strict=True):
        with tab:
            if step in locked:
                st.info(locked[step], icon=":material/lock:")
            else:
                SCREENS[step](inspection, locked)
