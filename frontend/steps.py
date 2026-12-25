"""The guided order of an inspection: evidence, copilot, findings, report, metrics.

Only the screens follow it. The API keeps its own rules about what each status allows."""
from typing import Any

import streamlit as st

OVERVIEW = "Overview"
EVIDENCE = "1. Evidence"
COPILOT = "2. AI Copilot"
FINDINGS = "3. Findings"
REPORT = "4. Report"
METRICS = "5. Metrics"
STEPS = [EVIDENCE, COPILOT, FINDINGS, REPORT, METRICS]

Items = list[dict[str, Any]]


def locked(status: str, evidence: Items, findings: Items) -> dict[str, str]:
    """The steps that are not open yet, each with the reason to show the inspector."""
    if status == "draft":
        start = "Press **Start inspection** on the Overview tab first."
        return dict.fromkeys([EVIDENCE, COPILOT, FINDINGS, REPORT], start)
    reasons: dict[str, str] = {}
    if status == "in_progress":
        waiting = sum(e["processing_status"] in ("uploaded", "processing") for e in evidence)
        if waiting:
            reasons[COPILOT] = (f"{waiting} file(s) are not processed yet. The copilot opens when "
                                "processing is complete.")
        elif not any(e["processing_status"] == "processed" for e in evidence):
            reasons[COPILOT] = "Upload and process your evidence in step 1 first."
        reasons[FINDINGS] = reasons[REPORT] = "Finish your questions in step 2 first."
    elif not any(f["status"] in ("confirmed", "edited") for f in findings):
        reasons[REPORT] = "Confirm or edit at least one finding in step 3 first."
    return reasons


def current(status: str, evidence: Items, findings: Items) -> str | None:
    """The step the inspector should work on now; None before the inspection starts."""
    if status == "draft":
        return None
    if status == "completed":
        return METRICS
    reasons = locked(status, evidence, findings)
    if status == "in_progress":
        return EVIDENCE if COPILOT in reasons else COPILOT
    pending = any(f["status"] == "pending_review" for f in findings)
    return FINDINGS if pending or REPORT in reasons else REPORT


def tab_key(inspection_id: str) -> str:
    return f"step_{inspection_id}"


def go_to(step: str) -> None:
    """Open `step` on the next run. The tabs can only be switched before they are drawn."""
    st.session_state["go_to_step"] = step
    st.rerun()


def apply_go_to(inspection_id: str) -> None:
    if step := st.session_state.pop("go_to_step", None):
        st.session_state[tab_key(inspection_id)] = step


def next_button(label: str, step: str, key: str, blocked: str | None = None) -> None:
    """The button at the bottom of a step that leads to the next one."""
    st.divider()
    if blocked:
        st.caption(blocked)
    if st.button(label, key=key, type="primary", disabled=blocked is not None):
        go_to(step)
