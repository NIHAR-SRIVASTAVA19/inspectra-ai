from functools import partial
from typing import Any

import streamlit as st

from frontend import api_client as api
from frontend import steps
from frontend.ui import add_dialog, call, finish, provenance_badge, status_badge

SEVERITIES = ["(not set)", "low", "medium", "high", "critical"]
GROUPS = [
    ("Pending your review (suggestions)", ("pending_review",)),
    ("Confirmed or edited by you", ("confirmed", "edited")),
    ("Rejected", ("rejected",)),
]
AUTHORS = {"ai": "AI suggestion", "system": "automatic check of the readings",
           "inspector": "inspector"}


def render(inspection: dict[str, Any], locked: dict[str, str]) -> None:
    iid = inspection["id"]
    editable = inspection["status"] in ("in_progress", "findings_review")
    findings = call(lambda: api.list_findings(iid)) or []
    if editable:
        add_dialog("Record a finding", f"finding_{iid}", "Record a finding yourself",
                   partial(_add_form, iid))
        _suggest(iid, first=not findings)
    for title, statuses in GROUPS:
        group = [f for f in findings if f["status"] in statuses]
        if not group:
            continue
        st.subheader(f"{title} ({len(group)})")
        for f in group:
            _card(f, editable)
    if editable:
        steps.next_button("Continue to the report", steps.REPORT, f"to_report_{iid}",
                          locked.get(steps.REPORT))


def _suggest(iid: str, first: bool) -> None:
    if first:
        st.info("No findings yet. Check the readings for anything outside its limits, or record "
                "your own finding. In step 2 you can also say \"Record a finding: …\".")
    if st.button("Check the readings for findings", key=f"suggest_{iid}",
                 type="primary" if first else "secondary"):
        made = call(lambda: api.suggest_findings(iid))
        if made is not None:
            st.session_state["flash"] = (
                f"{len(made)} finding(s) suggested. Confirm, edit or reject each one." if made
                else "Nothing new: every sensor outside its limits already has a finding, or none "
                "was outside.")
            st.rerun()


def _add_form(iid: str) -> None:
    with st.form(f"add_finding_{iid}"):
        title = st.text_input("Title")
        desc = st.text_area("Description")
        sev = st.selectbox("Severity (optional, your call)", SEVERITIES)
        if st.form_submit_button("Save finding", type="primary"):
            if not (title and desc):
                st.error("Title and description are required.")
                return
            made = call(lambda: api.create_finding(iid, {
                "title": title, "description": desc,
                "severity": None if sev == SEVERITIES[0] else sev}))
            if made:
                finish(f"finding_{iid}", "Saved as confirmed (you wrote it).")


def _card(f: dict[str, Any], editable: bool) -> None:
    with st.container(border=True, key=f"card_finding_{f['id']}"):
        st.markdown(f"**{f['title']}** {status_badge(f['status'])} "
                    f"{provenance_badge(f['provenance'])}")
        st.write(f["description"])
        meta = [f"By: {AUTHORS[f['generated_by']]}"]
        if f["severity"]:
            meta.append(f"Severity (set by inspector): {f['severity']}")
        if f["reviewed_by"]:
            meta.append(f"Reviewed by {f['reviewed_by']}")
        st.caption(" · ".join(meta))
        if f["original_text"] and f["original_text"] != f["description"]:
            st.caption(f"Originally suggested as: {f['original_text']}")
        if f["evidence"]:
            st.caption("Evidence: " + "; ".join(e["label"] for e in f["evidence"]))
        else:
            st.caption("No evidence attached.")
        if editable and f["status"] == "pending_review":
            _review(f)


def _review(f: dict[str, Any]) -> None:
    fid = f["id"]
    sev = st.selectbox("Severity (optional)", SEVERITIES, key=f"sev_{fid}")
    severity = None if sev == SEVERITIES[0] else sev
    a, b, _ = st.columns([1, 1, 4])
    if a.button("Confirm", key=f"confirm_{fid}", type="primary"):
        if call(lambda: api.review_finding(fid, {"action": "confirm", "severity": severity})):
            st.rerun()
    if b.button("Reject", key=f"reject_{fid}"):
        if call(lambda: api.review_finding(fid, {"action": "reject"})):
            st.rerun()
    with st.expander("Edit, then confirm"):
        with st.form(f"edit_{fid}"):
            title = st.text_input("Title", value=f["title"], key=f"et_{fid}")
            desc = st.text_area("Description", value=f["description"], key=f"ed_{fid}")
            if st.form_submit_button("Save edit"):
                body = {"action": "edit", "title": title, "description": desc,
                        "severity": severity}
                if call(lambda: api.review_finding(fid, body)):
                    st.rerun()
