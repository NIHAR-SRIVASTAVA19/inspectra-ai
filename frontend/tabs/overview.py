from collections import Counter
from typing import Any

import streamlit as st

from frontend import api_client as api
from frontend import steps
from frontend.ui import call, status_badge


def render(inspection: dict[str, Any], now: str | None) -> None:
    iid = inspection["id"]
    asset = call(lambda: api.get_asset(inspection["asset_id"]))
    c1, c2 = st.columns(2)
    with c1, st.container(border=True, key=f"card_insp_{iid}", height="stretch"):
        st.subheader("Inspection")
        st.write(f"**Code:** {inspection['inspection_code']}")
        st.write(f"**Type:** {inspection['inspection_type'] or 'n/a'}")
        st.write(f"**Date:** {inspection['inspection_date'][:10]}")
        st.write(inspection["description"] or "")
    with c2, st.container(border=True, key=f"card_asset_{iid}", height="stretch"):
        st.subheader("Asset")
        if asset:
            st.write(f"**{asset['asset_code']}** - {asset['name']}")
            st.write(f"{asset['manufacturer'] or 'n/a'} · model {asset['model_number'] or 'n/a'}"
                     f" · {asset['location'] or 'n/a'}")
            st.markdown(f"Status: {status_badge(asset['status'])}")

    st.subheader("Progress")
    evidence = call(lambda: api.list_evidence(iid)) or []
    findings = call(lambda: api.list_findings(iid)) or []
    ev_status = Counter(e["processing_status"] for e in evidence)
    f_status = Counter(f["status"] for f in findings)
    m = st.columns(4)
    m[0].metric("Evidence files", len(evidence))
    m[1].metric("Processed", ev_status["processed"])
    m[2].metric("Findings pending review", f_status["pending_review"])
    m[3].metric("Confirmed / edited", f_status["confirmed"] + f_status["edited"])

    if inspection["status"] == "draft":
        if st.button("Start inspection", key=f"advance_{iid}", type="primary"):
            if call(lambda: api.set_inspection_status(iid, "in_progress")):
                steps.go_to(steps.EVIDENCE)
    elif inspection["status"] == "completed":
        st.success("This inspection is completed.")
    elif now and st.button(f"Continue with {now}", key=f"continue_{iid}", type="primary"):
        steps.go_to(now)
