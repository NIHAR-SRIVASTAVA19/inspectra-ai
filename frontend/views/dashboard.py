from collections import Counter

import streamlit as st

from frontend import api_client as api
from frontend.ui import call, inspection_row, page_header


def render() -> None:
    page_header("Dashboard", "Assets and inspections at a glance.")
    assets = call(api.list_assets) or []
    inspections = call(api.list_inspections) or []
    by_status = Counter(i["status"] for i in inspections)
    cols = st.columns(5)
    cols[0].metric("Assets", len(assets))
    cols[1].metric("In progress", by_status["in_progress"])
    cols[2].metric("Findings review", by_status["findings_review"])
    cols[3].metric("Completed", by_status["completed"])
    cols[4].metric("Draft", by_status["draft"])
    st.subheader("Recent inspections")
    if not inspections:
        st.info("No inspections yet. Create an asset, then start an inspection.")
    names = {a["id"]: a["name"] for a in assets}
    for i in sorted(inspections, key=lambda x: x["created_at"], reverse=True)[:8]:
        inspection_row(i, names.get(i["asset_id"], ""), "dash")
