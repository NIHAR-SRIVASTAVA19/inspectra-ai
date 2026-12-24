from functools import partial
from typing import Any

import streamlit as st

from frontend import api_client as api
from frontend.ui import add_dialog, call, finish, inspection_row, page_header

STATUSES = ["", "draft", "in_progress", "findings_review", "completed"]


def render() -> None:
    head, action = st.columns([5, 1], vertical_alignment="bottom")
    with head:
        page_header("Inspections", "Start a new inspection or continue an open one.")
    assets = call(api.list_assets) or []
    if not assets:
        st.info("Register an asset first (Assets page).")
    else:
        with action:
            add_dialog("New inspection", "inspection", "Start a new inspection",
                       partial(_new_inspection_form, assets))
    c1, c2 = st.columns(2)
    asset_filter = c1.selectbox("Filter by asset", [None, *assets], key="insp_filter_asset",
                                format_func=lambda a: "All assets" if a is None
                                else f"{a['asset_code']} - {a['name']}")
    status_filter = c2.selectbox("Filter by status", STATUSES, key="insp_filter_status",
                                 format_func=lambda s: s or "All statuses")
    items = call(lambda: api.list_inspections(
        asset_filter["id"] if asset_filter else None, status_filter or None)) or []
    if not items:
        st.info("No inspections match.")
    names = {a["id"]: a["asset_code"] for a in assets}
    for i in items:
        inspection_row(i, names.get(i["asset_id"], ""), "insp")


def _new_inspection_form(assets: list[dict[str, Any]]) -> None:
    with st.form("new_inspection"):
        asset = st.selectbox("Asset", assets, key="new_insp_asset",
                             format_func=lambda a: f"{a['asset_code']} - {a['name']}")
        title = st.text_input("Title", placeholder="Quarterly cooling inspection")
        itype = st.text_input("Type", value="routine")
        desc = st.text_area("Description")
        if st.form_submit_button("Create inspection", type="primary"):
            if not title:
                st.error("Title is required.")
                return
            made = call(lambda: api.create_inspection({
                "asset_id": asset["id"], "title": title,
                "inspection_type": itype or None, "description": desc or None}))
            if made:
                finish("inspection",
                       f"Created {made['inspection_code']} (draft). Open it to start.")
