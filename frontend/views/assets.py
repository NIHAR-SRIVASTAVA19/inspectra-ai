from typing import Any

import streamlit as st

from frontend import api_client as api
from frontend.ui import add_dialog, call, finish, inspection_row, page_header, status_badge


def render() -> None:
    if asset_id := st.session_state.get("asset_id"):
        _detail(asset_id)
    else:
        _list()


def _list() -> None:
    head, action = st.columns([5, 1], vertical_alignment="bottom")
    with head:
        page_header("Assets", "Racks and equipment. Open one to see its details and history.")
    with action:
        add_dialog("New asset", "asset", "Register a new asset", _new_asset_form)
    query = st.text_input("Search assets", key="asset_search",
                          placeholder="Search by code or name", label_visibility="collapsed")
    assets = call(lambda: api.list_assets(query or None)) or []
    if not assets:
        st.info("No assets found.")
    for a in assets:
        _row(a)


def _row(asset: dict[str, Any]) -> None:
    with st.container(border=True, key=f"card_asset_row_{asset['id']}"):
        a, b, c = st.columns([6, 2, 1], vertical_alignment="center")
        a.markdown(f":material/dns: **{asset['name']}**  \n:gray[{asset['asset_code']} · "
                   f"{asset['asset_type']} · {asset['location'] or 'no location'}]")
        b.markdown(status_badge(asset["status"]))
        c.button("Open", key=f"asset_view_{asset['id']}", on_click=_show,
                 args=(asset["id"],), width="stretch")


def _show(asset_id: str | None) -> None:
    st.session_state["asset_id"] = asset_id


def _new_asset_form() -> None:
    with st.form("new_asset"):
        c1, c2 = st.columns(2)
        code = c1.text_input("Asset code", placeholder="ASSET-012")
        name = c2.text_input("Name", placeholder="Server Rack R-12")
        atype = c1.text_input("Type", value="server_rack")
        manufacturer = c2.text_input("Manufacturer")
        model = c1.text_input("Model number")
        location = c2.text_input("Location")
        if st.form_submit_button("Create asset", type="primary"):
            if not (code and name and atype):
                st.error("Code, name and type are required.")
                return
            made = call(lambda: api.create_asset({
                "asset_code": code, "name": name, "asset_type": atype,
                "manufacturer": manufacturer or None, "model_number": model or None,
                "location": location or None}))
            if made:
                finish("asset", f"Created {made['asset_code']}.")


def _detail(asset_id: str) -> None:
    st.button(":material/arrow_back: All assets", key="asset_back", on_click=_show, args=(None,))
    detail = call(lambda: api.get_asset(asset_id))
    if not detail:
        return
    page_header(detail["name"], f"{detail['asset_code']} · {detail['asset_type']}")
    with st.container(border=True, key="card_asset_detail"):
        fields = {"Manufacturer": detail["manufacturer"], "Model": detail["model_number"],
                  "Serial number": detail["serial_number"], "Location": detail["location"]}
        for column, (label, value) in zip(st.columns(5), fields.items(), strict=False):
            column.markdown(f":gray[{label}]  \n**{value or 'n/a'}**")
        st.markdown(f"Status: {status_badge(detail['status'])}")

    st.subheader("Inspection history")
    for i in detail["inspections"]:
        inspection_row(i, detail["asset_code"], "asset")
    if not detail["inspections"]:
        st.caption("No inspections yet.")

    st.subheader("Past reports")
    for r in detail["reports"]:
        with st.container(border=True, key=f"card_asset_report_{r['id']}"):
            st.markdown(f":material/description: **Report v{r['version']}** "
                        f"{status_badge(r['status'])} :gray[{r['created_at'][:10]}"
                        f"{' · partial' if r['is_partial'] else ''}]")
    if not detail["reports"]:
        st.caption("No reports yet.")
