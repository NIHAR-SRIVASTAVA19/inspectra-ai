from functools import partial
from typing import Any

import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend.ui import add_dialog, call, finish, rows, short, status_badge

MIME = {"pdf": "application/pdf", "csv": "text/csv", "mp4": "video/mp4", "mov": "video/quicktime",
        "avi": "video/x-msvideo", "webm": "video/webm"}
ROLES = {"manual": "Manual (procedures, explanations)",
         "historical_report": "Past inspection / incident report"}

ICONS = {"video": ":material/movie:", "document": ":material/description:",
         "csv": ":material/monitoring:", "image": ":material/image:"}


def render(inspection: dict[str, Any]) -> None:
    iid = inspection["id"]
    can_upload = inspection["status"] == "in_progress"
    if can_upload:
        add_dialog("Upload evidence", f"evidence_{iid}", "Upload evidence",
                   partial(_upload_form, iid))
    else:
        st.info("Evidence can be uploaded while the inspection is in progress.")

    st.subheader("Evidence files")
    st.button("Refresh", key=f"refresh_ev_{iid}")
    files = call(lambda: api.list_evidence(iid)) or []
    if not files:
        st.caption("Nothing uploaded yet.")
    for e in files:
        _file_card(e)
    _telemetry(iid)


def _upload_form(iid: str) -> None:
    with st.form(f"upload_{iid}"):
        file = st.file_uploader("File (video, PDF or CSV)", key=f"file_{iid}",
                                type=sorted(MIME))
        role = st.selectbox("If this is a PDF, what is it?", list(ROLES),
                            format_func=lambda r: ROLES[r], key=f"role_{iid}")
        if st.form_submit_button("Upload", type="primary"):
            if file is None:
                st.error("Choose a file first.")
                return
            ext = file.name.rsplit(".", 1)[-1].lower()
            made = call(lambda: api.upload_evidence(
                iid, file.name, file.getvalue(), MIME.get(ext, "application/octet-stream"),
                role if ext == "pdf" else None))
            if made:
                finish(f"evidence_{iid}",
                       f"Uploaded {made['file_name']} - press Process to analyse it.")


def _file_card(e: dict[str, Any]) -> None:
    icon = ICONS.get(e["file_type"], ":material/draft:")
    role = f" · {ROLES[e['document_role']].split(' (')[0]}" if e["document_role"] else ""
    with st.container(border=True, key=f"card_ev_{e['id']}"):
        a, b, c = st.columns([6, 2, 1], vertical_alignment="center")
        a.markdown(f"{icon} **{e['file_name']}**  \n"
                   f":gray[{e['file_type']}{role} · {e['file_size_bytes'] // 1024} KB]")
        b.markdown(status_badge(e["processing_status"]))
        if e["processing_status"] == "uploaded":
            if c.button("Process", key=f"process_{e['id']}", type="primary", width="stretch"):
                call(partial(api.process_evidence, e["id"]))
                st.rerun()
        elif e["processing_status"] == "failed":
            if c.button("Retry", key=f"retry_{e['id']}", width="stretch"):
                call(partial(api.process_evidence, e["id"], True))
                st.rerun()
        if e["processing_error"]:
            st.error(short(e["processing_error"], 300))
        if e.get("processing_notes"):
            st.caption(f"Notes: {short(e['processing_notes'], 400)}")


def _telemetry(iid: str) -> None:
    data = call(lambda: api.get_telemetry(iid))
    if not data or not data["reading_count"]:
        return
    st.subheader("Telemetry")
    analysis = data["analysis"]
    table = [{
        "sensor": a["sensor_name"], "min": a["min_value"], "max": a["max_value"],
        "mean": a["mean_value"], "limit": a["threshold_value"],
        "readings outside limit": a["exceedance_count"]} for a in analysis]
    st.dataframe(table, width="stretch", hide_index=True)
    valid = pd.DataFrame(rows([r for r in data["readings"] if r["is_valid"]],
                              ["timestamp", "sensor_name", "value"]))
    invalid = sum(1 for r in data["readings"] if not r["is_valid"])
    if invalid:
        st.caption(f"{invalid} readings were invalid (missing or out of range) and are not "
                   "plotted; they are kept and never treated as zero.")
    if valid.empty:
        return
    sensors = sorted(valid["sensor_name"].unique())
    pick = st.multiselect("Sensors to plot", sensors, default=sensors[:1], key=f"sensors_{iid}")
    if pick:
        frame = valid[valid["sensor_name"].isin(pick)].pivot_table(
            index="timestamp", columns="sensor_name", values="value")
        st.line_chart(frame)
