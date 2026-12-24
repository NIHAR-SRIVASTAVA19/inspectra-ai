from typing import Any

import streamlit as st

from frontend import api_client as api
from frontend.ui import call, provenance_badge, status_badge


def render(inspection: dict[str, Any]) -> None:
    iid = inspection["id"]
    if inspection["status"] == "findings_review":
        if st.button("Generate report", key=f"gen_{iid}", type="primary"):
            with st.spinner("Building and validating the report…"):
                if call(lambda: api.generate_report(iid)):
                    st.rerun()
    elif inspection["status"] != "completed":
        st.info("Reports are generated in 'findings review', once at least one finding is "
                "confirmed or edited.")
    reports = call(lambda: api.list_reports(iid)) or []
    if not reports:
        st.caption("No reports yet.")
        return
    chosen = st.selectbox("Report version", reports, key=f"report_pick_{iid}",
                          format_func=lambda r: f"v{r['version']} · {r['status']}")
    report = call(lambda: api.get_report(chosen["id"]))
    if report:
        _show(report, inspection)


def _show(report: dict[str, Any], inspection: dict[str, Any]) -> None:
    rid, content = report["id"], report["content"]
    st.markdown(f"**Version {report['version']}** {status_badge(report['status'])}"
                + (" :orange-badge[partial]" if report["is_partial"] else ""))
    if report["is_partial"]:
        st.warning(content.get("partial_reason") or "Some AI-written sections are missing.")
    latest = rid == api_latest(inspection["id"])
    a, b, c, _ = st.columns([1, 1, 1, 3])
    if report["status"] == "draft" and latest and a.button("Submit for review",
                                                           key=f"submit_{rid}"):
        if call(lambda: api.advance_report(rid, "submit")):
            st.rerun()
    if report["status"] == "under_review" and latest and b.button("Approve", key=f"approve_{rid}"):
        if call(lambda: api.advance_report(rid, "approve")):
            st.rerun()
    pdf = call(lambda: api.download_report(rid))
    if pdf:
        c.download_button("Download PDF", pdf, file_name=f"report_v{report['version']}.pdf",
                          mime="application/pdf", key=f"dl_{rid}")
    meta = content["metadata"]
    st.caption(f"{meta['inspection_code']} · inspector {meta['inspector']} · "
               f"generated {meta['generated_at'][:16]} UTC")
    for section in content["sections"]:
        st.subheader(section["title"])
        with st.container(border=True, key=f"card_{rid}_{section['key']}"):
            if not section["statements"]:
                st.caption("None.")
            for s in section["statements"]:
                flag = " :red-badge[uncited]" if "uncited" in s["flags"] else ""
                st.markdown(f"- {s['text']}  \n  {provenance_badge(s['provenance'])}{flag}")
                if s["evidence_refs"]:
                    st.caption("Evidence: " + "; ".join(r["label"] for r in s["evidence_refs"]))
    issues = report["validation_issues"]
    if issues:
        with st.expander(f"Validation notes ({len(issues)})"):
            for i in issues:
                st.write(f"{i['severity']}: {i['message']}")


def api_latest(inspection_id: str) -> str | None:
    reports = call(lambda: api.list_reports(inspection_id)) or []
    return reports[0]["id"] if reports else None  # newest version first
