"""Renders an InspectionReport to PDF with PyMuPDF. Every statement shows its provenance label,
so an AI-written sentence can never look like a confirmed fact on paper."""
import html
import io

import pymupdf

from app.schemas.report import InspectionReport, ReportStatement

LABELS = {
    "observed": "Observed",
    "ml_signal": "ML signal",
    "llm_interpretation": "LLM interpretation (not verified)",
    "human_confirmed": "Inspector-confirmed",
}
CSS = """
body { font-family: sans-serif; font-size: 10pt; }
h1 { font-size: 18pt; } h2 { font-size: 13pt; margin-top: 14pt; }
.tag { font-size: 8pt; color: #555555; } .warn { color: #a05a00; }
li { margin-bottom: 4pt; }
"""


def _e(text: object) -> str:
    return html.escape(str(text))


def _statement(st: ReportStatement) -> str:
    refs = "; ".join(_e(r.label) for r in st.evidence_refs)
    tags = [LABELS[st.provenance.value]] + (["UNCITED"] if "uncited" in st.flags else [])
    cite = f" Evidence: {refs}." if refs else ""
    return (f"<li>{_e(st.text)} <span class='tag'>[{_e(', '.join(tags))}]{cite}</span></li>")


def render_html(report: InspectionReport) -> str:
    m, a = report.metadata, report.asset
    parts = [f"<style>{CSS}</style>",
             f"<h1>Inspection Report {_e(m.inspection_code)} (v{m.version})</h1>",
             f"<p>{_e(m.title)}<br>Inspector: {_e(m.inspector)}<br>"
             f"Inspection date: {m.inspection_date:%Y-%m-%d}<br>"
             f"Generated: {m.generated_at:%Y-%m-%d %H:%M} UTC</p>"]
    if report.is_partial:
        parts.append(f"<p class='warn'>PARTIAL REPORT: {_e(report.partial_reason)}</p>")
    parts.append("<h2>Asset</h2><p>" + _e(
        f"{a.asset_code} - {a.name} ({a.asset_type}); manufacturer {a.manufacturer or 'n/a'}; "
        f"model {a.model_number or 'n/a'}; serial {a.serial_number or 'n/a'}; "
        f"location {a.location or 'n/a'}; status {a.status}") + "</p>")
    for sec in report.sections:
        body = "".join(_statement(s) for s in sec.statements) or "<li>None.</li>"
        parts.append(f"<h2>{_e(sec.title)}</h2><ul>{body}</ul>")
    files = "".join(f"<li>{_e(f.file_name)} ({_e(f.file_type)}"
                    f"{', ' + _e(f.document_role) if f.document_role else ''}; "
                    f"{_e(f.processing_status)})</li>" for f in report.supporting_files)
    parts.append(f"<h2>Supporting evidence files</h2><ul>{files or '<li>None.</li>'}</ul>")
    sm = report.system_metrics
    parts.append("<h2>System metrics (this inspection)</h2><p>" + _e(
        f"Chat turns: {sm.get('turns')}; answered: {sm.get('answered')}; refused (insufficient "
        f"evidence): {sm.get('refused_insufficient_evidence')}; clarifications: "
        f"{sm.get('clarifications')}; latency avg/p50/p95 ms: {sm.get('latency_ms_avg')}/"
        f"{sm.get('latency_ms_p50')}/{sm.get('latency_ms_p95')}") + "</p>")
    return "\n".join(parts)


def render_pdf(report: InspectionReport) -> bytes:
    story = pymupdf.Story(html=render_html(report))
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    page = pymupdf.paper_rect("a4")
    where = page + (36, 36, -36, -36)
    more = 1
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()
    return buffer.getvalue()
