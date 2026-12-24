"""Turns retrieval/analysis results into numbered EvidenceItems for the LLM prompt.

Only these builders create evidence, so the LLM can only cite things the system really
retrieved. Video frames are included only if the frame itself was interpreted AND the
interpretation says it shows what was asked (never from a caption alone)."""
from collections.abc import Iterable

from app.retrieval.text_retriever import RetrievedChunk
from app.schemas.provenance import EvidenceItem, EvidenceKind
from app.schemas.telemetry import AnalysisResultOut
from app.schemas.visual import FrameInterpretation


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:g}"


def _limit_text(threshold: object) -> str | None:
    """'minimum 3000' / 'maximum 38' / 'range 20 to 80' from the stored threshold."""
    if not isinstance(threshold, dict):
        return None
    lo, hi = threshold.get("min"), threshold.get("max")
    if lo is not None and hi is not None:
        return f"allowed range {_fmt(float(lo))} to {_fmt(float(hi))}"
    if lo is not None:
        return f"minimum allowed {_fmt(float(lo))}"
    if hi is not None:
        return f"maximum allowed {_fmt(float(hi))}"
    return None


def _reading_text(a: AnalysisResultOut, unit: str, data: dict[str, object]) -> str:
    """One reading, for a question about a moment ("at 10:20")."""
    text = (f"{a.sensor_name} ({unit}) reading at {a.window_start:%Y-%m-%d %H:%M} UTC: "
            f"{_fmt(a.min_value)} (CSV row {data['source_row_number']})")
    if limit := _limit_text(data.get("threshold")):
        text += f"; {limit}, so {'outside' if a.exceedance_count else 'within'} the limit"
    return text + "."


def telemetry_text(a: AnalysisResultOut) -> str:
    """Deterministic sentence built only from stored numbers (the LLM may quote these)."""
    data = a.analysis_data or {}
    unit = str(data.get("unit") or "")
    if data.get("source_row_number") is not None:
        return _reading_text(a, unit, data)
    parts = [f"{a.sensor_name} ({unit}) between {a.window_start:%Y-%m-%d %H:%M} and "
             f"{a.window_end:%H:%M} UTC: min {_fmt(a.min_value)}, "
             f"max {_fmt(a.max_value)}, "
             f"mean {_fmt(a.mean_value)}"]
    limit = _limit_text(data.get("threshold")) or (
        f"limit {_fmt(a.threshold_value)}" if a.threshold_value is not None else None)
    if limit:
        n = a.exceedance_count
        parts.append(f"{limit}; {n} reading{'s' if n != 1 else ''} outside the limit")
    for key, what in (("max_at", "maximum"), ("min_at", "minimum")):
        if data.get(key):
            parts.append(f"{what} first reached at {data[key]}")
    raw = data.get("exceedances")
    if isinstance(raw, list) and raw:
        first = raw[0]
        if isinstance(first, dict):
            parts.append(f"first outside the limit at {first.get('timestamp')} "
                         f"(value {first.get('value')}, CSV row {first.get('source_row_number')})")
    return "; ".join(parts) + "."


_HOW_READ = {
    "table": " · table",
    "figure": " · figure, AI-described",
    "ocr": " · scanned page, read by OCR",
}


def _how_read(chunk: RetrievedChunk) -> str:
    """Tell the reader when a source is not the PDF's own text: tables are structured rows,
    figure descriptions are machine-written, OCR text can contain misreadings."""
    note = _HOW_READ.get(chunk.content_type, "")
    if chunk.content_type == "ocr" and chunk.extraction_confidence is not None:
        note = f" · scanned page, OCR confidence {chunk.extraction_confidence:.0%}"
    return note


def build_evidence(
    chunks: Iterable[RetrievedChunk] = (),
    analyses: Iterable[AnalysisResultOut] = (),
    interpretations: Iterable[FrameInterpretation] = (),
) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []

    def key() -> str:
        return f"E{len(items) + 1}"

    for c in chunks:
        if c.source_type == "transcript_chunk":
            at = f" @{c.start_time:.1f}s" if c.start_time is not None else ""
            items.append(EvidenceItem(
                key=key(), kind=EvidenceKind.TRANSCRIPT_CHUNK, source_id=c.chunk_id,
                label=f"{c.file_name} transcript{at}", text=c.text,
                timestamp_seconds=c.start_time))
        else:
            loc = ", ".join(x for x in (f"p.{c.page_number}" if c.page_number else "",
                                        c.section or "") if x)
            items.append(EvidenceItem(
                key=key(), kind=EvidenceKind.DOCUMENT_CHUNK, source_id=c.chunk_id,
                label=f"{c.file_name}" + (f", {loc}" if loc else "") + _how_read(c), text=c.text))
    for a in analyses:
        items.append(EvidenceItem(
            key=key(), kind=EvidenceKind.TELEMETRY_ANALYSIS, source_id=a.id,
            label=f"telemetry analysis: {a.sensor_name}", text=telemetry_text(a)))
    for i in interpretations:
        if i.status == "interpreted" and i.shows_what_was_asked and i.description:
            items.append(EvidenceItem(
                key=key(), kind=EvidenceKind.VIDEO_FRAME, source_id=i.frame_id,
                label=f"video frame @{i.timestamp_seconds:.1f}s", text=i.description,
                timestamp_seconds=i.timestamp_seconds))
    return items
