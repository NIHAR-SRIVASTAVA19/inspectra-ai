from functools import partial
from typing import Any

import streamlit as st

from frontend import api_client as api
from frontend import voice_panel
from frontend.ui import call, short

KIND_NAMES = {
    "document_chunk": "Document", "telemetry_analysis": "Telemetry", "video_frame": "Video frame",
    "transcript_chunk": "Transcript", "asset_record": "Asset record",
    "inspection_record": "Inspection record", "finding": "Finding",
}


def render(inspection: dict[str, Any]) -> None:
    iid = inspection["id"]
    if inspection["status"] not in ("in_progress", "findings_review"):
        st.info("The copilot is available while the inspection is in progress or in findings "
                "review.")
        return
    conv_key, last_key = f"conv_{iid}", f"last_{iid}"
    convs = call(lambda: api.list_conversations(iid)) or []
    # There is always a conversation, so typed and spoken turns share one, and the voice panel
    # below never has to be rebuilt (which would hang up the call) once the first one exists.
    if conv_key not in st.session_state and not _open_conversation(iid, conv_key, convs):
        return
    head = st.columns([6, 2])
    head[0].caption("Answers cite evidence. Text written by the AI is labelled and is never a "
                    "confirmed finding. If nothing supports an answer, the copilot says so.")
    if head[1].button("New conversation", key=f"newconv_{iid}"):
        st.session_state.pop(last_key, None)
        _open_conversation(iid, conv_key, convs, fresh=True)
        st.rerun()

    current = next((c for c in convs if c["id"] == st.session_state.get(conv_key)), None)
    last: dict[str, Any] | None = st.session_state.get(last_key)
    # One fixed container: messages added above the voice panel must not change its position on
    # the page, or Streamlit rebuilds the panel and an ongoing call is dropped.
    with st.container(key=f"history_{iid}"):
        messages = current["messages"] if current else []
        for m in messages:
            _message(m, last)
        if not messages:
            st.caption("Ask about this asset, a procedure, the telemetry, past incidents or "
                       "the video.")

    _voice(iid, conv_key)

    prompt = st.chat_input("Ask about this inspection…", key=f"chat_input_{iid}")
    if prompt:
        with st.spinner("Working…"):
            resp = call(lambda: api.chat(iid, prompt, st.session_state.get(conv_key)))
        if resp:
            st.session_state[conv_key] = resp["conversation_id"]
            st.session_state[last_key] = resp
            st.rerun()


def _open_conversation(iid: str, conv_key: str, convs: list[dict[str, Any]],
                       fresh: bool = False) -> bool:
    """Select the latest conversation, or start one. An empty one is reused, not piled up."""
    latest = convs[-1] if convs else None
    if latest is None or (fresh and latest["messages"]):
        latest = call(lambda: api.start_conversation(iid))
    if latest:
        st.session_state[conv_key] = latest["id"]
    return bool(latest)


def _voice(iid: str, conv_key: str) -> None:
    """Optional microphone panel. Typed chat below keeps working whatever happens here."""
    with st.expander("🎤 Voice", expanded=False):
        st.caption("Speak your question. Audio is processed in memory and never stored. "
                   "Demo audio must be synthetic (speech-to-text runs on a hosted service). "
                   "After speaking, press Refresh to show the voice turns above.")
        voice_panel.render(iid, st.session_state.get(conv_key))
        if st.button("Refresh conversation", key=f"voice_refresh_{iid}"):
            st.rerun()


def _emotion_line(m: dict[str, Any]) -> str:
    if not m.get("emotion_label"):
        return "Emotion hint: not available for this recording"
    conf = m.get("emotion_confidence") or 0
    return (f"Emotion hint: {m['emotion_label']} ({conf:.0%}) - uncertain, a tone hint only; "
            "it never changes facts or findings")


def _message(m: dict[str, Any], last: dict[str, Any] | None) -> None:
    if m["role"] == "user":
        with st.chat_message("user"):
            st.write(m["content"])
            conf = m["intent_confidence"]
            meta = []
            if m["intent_label"] and conf is not None:
                meta.append(f"Intent: {m['intent_label'].replace('_', ' ')} "
                            f"({conf:.0%} confidence)")
            if m.get("input_mode") == "audio":
                meta.append(_emotion_line(m))
            st.caption(" · ".join(meta))
        return
    this_turn = last if last and last["message_id"] == m["id"] else None
    with st.chat_message("assistant"):
        st.write(m["content"])
        if m["answer_status"] == "answered":
            st.markdown(":orange-badge[AI-written - not verified]")
        elif m["answer_status"] == "insufficient_evidence":
            st.markdown(":gray-badge[No supporting evidence found]")
        elif m["answer_status"] == "clarification":
            st.markdown(":blue-badge[Needs clarification]")
        if this_turn and this_turn.get("finding_id"):
            st.success("A pending finding was saved. Review it in the Findings tab.")
        _evidence(m["evidence"])
        if this_turn:
            _frames(this_turn["frames"])
            for w in this_turn["warnings"]:
                st.caption(f"Note: {w.replace('_', ' ')}")


def _evidence(items: list[dict[str, Any]]) -> None:
    if not items:
        return
    cited = sum(1 for e in items if e["cited"])
    with st.expander(f"Evidence ({cited} cited of {len(items)} retrieved)"):
        for e in items:
            kind = KIND_NAMES.get(e["source_type"], e["source_type"])
            mark = "✅ cited" if e["cited"] else "not used"
            st.markdown(f"**[{e['evidence_key']}] {kind}** - {e['label']} · {mark}")
            st.caption(short(e["text"], 300))
            if e["source_type"] == "video_frame":
                data = call(partial(api.frame_image, e["source_record_id"]))
                if data:
                    st.image(data, caption=f"Frame at {e['timestamp_seconds']:.1f}s - "
                             "interpreted from the image itself", width=320)


def _frames(frames: list[dict[str, Any]]) -> None:
    if not frames:
        return
    with st.expander(f"Video frames examined ({len(frames)})"):
        for f in frames:
            data = call(partial(api.frame_image, f["frame_id"]))
            cols = st.columns([1, 2])
            if data:
                cols[0].image(data, width=220)
            if f["status"] == "interpreted":
                shows = "shows what was asked" if f["shows_what_was_asked"] else "does not show it"
                cols[1].markdown(f"**{f['timestamp_seconds']:.1f}s** · "
                                 f":green-badge[interpreted] · {shows}")
                cols[1].caption(short(f["description"] or "", 300))
            else:
                cols[1].markdown(f"**{f['timestamp_seconds']:.1f}s** · "
                                 ":red-badge[not interpreted]")
                cols[1].caption("The vision model was unavailable; the frame is shown but "
                                "nothing is claimed about it.")
