from typing import Any

import streamlit as st

from frontend import api_client as api
from frontend.ui import call


def render(inspection: dict[str, Any], _locked: dict[str, str]) -> None:
    live, offline = st.tabs(["Live system metrics", "Model evaluation"])
    with live:
        _live(inspection)
    with offline:
        _evaluation()


def _live(inspection: dict[str, Any]) -> None:
    scope = st.radio("Scope", ["This inspection", "All inspections"], horizontal=True,
                     key=f"metrics_scope_{inspection['id']}")
    m = call(lambda: api.metrics(inspection["id"] if scope == "This inspection" else None))
    if not m:
        return
    if not m["turns"]:
        st.info("No chat turns yet.")
        return
    c = st.columns(5)
    c[0].metric("Chat turns", m["turns"])
    c[1].metric("Answered", m["answered"])
    c[2].metric("Refused (no evidence)", m["refused_insufficient_evidence"])
    c[3].metric("Clarifications", m["clarifications"])
    c[4].metric("Degraded / errors", m["degraded"] + m["errors"])
    lat = st.columns(4)
    lat[0].metric("Latency avg (ms)", m["latency_ms_avg"])
    lat[1].metric("p50 (ms)", m["latency_ms_p50"])
    lat[2].metric("p95 (ms)", m["latency_ms_p95"])
    lat[3].metric("Traced in Langfuse", f"{m['traced_turns']} / {m['turns']}")
    st.subheader("Token usage")
    tok = st.columns(2)
    tok[0].metric("Input tokens", f"{m['input_tokens']:,}")
    tok[1].metric("Output tokens", f"{m['output_tokens']:,}")
    st.caption("Language and vision model calls made while answering, as reported by the "
               "provider. Per-call numbers are in Langfuse.")
    st.subheader("Intent classifier at runtime")
    conf = st.columns(2)
    conf[0].metric("Average confidence", m["intent_avg_confidence"])
    conf[1].metric("Clarification (fallback) rate", m["intent_fallback_rate"])
    st.subheader("Turns by route")
    st.bar_chart(m["by_route"])
    st.subheader("Time per step (ms)")
    st.dataframe([{"step": k, "avg ms": v, "p95 ms": m["step_ms_p95"].get(k)}
                  for k, v in m["step_ms_avg"].items()], width="stretch", hide_index=True)
    v = m["voice"]
    st.subheader("Voice")
    if not v["turns"]:
        st.caption("No voice turns yet.")
        return
    vc = st.columns(5)
    vc[0].metric("Voice turns", v["turns"])
    vc[1].metric("End to end p50 (ms)", v["e2e_ms_p50"])
    vc[2].metric("End to end p95 (ms)", v["e2e_ms_p95"])
    vc[3].metric("Speech-to-text avg (ms)", v["stt_ms_avg"])
    vc[4].metric("Text-to-speech avg (ms)", v["tts_ms_avg"])
    st.caption("End to end = end of the spoken question until the answer audio is ready. "
               "Emotion model avg: " f"{v['ser_ms_avg']} ms (runs in parallel with transcription).")


def _evaluation() -> None:
    e = call(api.evaluation)
    if not e:
        return
    st.caption("Offline results from the saved evaluation runs (test set / synthetic corpus).")
    if e["intent"]:
        i = e["intent"]
        st.subheader("Intent classifier")
        c = st.columns(4)
        c[0].metric("Test accuracy", i["accuracy"])
        c[1].metric("Macro-F1", i["macro_f1"])
        c[2].metric("Fallback threshold", i["threshold"])
        c[3].metric("Fallback rate (test)", i["fallback_rate"])
        st.caption(f"Model: {i['model']} · {i['test_examples']} held-out test examples")
        st.dataframe([{"intent": k.replace("_", " "), **v} for k, v in i["per_class"].items()],
                     width="stretch", hide_index=True)
    else:
        st.info("Run `python -m ml.train_intent` to produce the intent evaluation.")
    if e["retrieval"]:
        r = e["retrieval"]
        st.subheader("Text retrieval")
        st.caption(f"{r['embedding']} · {r['chunks']} chunks")
        st.dataframe([{"setting": k.replace("_", " "), **{m: v for m, v in x.items()
                                                          if m != "misses"}}
                      for k, x in r["runs"].items()], width="stretch", hide_index=True)
    if e["visual"]:
        v = e["visual"]
        st.subheader("Video frames")
        vis = st.columns(3)
        vis[0].metric("Frame hit@1", round(v["frame_retrieval"]["hit@1"], 2))
        vis[1].metric("Grounded timestamps correct", v["grounded_citation_timestamp_correct"])
        vis[2].metric("False groundings", v["false_groundings_on_absent_things"])
