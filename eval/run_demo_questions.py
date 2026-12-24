"""Ask the standard demo questions against a seeded API and save answers + timings.

    python eval/run_demo_questions.py [--api URL] [--inspection ID]

Uses the real stack (Gemini). Output: eval/results/demo_chat_run.json. The expected_* fields are
the checks used in docs/EVALUATION_REPORT.md; they are not asserted here, only recorded."""
import argparse
import json
import time
from pathlib import Path

import httpx

OUT = Path(__file__).parent / "results" / "demo_chat_run.json"
QUESTIONS = [  # (kind, question, expected intent, expected status)
    ("asset", "What is the model number and location of this rack?",
     "asset_information", "answered"),
    ("procedure", "What is the minimum permitted fan speed for this rack?",
     "procedure_lookup", "answered"),
    ("procedure", "How do I replace a failed fan tray?", "procedure_lookup", "answered"),
    ("telemetry", "Did fan 3 drop below its minimum speed during this inspection?",
     "telemetry_investigation", "answered"),
    ("telemetry", "What was the highest exhaust temperature and when did it happen?",
     "telemetry_investigation", "answered"),
    ("history", "Have we seen a similar fan problem on this rack in past inspections?",
     "historical_investigation", "answered"),
    ("visual", "When does the amber LED appear on the fan tray in the video?",
     "historical_investigation", "answered"),
    ("visual_absent", "Is there any smoke visible on the rack in the video?",
     "historical_investigation", "insufficient_evidence"),
    ("unanswerable", "What is the procedure for replacing the water cooling pump?",
     "procedure_lookup", "insufficient_evidence"),
    ("unanswerable", "What was the rack's power consumption last winter?",
     "telemetry_investigation", "insufficient_evidence"),
    ("ambiguous", "What about that one?", "general_conversation", "clarification"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000/api/v1")
    ap.add_argument("--inspection")
    args = ap.parse_args()
    http = httpx.Client(base_url=args.api, timeout=180)
    found = http.get("/inspections", params={"status": "in_progress"}).json()
    iid = args.inspection or found[0]["id"]
    conv: str | None = None
    rows = []
    for kind, q, exp_intent, exp_status in QUESTIONS:
        t0 = time.perf_counter()
        r = http.post(f"/inspections/{iid}/chat", json={"text": q, "conversation_id": conv})
        wall = round((time.perf_counter() - t0) * 1000)
        if r.status_code != 200:
            rows.append({"kind": kind, "question": q, "error": f"HTTP {r.status_code}"})
            print(f"[{kind}] HTTP {r.status_code}")
            continue
        a = r.json()
        conv = a["conversation_id"]
        cited = sum(1 for e in a["evidence"] if e["cited"])
        rows.append({
            "kind": kind, "question": q, "answer": a["text"], "status": a["answer_status"],
            "expected_status": exp_status, "intent": a["intent"]["label"],
            "expected_intent": exp_intent, "confidence": a["intent"]["confidence"],
            "route": a["route"], "evidence_retrieved": len(a["evidence"]),
            "evidence_cited": cited, "frames_examined": len(a["frames"]),
            "warnings": a["warnings"], "total_ms": a["total_ms"], "wall_ms": wall,
            "step_ms": a["step_timings_ms"]})
        mark = "ok " if a["answer_status"] == exp_status else "!! "
        print(f"{mark}[{kind:13}] {a['answer_status']:22} intent={a['intent']['label']:24} "
              f"{a['total_ms']:>8.0f} ms  cited {cited}/{len(a['evidence'])}")
        print(f"      {a['text'][:200]!r}")
        time.sleep(5)  # stay under the free-tier request limit
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"inspection_id": iid, "results": rows}, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
