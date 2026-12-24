"""Visual retrieval / interpretation / grounding evaluation on the synthetic demo video.

Uses the REAL providers from .env (Gemini captions, embeddings and interpretation) and the
ground truth in data/synthetic/video/demo_r12_ground_truth.json. Reports:
  * frame-retrieval hit@k and timestamp correctness of grounded citations
  * interpretation accuracy per interpreted frame (is the answer right for that timestamp?)
  * false groundings on questions about things that never appear in the video (must be 0)

Run:  python eval/eval_visual.py        (needs GEMINI_API_KEY; ~60 API calls)
"""
import json
import sys
import uuid
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.ingestion.video import extract_frames  # noqa: E402
from app.retrieval.chroma_store import VectorStore  # noqa: E402
from app.retrieval.frame_retriever import retrieve_frames  # noqa: E402
from app.schemas.visual import VisualClaim  # noqa: E402
from app.services.embedding_service import build_embedding_service  # noqa: E402
from app.services.visual_interpretation import interpret_frames  # noqa: E402
from app.services.vlm_service import GeminiVision, VisionError  # noqa: E402
from app.workflow.grounding import ground_claims  # noqa: E402

VIDEO = ROOT / "data" / "synthetic" / "video" / "demo_r12.mp4"
CACHE = ROOT / "eval" / "results" / "frame_captions_cache.json"
S = get_settings()


def in_any(t: float, intervals: list[list[float]]) -> bool:
    return any(a <= t < b for a, b in intervals)


def main() -> None:
    embedder = build_embedding_service(S)
    vlm = GeminiVision(S.gemini_api_key, S.gemini_llm_model, max_rpm=S.vlm_max_rpm)
    video_id = uuid.uuid5(uuid.NAMESPACE_URL, "demo_r12.mp4")
    frames = extract_frames(VIDEO, 2.0, 60)
    images = {uuid.uuid5(video_id, f"{f.timestamp_seconds}"): f for f in frames}

    cache: dict[str, str] = json.loads(CACHE.read_text("utf-8")) if CACHE.exists() else {}
    store = VectorStore(chromadb.EphemeralClient())
    ids, texts, metas = [], [], []
    for fid, f in images.items():
        key = f"{S.gemini_llm_model}:{f.timestamp_seconds}"
        if key not in cache:
            try:
                cache[key] = vlm.caption(f.jpeg)
            except VisionError as exc:
                print("caption failed at", f.timestamp_seconds, exc)
                continue
        ids.append(str(fid))
        texts.append(cache[key])
        metas.append({"source_type": "video_frame", "frame_id": str(fid),
                      "video_id": str(video_id), "timestamp_seconds": f.timestamp_seconds,
                      "file_name": "demo_r12.mp4"})
    CACHE.write_text(json.dumps(cache, indent=1), "utf-8")
    store.upsert(ids, embedder.embed_documents(texts), texts, metas)
    print(f"captioned+indexed {len(ids)}/{len(frames)} frames "
          f"({S.gemini_llm_model}, {embedder.name})")

    questions = json.loads((ROOT / "eval" / "visual_questions.json").read_text("utf-8"))
    rows = []
    interp_total = interp_correct = grounded_total = grounded_ts_ok = false_grounded = 0
    hit1 = hit3 = hit5 = positives = 0
    for q in questions:
        cands = retrieve_frames(q["q"], embedder, store, k=5)
        interps = interpret_frames(cands, q["q"], vlm,
                                   lambda fid: images[fid].jpeg, max_frames=3)
        claim = VisualClaim(text=f"Visual claim for: {q['q']}",
                            frame_ids=[i.frame_id for i in interps])
        grounding = ground_claims([claim], interps)
        g = grounding.claims[0]
        row = {"id": q["id"], "question": q["q"],
               "candidate_timestamps": [c.timestamp_seconds for c in cands],
               "interpretations": [{"t": i.timestamp_seconds, "status": i.status,
                                    "answers": i.shows_what_was_asked,
                                    "description": i.description} for i in interps],
               "grounded": g.status == "grounded", "cited_t": g.timestamp_seconds,
               "message": grounding.message}
        valid = q["valid"]
        if valid:
            positives += 1
            ok = [in_any(c.timestamp_seconds, valid) for c in cands]
            hit1 += ok[:1] == [True]
            hit3 += any(ok[:3])
            hit5 += any(ok[:5])
            for i in interps:
                if i.status == "interpreted":
                    interp_total += 1
                    expected = in_any(i.timestamp_seconds, valid)
                    interp_correct += bool(i.shows_what_was_asked) == expected
            if g.status == "grounded":
                grounded_total += 1
                grounded_ts_ok += in_any(g.timestamp_seconds or -1, valid)
                if q["expect_text"]:
                    row["text_ok"] = any(q["expect_text"] in (i.description or "")
                                         for i in interps if i.shows_what_was_asked)
        else:
            if g.status == "grounded":
                false_grounded += 1
            for i in interps:
                if i.status == "interpreted":
                    interp_total += 1
                    interp_correct += not i.shows_what_was_asked
        rows.append(row)
        print(q["id"], "grounded" if row["grounded"] else "NOT grounded",
              "cited_t=", row["cited_t"], "| top-5 t=", row["candidate_timestamps"])

    result = {
        "models": {"vlm": S.gemini_llm_model, "embedding": embedder.name},
        "frames_indexed": len(ids), "positive_questions": positives,
        "frame_retrieval": {"hit@1": hit1 / positives, "hit@3": hit3 / positives,
                            "hit@5": hit5 / positives},
        "grounded_citation_timestamp_correct": f"{grounded_ts_ok}/{grounded_total}",
        "interpretation_frame_accuracy": round(interp_correct / max(interp_total, 1), 3),
        "interpreted_frames": interp_total,
        "false_groundings_on_absent_things": false_grounded,
        "details": rows,
    }
    out = ROOT / "eval" / "results" / "visual_gemini.json"
    out.write_text(json.dumps(result, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
