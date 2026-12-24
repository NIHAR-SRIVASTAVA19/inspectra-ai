"""Retrieval evaluation over the synthetic documents (text chunks).

Indexes the PDFs in data/synthetic/docs into an ephemeral Chroma store with the configured
embedding provider, then reports recall@k and MRR (with and without role filtering) and the top
scores of unanswerable questions (used later to set the 'insufficient evidence' score cut-off).

Run (real numbers need a Gemini key):
    python eval/eval_retrieval.py                       # EMBEDDING_PROVIDER from .env
    EMBEDDING_PROVIDER=fake python eval/eval_retrieval.py   # offline smoke test, NOT quality
"""
import json
import sys
import uuid
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.ingestion.chunking import chunk_pages  # noqa: E402
from app.ingestion.document import extract_pages  # noqa: E402
from app.retrieval.chroma_store import VectorStore  # noqa: E402
from app.services.embedding_service import build_embedding_service  # noqa: E402

DOCS = ROOT / "data" / "synthetic" / "docs"
KS = (1, 3, 5)


def main() -> None:
    settings = get_settings()
    embedder = build_embedding_service(settings)
    store = VectorStore(chromadb.EphemeralClient())
    roles = {"R12_Cooling_Power_Environmental_Manual.pdf": "manual"}

    ids, texts, metas = [], [], []
    for pdf in sorted(DOCS.glob("*.pdf")):
        role = roles.get(pdf.name, "historical_report")
        ev = uuid.uuid5(uuid.NAMESPACE_URL, pdf.name)
        for c in chunk_pages(ev, extract_pages(pdf.read_bytes()).pages):
            ids.append(str(c.id))
            texts.append(c.text)
            metas.append({"file_name": pdf.name, "document_role": role, "section": c.section or "",
                          "page_number": c.page_number, "evidence_id": str(ev)})
    emb_in = [f"{m['section']}\n{t}" if m["section"] else t
              for t, m in zip(texts, metas, strict=True)]
    store.upsert(ids, embedder.embed_documents(emb_in), texts, metas)
    print(f"indexed {len(ids)} chunks with {embedder.name}")

    questions = json.loads((ROOT / "eval" / "retrieval_questions.json").read_text("utf-8"))
    answerable = [q for q in questions if q.get("answerable", True)]
    result: dict[str, object] = {"provider": embedder.name, "chunks": len(ids), "runs": {}}

    for label, use_role in (("no_filter", False), ("role_filter", True)):
        ranks: list[int | None] = []
        for q in answerable:
            where = {"document_role": q["role"]} if use_role else None
            hits = store.query(embedder.embed_query(q["q"]), max(KS), where)
            rank = next((i + 1 for i, h in enumerate(hits)
                         if h.metadata["file_name"] == q["file"]
                         and h.metadata["section"] in q["sections"]), None)
            ranks.append(rank)
        run = {f"recall@{k}": round(sum(1 for r in ranks if r and r <= k) / len(ranks), 3)
               for k in KS}
        run["mrr"] = round(sum(1 / r for r in ranks if r) / len(ranks), 3)
        run["misses"] = [q["id"] for q, r in zip(answerable, ranks, strict=True) if not r or r > 5]
        result["runs"][label] = run  # type: ignore[index]
        print(label, run)

    top_answerable = []
    for q in answerable:
        h = store.query(embedder.embed_query(q["q"]), 1)
        top_answerable.append(h[0].score if h else 0.0)
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    top_unans = []
    for q in unanswerable:
        h = store.query(embedder.embed_query(q["q"]), 1)
        top_unans.append(h[0].score if h else 0.0)
    result["top1_score"] = {
        "answerable_min": round(min(top_answerable), 3),
        "answerable_mean": round(sum(top_answerable) / len(top_answerable), 3),
        "unanswerable_max": round(max(top_unans), 3),
        "unanswerable_mean": round(sum(top_unans) / len(top_unans), 3),
    }
    print("top-1 score", result["top1_score"])
    out = ROOT / "eval" / "results" / f"retrieval_{settings.embedding_provider}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
