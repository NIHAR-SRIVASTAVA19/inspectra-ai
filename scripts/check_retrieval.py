"""Show which document chunks a question retrieves from the synthetic PDFs, with scores.
No database or running app needed. Uses EMBEDDING_PROVIDER from .env (Gemini calls the API).

    python scripts/check_retrieval.py "What is the minimum allowed fan speed?"
"""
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
from app.workflow.deps import WorkflowDeps  # noqa: E402

MANUAL = "R12_Cooling_Power_Environmental_Manual.pdf"


def main(questions: list[str]) -> None:
    settings = get_settings()
    embedder = build_embedding_service(settings)
    store = VectorStore(chromadb.EphemeralClient())

    ids, texts, inputs, metas = [], [], [], []
    for pdf in sorted((ROOT / "data" / "synthetic" / "docs").glob("*.pdf")):
        role = "manual" if pdf.name == MANUAL else "historical_report"
        for c in chunk_pages(uuid.uuid5(uuid.NAMESPACE_URL, pdf.name),
                             extract_pages(pdf.read_bytes()).pages):
            ids.append(str(c.id))
            texts.append(c.text)
            inputs.append(f"{c.section}\n{c.text}" if c.section else c.text)
            metas.append({"file_name": pdf.name, "document_role": role,
                          "section": c.section or "", "page_number": c.page_number})
    store.upsert(ids, embedder.embed_documents(inputs), texts, metas)
    floor = settings.retrieval_min_score
    print(f"indexed {len(ids)} chunks with {embedder.name}; minimum score {floor}")

    for question in questions:
        vector = embedder.embed_query(question)
        print(f"\nQUESTION: {question}")
        for role in ("manual", "historical_report"):
            print(f"  [{role}]")
            for hit in store.query(vector, WorkflowDeps.k, {"document_role": role}):
                m = hit.metadata
                mark = "KEPT   " if hit.score >= floor else "dropped"
                print(f"    {mark} {hit.score:.3f}  p{m['page_number']}  {m['section']}  "
                      f"({m['file_name']})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
