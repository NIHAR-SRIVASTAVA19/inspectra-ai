"""Thin ChromaDB wrapper. Chroma is only a retrieval index: PostgreSQL stays the source of
truth, and record ids equal the Postgres chunk ids (deterministic), so upserts are idempotent."""
from typing import Any

import chromadb
from pydantic import BaseModel

COLLECTION = "evidence_text"


class VectorHit(BaseModel):
    id: str
    score: float  # cosine similarity, 1.0 = identical direction
    text: str
    metadata: dict[str, Any]


class VectorStore:
    def __init__(self, client: Any) -> None:
        self._col = client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})

    @classmethod
    def persistent(cls, path: str) -> "VectorStore":
        return cls(chromadb.PersistentClient(path=path))

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if ids:
            self._col.upsert(ids=ids, embeddings=embeddings, documents=texts,
                             metadatas=metadatas)

    def delete_evidence(self, evidence_id: str, source_type: str | None = None) -> None:
        """Remove an evidence file's vectors (optionally only one source_type)."""
        where: dict[str, Any] = {"evidence_id": evidence_id}
        if source_type:
            where = {"$and": [where, {"source_type": source_type}]}
        self._col.delete(where=where)

    def count_evidence(self, evidence_id: str) -> int:
        return len(self._col.get(where={"evidence_id": evidence_id})["ids"])

    def count(self) -> int:
        return int(self._col.count())

    def query(self, embedding: list[float], k: int,
              where: dict[str, Any] | None = None) -> list[VectorHit]:
        if self.count() == 0:
            return []
        res = self._col.query(query_embeddings=[embedding], n_results=k, where=where)
        hits: list[VectorHit] = []
        for i, rid in enumerate(res["ids"][0]):
            hits.append(VectorHit(
                id=rid, score=round(1.0 - float(res["distances"][0][i]), 4),
                text=res["documents"][0][i], metadata=dict(res["metadatas"][0][i])))
        return hits
