"""Thin wrapper around a persistent ChromaDB collection."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import chromadb

from settings import settings

logger = logging.getLogger(__name__)


@dataclass
class StoredChunk:
    id: str
    text: str
    source: str
    page: int
    doc_type: str = "general"
    section: str = ""


def _to_chunk(cid: str, text: str, meta: dict) -> StoredChunk:
    return StoredChunk(
        cid,
        text,
        meta["source"],
        int(meta.get("page", 0)),
        meta.get("doc_type", "general"),
        meta.get("section", ""),
    )


class VectorStore:
    def __init__(self) -> None:
        settings.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(settings.vector_db_dir))
        self._collection = self._open()

    def _open(self):
        return self._client.get_or_create_collection(
            name=settings.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self._collection.count()

    def upsert(self, ids, texts, metadatas, embeddings) -> None:
        batch = 500
        for i in range(0, len(ids), batch):
            self._collection.upsert(
                ids=ids[i : i + batch],
                documents=texts[i : i + batch],
                metadatas=metadatas[i : i + batch],
                embeddings=embeddings[i : i + batch],
            )

    def delete_source(self, source: str) -> None:
        self._collection.delete(where={"source": source})

    def reset(self) -> None:
        self._client.delete_collection(settings.collection_name)
        self._collection = self._open()

    def sources(self) -> dict[str, int]:
        """Return {source file: number of chunks}."""
        data = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for m in data["metadatas"] or []:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return dict(sorted(counts.items()))

    def get_all(self) -> list[StoredChunk]:
        data = self._collection.get(include=["documents", "metadatas"])
        return [
            _to_chunk(i, d, m)
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    def query(
        self, embedding: list[float], n: int, doc_type: str | None = None
    ) -> list[tuple[StoredChunk, float]]:
        """Return (chunk, cosine similarity) pairs, best first. Optional doc_type filter."""
        n = min(n, self.count())
        if n == 0:
            return []
        kwargs = {"where": {"doc_type": doc_type}} if doc_type else {}
        try:
            res = self._collection.query(
                query_embeddings=[embedding],
                n_results=n,
                include=["documents", "metadatas", "distances"],
                **kwargs,
            )
        except Exception:
            if not doc_type:
                raise
            logger.warning("Filtered query failed (no matching documents?)", exc_info=True)
            return []
        return [
            (_to_chunk(i, d, m), 1.0 - dist)
            for i, d, m, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
