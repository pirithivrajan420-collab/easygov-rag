"""Hybrid retrieval: dense (Chroma) + sparse (BM25), fused, then cross-encoder reranked."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from settings import settings

from . import models
from .vector_store import StoredChunk, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    page: int
    score: float  # final relevance, roughly 0..1
    doc_type: str = "general"
    section: str = ""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self._bm25: BM25Okapi | None = None
        self._corpus: list[StoredChunk] = []
        self._indexed_count = -1

    def _ensure_bm25(self) -> None:
        n = self.store.count()
        if n == self._indexed_count:
            return
        self._corpus = self.store.get_all()
        self._bm25 = (
            BM25Okapi([_tokenize(c.text) for c in self._corpus]) if self._corpus else None
        )
        self._indexed_count = n

    def invalidate(self) -> None:
        self._indexed_count = -1

    def search(
        self, query: str, top_k: int | None = None, doc_type: str | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or settings.top_k
        if self.store.count() == 0:
            return []
        self._ensure_bm25()
        alpha = settings.hybrid_alpha
        cand_k = max(settings.candidate_k, top_k)

        # Dense scores (cosine similarity)
        q_vec = models.embed([query])[0]
        dense = {
            c.id: (c, max(sim, 0.0)) for c, sim in self.store.query(q_vec, cand_k, doc_type)
        }

        # Sparse scores (BM25, normalised by the best hit)
        sparse: dict[str, float] = {}
        by_id = {c.id: c for c in self._corpus}
        if self._bm25 is not None and alpha < 1.0:
            raw = np.clip(self._bm25.get_scores(_tokenize(query)), 0, None)
            if doc_type:
                mask = np.array([c.doc_type == doc_type for c in self._corpus])
                raw = np.where(mask, raw, 0.0)
            top = np.argsort(raw)[::-1][:cand_k]
            peak = float(raw[top[0]]) if len(top) and raw[top[0]] > 0 else 0.0
            if peak > 0:
                sparse = {
                    self._corpus[i].id: float(raw[i]) / peak for i in top if raw[i] > 0
                }

        # Fuse
        fused: dict[str, float] = {}
        for cid in set(dense) | set(sparse):
            d = dense[cid][1] if cid in dense else 0.0
            s = sparse.get(cid, 0.0)
            fused[cid] = alpha * d + (1 - alpha) * s
        ranked = sorted(fused, key=fused.get, reverse=True)[:cand_k]
        chunks = [dense[c][0] if c in dense else by_id[c] for c in ranked]
        scores = [fused[c] for c in ranked]

        # Rerank with a cross-encoder
        if settings.use_reranker and chunks:
            try:
                scores = models.rerank_scores(query, [c.text for c in chunks])
            except Exception:
                logger.exception("Reranker failed; falling back to hybrid scores")

        results = [
            RetrievedChunk(c.id, c.text, c.source, c.page, float(s), c.doc_type, c.section)
            for c, s in zip(chunks, scores)
            if s >= settings.min_relevance_score
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
