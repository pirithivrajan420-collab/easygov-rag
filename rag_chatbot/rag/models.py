"""Lazy-loaded local embedding and reranking models."""
from __future__ import annotations

import logging
from functools import lru_cache

from settings import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s", settings.embedding_model)
    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    logger.info("Loading rerank model %s", settings.rerank_model)
    return CrossEncoder(settings.rerank_model)


def embed(texts: list[str]) -> list[list[float]]:
    """Return L2-normalised embeddings (cosine similarity == dot product)."""
    vectors = _embedder().encode(
        texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32
    )
    return vectors.tolist()


def rerank_scores(query: str, passages: list[str]) -> list[float]:
    """Cross-encoder relevance in 0..1 (sigmoid of the raw logit)."""
    import numpy as np

    raw = np.asarray(_reranker().predict([(query, p) for p in passages]), dtype=float)
    return (1.0 / (1.0 + np.exp(-raw))).tolist()
