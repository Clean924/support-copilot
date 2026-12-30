"""Vector retrieval over the help-centre knowledge base.

`rank_chunks` was written by silence in a fill-in exercise on 2026-12-30.
"""

from __future__ import annotations

import numpy as np


def rank_chunks(query_emb: np.ndarray, chunk_embs: np.ndarray, top_k: int = 3) -> list[tuple[int, float]]:
    """Return the indices and cosine-similarity scores of the top-k chunks.

    Args:
        query_emb: shape (d,), embedding of the user's question.
        chunk_embs: shape (n, d), embeddings of all knowledge-base chunks.
        top_k: how many chunks to return.

    Returns:
        List of (chunk_index, score) sorted by score, highest first.
    """
    dots = chunk_embs @ query_emb
    norms = np.linalg.norm(chunk_embs, axis=1) * np.linalg.norm(query_emb)
    similarity = dots / norms
    top_idx = np.argsort(similarity)[::-1][:top_k]
    return [(int(i), float(similarity[i])) for i in top_idx]
