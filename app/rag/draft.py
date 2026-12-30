"""Cited reply drafting with escalation when retrieval finds no evidence.

The LLM call is behind a small interface so tests can inject a fake and
production can plug in any chat model. The default template drafter keeps
the system runnable without an API key while preserving citations.
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np

from app.rag.knowledge_base import Chunk, load_chunks
from app.rag.retriever import rank_chunks

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
DEFAULT_MIN_SCORE = 0.35


class Drafter(Protocol):
    def draft(self, question: str, chunks: list[Chunk]) -> str: ...


class TemplateDrafter:
    """Deterministic fallback: quote the top policy in a friendly tone."""

    def draft(self, question: str, chunks: list[Chunk]) -> str:
        top = chunks[0]
        body = " ".join(top.text.splitlines()[2:]).strip()
        return f"Hi there! Thanks for reaching out. {body} [{top.doc_id}]"


class RagService:
    def __init__(self, chunks: list[Chunk], chunk_embs: np.ndarray, encoder, drafter: Drafter | None = None, min_score: float = DEFAULT_MIN_SCORE):
        self.chunks = chunks
        self.chunk_embs = chunk_embs
        self.encoder = encoder
        self.drafter = drafter or TemplateDrafter()
        self.min_score = min_score

    @classmethod
    def from_kb(cls, drafter: Drafter | None = None) -> "RagService":
        from sentence_transformers import SentenceTransformer

        chunks = load_chunks()
        encoder = SentenceTransformer(EMBEDDING_MODEL)
        embs = encoder.encode([c.text for c in chunks], show_progress_bar=False)
        min_score = float(os.getenv("RAG_MIN_SCORE", str(DEFAULT_MIN_SCORE)))
        return cls(chunks, np.asarray(embs), encoder, drafter=drafter, min_score=min_score)

    def retrieve(self, question: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q = np.asarray(self.encoder.encode([question], show_progress_bar=False)[0])
        return [(self.chunks[i], score) for i, score in rank_chunks(q, self.chunk_embs, top_k=top_k)]

    def answer(self, question: str) -> dict:
        hits = self.retrieve(question, top_k=3)
        best_chunk, best_score = hits[0]
        if best_score < self.min_score:
            return {
                "draft": None,
                "citations": [],
                "needs_human_review": True,
                "review_reasons": [f"no reliable source (best score {best_score:.2f} < {self.min_score:.2f})"],
                "retrieved": [{"doc_id": c.doc_id, "score": round(s, 4)} for c, s in hits],
            }
        cited = [c for c, s in hits if s >= self.min_score]
        return {
            "draft": self.drafter.draft(question, cited),
            "citations": [c.doc_id for c in cited],
            "needs_human_review": False,
            "review_reasons": [],
            "retrieved": [{"doc_id": c.doc_id, "score": round(s, 4)} for c, s in hits],
        }
