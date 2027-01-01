"""Cited reply drafting with escalation when retrieval finds no evidence.

The LLM call is behind a small interface so tests can inject a fake and
production can plug in any chat model. The default template drafter keeps
the system runnable without an API key while preserving citations.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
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


class LlmDrafter:
    """OpenAI-compatible chat drafter (stdlib urllib, no extra dependency).

    Configured via LLM_API_KEY / LLM_BASE_URL / LLM_MODEL. The prompt
    restricts the model to the retrieved documents and requires [doc_id]
    citations, so answers stay grounded in the knowledge base.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        transport: Callable[[str, dict, dict], dict] | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport or self._http_post

    @classmethod
    def from_env(cls) -> "LlmDrafter | None":
        api_key = os.getenv("LLM_API_KEY")
        model = os.getenv("LLM_MODEL")
        if not api_key or not model:
            return None
        return cls(
            api_key=api_key,
            model=model,
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            timeout=float(os.getenv("LLM_TIMEOUT", "30")),
        )

    def _http_post(self, url: str, headers: dict, payload: dict) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def build_messages(self, question: str, chunks: list[Chunk]) -> list[dict]:
        sources = "\n\n".join(f"[{c.doc_id}] {c.title}\n{c.text}" for c in chunks)
        return [
            {
                "role": "system",
                "content": (
                    "You draft customer-support replies for EchoThreads. "
                    "Answer ONLY from the source documents provided; never use "
                    "outside knowledge or invent policy details. Cite every "
                    "factual claim with its source marker like [01-returns.md]. "
                    "If the sources do not answer the question, say so plainly "
                    "instead of guessing. Keep a friendly, colloquial tone."
                ),
            },
            {
                "role": "user",
                "content": f"Source documents:\n{sources}\n\nCustomer question: {question}",
            },
        ]

    def draft(self, question: str, chunks: list[Chunk]) -> str:
        payload = {
            "model": self.model,
            "messages": self.build_messages(question, chunks),
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data = self._transport(f"{self.base_url}/chat/completions", headers, payload)
        content = data["choices"][0]["message"]["content"].strip()
        if not content:
            raise ValueError("LLM returned an empty draft")
        if not any(f"[{c.doc_id}]" in content for c in chunks):
            content = f"{content} [{chunks[0].doc_id}]"
        return content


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
        return cls(chunks, np.asarray(embs), encoder, drafter=drafter or LlmDrafter.from_env(), min_score=min_score)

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
