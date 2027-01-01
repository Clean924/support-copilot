"""Keyword (BM25) retrieval and rank fusion for hybrid search.

Pure standard library. Tokenisation keeps Latin words and CJK character
bigrams so Chinese questions can still match Chinese text; the current
knowledge base is English, so cross-lingual questions rely on the vector
side of the hybrid — the evaluation script measures exactly that.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from app.rag.knowledge_base import Chunk

_LATIN = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[一-鿿]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = _LATIN.findall(text)
    for run in _CJK.findall(text):
        tokens.extend(run)  # single characters
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))  # bigrams
    return tokens


class BM25Index:
    """Small BM25 implementation over knowledge-base chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(f"{c.title} {c.text}") for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        doc_freq: Counter = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def scores(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        result: list[float] = []
        for i, freqs in enumerate(self.term_freqs):
            score = 0.0
            length_norm = 1 - self.b + self.b * (self.doc_len[i] / self.avg_len if self.avg_len else 1)
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                score += self.idf.get(term, 0.0) * (tf * (self.k1 + 1)) / (tf + self.k1 * length_norm)
            result.append(score)
        return result

    def rank(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        scores = self.scores(query)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in order[:top_k]]


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]], top_k: int = 3, k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked lists by reciprocal rank; returns (index, fused_score)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (index, _score) in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank)
    order = sorted(fused, key=lambda i: fused[i], reverse=True)
    return [(i, fused[i]) for i in order[:top_k]]
