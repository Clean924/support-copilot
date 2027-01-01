"""Evaluate retrieval on the golden set, comparing three methods.

Methods: vector (multilingual embeddings + cosine), keyword (BM25), and
hybrid (reciprocal-rank fusion of both). Metrics per method: Hit@1, Hit@3
on answerable questions and escalation accuracy on unanswerable ones.

Escalation gates: vector uses the cosine evidence threshold (default
0.35); keyword requires a BM25 score >= KEYWORD_MIN_SCORE; hybrid answers
when either side passes its gate. The golden set is tiny (10 questions),
so treat every number as directional, not conclusive.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.rag.draft import RagService
from app.rag.hybrid import BM25Index, reciprocal_rank_fusion
from app.rag.retriever import rank_chunks

KEYWORD_MIN_SCORE = 1.0


def evaluate(golden: list[dict], retrieve) -> dict:
    """retrieve(question) -> (ranked [(doc_id, score)], needs_human_review)."""
    hit1 = hit3 = answerable = escalate_correct = unanswerable = 0
    rows = []
    for item in golden:
        ranked, escalated = retrieve(item["question"])
        retrieved_ids = [doc_id for doc_id, _ in ranked]
        if item["answerable"]:
            answerable += 1
            hit1 += bool(retrieved_ids and retrieved_ids[0] == item["expected_doc"])
            hit3 += item["expected_doc"] in retrieved_ids
        else:
            unanswerable += 1
            escalate_correct += bool(escalated)
        rows.append({
            **item,
            "retrieved": [{"doc_id": d, "score": round(s, 4)} for d, s in ranked],
            "needs_human_review": bool(escalated),
        })
    return {
        "hit_at_1": round(hit1 / answerable, 4) if answerable else None,
        "hit_at_3": round(hit3 / answerable, 4) if answerable else None,
        "escalation_accuracy": round(escalate_correct / unanswerable, 4) if unanswerable else None,
        "rows": rows,
    }


def main() -> None:
    golden = json.loads(Path("evals/rag_golden_set.json").read_text())
    rag = RagService.from_kb()
    bm25 = BM25Index(rag.chunks)
    doc_ids = [c.doc_id for c in rag.chunks]

    def vector_ranked(question: str):
        import numpy as np

        q = np.asarray(rag.encoder.encode([question], show_progress_bar=False)[0])
        return [(doc_ids[i], score) for i, score in rank_chunks(q, rag.chunk_embs, top_k=3)]

    def keyword_ranked(question: str):
        return [(doc_ids[i], score) for i, score in bm25.rank(question, top_k=3)]

    def vector(question: str):
        ranked = vector_ranked(question)
        return ranked, ranked[0][1] < rag.min_score

    def keyword(question: str):
        ranked = keyword_ranked(question)
        return ranked, ranked[0][1] < KEYWORD_MIN_SCORE

    def hybrid(question: str):
        v_ranked = vector_ranked(question)
        k_ranked = keyword_ranked(question)
        v_idx = [(doc_ids.index(d), s) for d, s in v_ranked]
        k_idx = [(doc_ids.index(d), s) for d, s in k_ranked]
        fused = [(doc_ids[i], s) for i, s in reciprocal_rank_fusion([v_idx, k_idx], top_k=3)]
        escalated = v_ranked[0][1] < rag.min_score and k_ranked[0][1] < KEYWORD_MIN_SCORE
        return fused, escalated

    methods = {name: evaluate(golden, fn) for name, fn in
               [("vector", vector), ("keyword_bm25", keyword), ("hybrid_rrf", hybrid)]}
    summary = {
        "questions": len(golden),
        "answerable": sum(1 for g in golden if g["answerable"]),
        "unanswerable": sum(1 for g in golden if not g["answerable"]),
        "min_score": rag.min_score,
        "keyword_min_score": KEYWORD_MIN_SCORE,
        # Legacy top-level fields mirror the vector method.
        "hit_at_1": methods["vector"]["hit_at_1"],
        "hit_at_3": methods["vector"]["hit_at_3"],
        "escalation_accuracy": methods["vector"]["escalation_accuracy"],
        "methods": methods,
        "note": (
            "Golden set is only 10 hand-written questions (8 answerable, 2 "
            "unanswerable, Chinese/English mixed) against an English "
            "knowledge base, so keyword BM25 is expected to struggle on "
            "Chinese questions and all numbers are directional only. "
            "Growing the set to 60 questions is on the roadmap."
        ),
    }
    Path("evals/rag_retrieval.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    for name, result in methods.items():
        print(name, {k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
