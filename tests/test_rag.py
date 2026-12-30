import numpy as np

from app.rag.draft import RagService
from app.rag.knowledge_base import Chunk
from app.rag.retriever import rank_chunks


def test_rank_chunks_orders_by_cosine():
    q = np.array([1.0, 0.0])
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    result = rank_chunks(q, docs, top_k=3)
    assert [i for i, _ in result] == [0, 2, 1]


class FakeEncoder:
    def encode(self, texts, show_progress_bar=False):
        # "return" questions point along x, everything else along y.
        return np.array([[1.0, 0.0] if "return" in t.lower() else [0.0, 1.0] for t in texts])


def make_service():
    chunks = [
        Chunk(doc_id="01-returns.md", title="Returns", text="# Returns\n\nReturn within 7 days."),
        Chunk(doc_id="11-coupons.md", title="Coupons", text="# Coupons\n\nOne coupon per order."),
    ]
    embs = np.array([[1.0, 0.0], [0.0, 1.0]])
    return RagService(chunks, embs, FakeEncoder(), min_score=0.35)


def test_answer_cites_source():
    result = make_service().answer("Can I return this?")
    assert result["needs_human_review"] is False
    assert result["citations"] == ["01-returns.md"]
    assert "[01-returns.md]" in result["draft"]


def test_unanswerable_escalates():
    # Encoder maps this to the coupons direction with score 1.0 against
    # coupons, so use a service whose docs are orthogonal to the query.
    chunks = [Chunk(doc_id="01-returns.md", title="Returns", text="# Returns\n\nReturn within 7 days.")]
    service = RagService(chunks, np.array([[1.0, 0.0]]), FakeEncoder(), min_score=0.35)
    result = service.answer("Do you sell gift wrapping?")
    assert result["needs_human_review"] is True
    assert result["draft"] is None
