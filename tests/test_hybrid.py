from app.rag.hybrid import BM25Index, reciprocal_rank_fusion, tokenize
from app.rag.knowledge_base import Chunk
from scripts.eval_rag import evaluate

CHUNKS = [
    Chunk(doc_id="01-returns.md", title="Returns", text="# Returns\n\nReturn items within 7 days for a refund."),
    Chunk(doc_id="11-coupons.md", title="Coupons", text="# Coupons\n\nOne coupon code per order."),
    Chunk(doc_id="04-shipping.md", title="Shipping", text="# Shipping\n\nFree shipping over fifty dollars."),
]


def test_bm25_ranks_keyword_match_first():
    ranked = BM25Index(CHUNKS).rank("coupon code", top_k=3)
    assert CHUNKS[ranked[0][0]].doc_id == "11-coupons.md"
    assert ranked[0][1] > 0


def test_tokenize_cjk_bigrams():
    tokens = tokenize("包邮吗 free")
    assert "包邮" in tokens and "free" in tokens


def test_rrf_fusion_prefers_agreement():
    fused = reciprocal_rank_fusion([[(0, 0.9), (1, 0.5)], [(1, 3.0), (0, 1.0)]], top_k=2)
    assert {i for i, _ in fused} == {0, 1}


def test_evaluate_metrics_with_fake_retriever():
    golden = [
        {"question": "q1", "expected_doc": "a.md", "answerable": True},
        {"question": "q2", "expected_doc": "b.md", "answerable": True},
        {"question": "q3", "expected_doc": None, "answerable": False},
    ]
    answers = {
        "q1": ([("a.md", 0.9)], False),
        "q2": ([("a.md", 0.9), ("b.md", 0.8)], False),
        "q3": ([("a.md", 0.1)], True),
    }
    result = evaluate(golden, lambda q: answers[q])
    assert result["hit_at_1"] == 0.5
    assert result["hit_at_3"] == 1.0
    assert result["escalation_accuracy"] == 1.0
