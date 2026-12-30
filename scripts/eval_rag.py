"""Evaluate retrieval on the golden set: Hit@1, Hit@3, escalation accuracy."""

from __future__ import annotations

import json
from pathlib import Path

from app.rag.draft import RagService


def main() -> None:
    golden = json.loads(Path("evals/rag_golden_set.json").read_text())
    rag = RagService.from_kb()
    hit1 = hit3 = answerable = escalate_correct = unanswerable = 0
    rows = []
    for item in golden:
        result = rag.answer(item["question"])
        retrieved_ids = [r["doc_id"] for r in result["retrieved"]]
        if item["answerable"]:
            answerable += 1
            hit1 += bool(retrieved_ids and retrieved_ids[0] == item["expected_doc"])
            hit3 += item["expected_doc"] in retrieved_ids
        else:
            unanswerable += 1
            escalate_correct += bool(result["needs_human_review"])
        rows.append({**item, "retrieved": result["retrieved"], "needs_human_review": result["needs_human_review"]})
    summary = {
        "questions": len(golden),
        "answerable": answerable,
        "hit_at_1": round(hit1 / answerable, 4) if answerable else None,
        "hit_at_3": round(hit3 / answerable, 4) if answerable else None,
        "unanswerable": unanswerable,
        "escalation_accuracy": round(escalate_correct / unanswerable, 4) if unanswerable else None,
        "min_score": rag.min_score,
        "rows": rows,
    }
    Path("evals/rag_retrieval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
