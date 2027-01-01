from fastapi.testclient import TestClient

from app.db import TicketStore
from app.main import create_app
from tests.test_api import FakeClassifier


class FakeRag:
    def answer(self, text: str) -> dict:
        return {
            "draft": "Return within 7 days. [01-returns.md]",
            "citations": ["01-returns.md"],
            "needs_human_review": False,
            "review_reasons": [],
            "retrieved": [{"doc_id": "01-returns.md", "score": 0.9}],
        }


def make_client(tmp_path):
    store = TicketStore(tmp_path / "tickets.db")
    return TestClient(create_app(classifier=FakeClassifier(), rag_service=FakeRag(), store=store))


def test_classify_and_draft_are_persisted(tmp_path):
    client = make_client(tmp_path)
    r1 = client.post("/tickets/classify", json={"text": "Please cancel my order"})
    r2 = client.post("/tickets/draft", json={"text": "Can I return this jacket?"})
    assert r1.json()["ticket_id"] == 1
    assert r2.json()["ticket_id"] == 2

    records = client.get("/tickets").json()
    assert [r["kind"] for r in records] == ["draft", "classify"]  # newest first
    assert records[0]["citations"] == ["01-returns.md"]
    assert records[1]["intent"] == "cancel_order"
    assert records[0]["helpful"] is None
    assert records[0]["created_at"]


def test_feedback_roundtrip_and_404(tmp_path):
    client = make_client(tmp_path)
    ticket_id = client.post("/tickets/draft", json={"text": "Can I return this?"}).json()["ticket_id"]
    updated = client.post(f"/tickets/{ticket_id}/feedback", json={"helpful": True})
    assert updated.status_code == 200
    assert updated.json()["helpful"] is True
    assert client.get("/tickets").json()[0]["helpful"] is True
    assert client.post("/tickets/9999/feedback", json={"helpful": False}).status_code == 404
