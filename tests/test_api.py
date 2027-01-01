import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


class FakeClassifier:
    def predict(self, text: str) -> dict:
        return {
            "category": "ORDER",
            "intent": "cancel_order",
            "confidence": 0.93,
            "needs_human_review": False,
            "review_reasons": [],
        }


client = TestClient(create_app(classifier=FakeClassifier(),
                               database_path=Path(tempfile.mkdtemp()) / 'test.db'))


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_classify():
    response = client.post("/tickets/classify", json={"text": "Please cancel my order"})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "cancel_order"
    assert body["needs_human_review"] is False


def test_classify_rejects_too_short_text():
    response = client.post("/tickets/classify", json={"text": "hi"})
    assert response.status_code == 422
