from app.ml.classifier import TicketClassifier


class FakePipeline:
    classes_ = ["complaint", "cancel_order"]

    def predict_proba(self, texts):
        import numpy as np

        return np.array([[0.9, 0.1]])


def test_sensitive_intent_needs_human_review():
    clf = TicketClassifier(
        {"pipeline": FakePipeline(), "intent_to_category": {"complaint": "FEEDBACK"}},
        confidence_threshold=0.55,
    )
    result = clf.predict("This is unacceptable, I want a manager")
    assert result["intent"] == "complaint"
    assert result["needs_human_review"] is True
