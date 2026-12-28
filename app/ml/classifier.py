"""Ticket classification service and human-review routing rules."""

from __future__ import annotations

import os
from pathlib import Path

import joblib

# Intents where a wrong automated reply is costly, so a human always reviews.
SENSITIVE_INTENTS = {"complaint", "payment_issue", "delete_account"}


class TicketClassifier:
    def __init__(self, bundle: dict, confidence_threshold: float = 0.55):
        self.pipeline = bundle["pipeline"]
        self.intent_to_category: dict[str, str] = bundle["intent_to_category"]
        self.confidence_threshold = confidence_threshold

    @classmethod
    def from_path(cls, path: str | Path) -> "TicketClassifier":
        bundle = joblib.load(path)
        threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))
        return cls(bundle, confidence_threshold=threshold)

    def predict(self, text: str) -> dict:
        probabilities = self.pipeline.predict_proba([text])[0]
        best = int(probabilities.argmax())
        intent = str(self.pipeline.classes_[best])
        confidence = float(probabilities[best])
        category = self.intent_to_category.get(intent, "UNKNOWN")

        reasons: list[str] = []
        if confidence < self.confidence_threshold:
            reasons.append(f"low confidence ({confidence:.2f} < {self.confidence_threshold:.2f})")
        if intent in SENSITIVE_INTENTS:
            reasons.append(f"sensitive intent: {intent}")

        return {
            "category": category,
            "intent": intent,
            "confidence": round(confidence, 4),
            "needs_human_review": bool(reasons),
            "review_reasons": reasons,
        }
