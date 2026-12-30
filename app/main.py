"""FastAPI entry point for SupportCopilot."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.ml.classifier import TicketClassifier
from app.schemas import ClassifyRequest, ClassifyResponse, DraftRequest, DraftResponse

DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))


def create_app(classifier: TicketClassifier | None = None, rag_service=None) -> FastAPI:
    app = FastAPI(title="SupportCopilot", version="0.1.0")
    state: dict = {"classifier": classifier, "rag": rag_service}

    def get_classifier() -> TicketClassifier:
        if state["classifier"] is None:
            if not DEFAULT_MODEL_PATH.exists():
                raise HTTPException(
                    status_code=503,
                    detail="Model not trained yet. Run scripts/download_data.py and scripts/train_classifier.py first.",
                )
            state["classifier"] = TicketClassifier.from_path(DEFAULT_MODEL_PATH)
        return state["classifier"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_ready": state["classifier"] is not None or DEFAULT_MODEL_PATH.exists()}

    @app.post("/tickets/classify", response_model=ClassifyResponse)
    def classify(request: ClassifyRequest) -> dict:
        return get_classifier().predict(request.text)

    def get_rag():
        if state["rag"] is None:
            from app.rag.draft import RagService

            state["rag"] = RagService.from_kb()
        return state["rag"]

    @app.post("/tickets/draft", response_model=DraftResponse)
    def draft(request: DraftRequest) -> dict:
        return get_rag().answer(request.text)

    return app


app = create_app()
