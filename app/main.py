"""FastAPI entry point for SupportCopilot."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from app.db import TicketStore
from app.ml.classifier import TicketClassifier
from app.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    DraftRequest,
    DraftResponse,
    FeedbackRequest,
    TicketRecord,
)

DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))


def create_app(
    classifier: TicketClassifier | None = None,
    rag_service=None,
    store: TicketStore | None = None,
    database_path: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(title="SupportCopilot", version="0.2.0")
    state: dict = {"classifier": classifier, "rag": rag_service, "store": store}

    def get_store() -> TicketStore:
        if state["store"] is None:
            state["store"] = TicketStore(database_path)
        return state["store"]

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
        result = get_classifier().predict(request.text)
        result["ticket_id"] = get_store().record_classification(request.text, result)
        return result

    def get_rag():
        if state["rag"] is None:
            from app.rag.draft import RagService

            state["rag"] = RagService.from_kb()
        return state["rag"]

    @app.post("/tickets/draft", response_model=DraftResponse)
    def draft(request: DraftRequest) -> dict:
        result = get_rag().answer(request.text)
        result["ticket_id"] = get_store().record_draft(request.text, result)
        return result

    @app.get("/tickets", response_model=list[TicketRecord])
    def list_tickets(limit: int = Query(20, ge=1, le=100)) -> list[dict]:
        return get_store().list_recent(limit)

    @app.post("/tickets/{ticket_id}/feedback", response_model=TicketRecord)
    def feedback(ticket_id: int, request: FeedbackRequest) -> dict:
        record = get_store().set_feedback(ticket_id, request.helpful)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
        return record

    return app


app = create_app()
