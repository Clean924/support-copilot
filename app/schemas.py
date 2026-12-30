from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=4000, examples=["I want to cancel my order"])


class ClassifyResponse(BaseModel):
    category: str
    intent: str
    confidence: float
    needs_human_review: bool
    review_reasons: list[str]


class DraftRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=4000, examples=["Can I return a jacket after 10 days?"])


class RetrievedDoc(BaseModel):
    doc_id: str
    score: float


class DraftResponse(BaseModel):
    draft: str | None
    citations: list[str]
    needs_human_review: bool
    review_reasons: list[str]
    retrieved: list[RetrievedDoc]
