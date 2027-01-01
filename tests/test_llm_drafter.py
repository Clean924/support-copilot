from app.rag.draft import LlmDrafter, TemplateDrafter
from app.rag.knowledge_base import Chunk

CHUNKS = [Chunk(doc_id="01-returns.md", title="Returns", text="# Returns\n\nReturn within 7 days.")]


def test_llm_drafter_grounds_and_cites():
    captured = {}

    def fake_transport(url, headers, payload):
        captured.update(url=url, headers=headers, payload=payload)
        return {"choices": [{"message": {"content": "You can return it within 7 days. [01-returns.md]"}}]}

    drafter = LlmDrafter(api_key="test-key", model="test-model", transport=fake_transport)
    draft = drafter.draft("Can I return this?", CHUNKS)
    assert "[01-returns.md]" in draft
    assert captured["url"].endswith("/chat/completions")
    messages = captured["payload"]["messages"]
    assert "ONLY from the source documents" in messages[0]["content"]
    assert "[01-returns.md]" in messages[1]["content"]


def test_llm_drafter_appends_missing_citation():
    drafter = LlmDrafter(
        api_key="k", model="m",
        transport=lambda url, headers, payload: {"choices": [{"message": {"content": "Sure thing!"}}]},
    )
    assert drafter.draft("Can I return this?", CHUNKS).endswith("[01-returns.md]")


def test_from_env_unconfigured_returns_none(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert LlmDrafter.from_env() is None
    # Template fallback remains the no-key default.
    assert "[01-returns.md]" in TemplateDrafter().draft("q", CHUNKS)
