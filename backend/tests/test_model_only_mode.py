"""Model-only comparison mode: answers from the model alone, clearly labelled.

It must never retrieve, never attach sources, and must still refuse to run on an
unavailable model, exactly like normal mode.
"""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.models.schemas import ChatRequest
from app.prompts.medical import build_closed_book_prompt
from app.routers import chat as chat_router
from app.services.runtime_service import RuntimeStatus


class FakeDB:
    def __init__(self):
        self.added = []

    def add(self, obj):
        self.added.append(obj)

    async def commit(self):
        pass

    async def refresh(self, obj):
        if getattr(obj, "id", None) is None:
            obj.id = "conv-1"

    async def execute(self, *args, **kwargs):
        raise AssertionError("no DB queries expected in this scenario")


def _status(available: bool) -> RuntimeStatus:
    return RuntimeStatus(
        ollama_available=True,
        selected_model="m",
        selected_model_available=available,
        selected_model_matches_baseline=None,
        models=[],
        message=None if available else "Model 'm' is not installed.",
    )


@pytest.fixture
def harness(monkeypatch):
    calls = {"search": [], "system_prompt": None, "messages": None}

    def fake_search(*args, **kwargs):
        calls["search"].append((args, kwargs))
        return []

    async def fake_stream(messages, system_prompt="", model=None):
        calls["system_prompt"] = system_prompt
        calls["messages"] = messages
        yield "Yes. "
        yield "Answer."

    state = {"available": True}
    monkeypatch.setattr(chat_router, "EventSourceResponse", lambda gen: gen)
    monkeypatch.setattr(chat_router, "inspect_runtime", lambda *a, **k: _status(state["available"]))
    monkeypatch.setattr(chat_router.rag_service, "search", fake_search)
    monkeypatch.setattr(chat_router.llm_service, "chat_stream", fake_stream)
    return calls, state


async def _collect(mode: str) -> list[dict]:
    request = ChatRequest(message="Is metformin first-line?", mode=mode, model="m")
    stream = await chat_router.chat(request, db=FakeDB(), current_user=SimpleNamespace(id="u1"))
    return [json.loads(event) async for event in stream]


def test_model_only_rejects_unknown_mode():
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", mode="banana")


@pytest.mark.asyncio
async def test_model_only_skips_retrieval_and_returns_no_sources(harness):
    calls, _ = harness
    events = await _collect("model_only")

    assert calls["search"] == []
    done = [e for e in events if e["type"] == "done"][0]
    assert done["sources"] == [] and done["model_only"] is True
    assert calls["system_prompt"] == build_closed_book_prompt()
    assert calls["messages"] == [{"role": "user", "content": "Is metformin first-line?"}]


@pytest.mark.asyncio
async def test_model_only_with_unavailable_model_emits_error(harness):
    _, state = harness
    state["available"] = False
    events = await _collect("model_only")
    assert events[-1]["type"] == "error"


async def _collect_with_db(mode: str):
    db = FakeDB()
    request = ChatRequest(message="Is metformin first-line?", mode=mode, model="m")
    stream = await chat_router.chat(request, db=db, current_user=SimpleNamespace(id="u1"))
    return [json.loads(event) async for event in stream], db


@pytest.mark.asyncio
async def test_model_only_answer_always_carries_the_disclaimer(harness):
    # The fake model answers WITHOUT the disclaimer; the saved answer must still have it,
    # so a reloaded conversation can never look source-backed.
    from app.prompts.medical import MODEL_ONLY_DISCLAIMER
    from app.models.database import Message

    events, db = await _collect_with_db("model_only")
    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    saved = [m.content for m in db.added if isinstance(m, Message) and m.role == "assistant"]
    assert streamed.endswith(MODEL_ONLY_DISCLAIMER)
    assert saved and saved[0].endswith(MODEL_ONLY_DISCLAIMER)


@pytest.mark.asyncio
async def test_model_only_does_not_duplicate_an_existing_disclaimer(harness, monkeypatch):
    from app.prompts.medical import MODEL_ONLY_DISCLAIMER

    async def stream_with_disclaimer(messages, system_prompt="", model=None):
        yield "Yes. Answer.\n\n" + MODEL_ONLY_DISCLAIMER

    monkeypatch.setattr(chat_router.llm_service, "chat_stream", stream_with_disclaimer)
    events, _ = await _collect_with_db("model_only")
    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    assert streamed.count(MODEL_ONLY_DISCLAIMER) == 1
