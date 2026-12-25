"""The app must generate with the same settings the evaluation used.

Otherwise a live base-vs-fine-tuned comparison in the app isn't like-for-like, and a
model whose default context window is small could silently cut off the start of a
long grounded prompt (the instructions).
"""

import pytest

from app.config import settings
from app.services.llm_service import LLMService


class RecordingClient:
    def __init__(self):
        self.options = []

    def chat(self, *, model, messages, stream, options=None):
        self.options.append(options)
        return iter([{"message": {"content": "ok"}}]) if stream else {"message": {"content": "ok"}}


def _service():
    service = LLMService.__new__(LLMService)
    service.client = RecordingClient()
    service.model = "m"
    return service


@pytest.mark.asyncio
async def test_chat_stream_sends_context_window_and_temperature():
    service = _service()
    [t async for t in service.chat_stream([{"role": "user", "content": "q"}])]
    assert service.client.options[0] == {"num_ctx": settings.llm_num_ctx, "temperature": settings.llm_temperature}


def test_cpu_fallback_keeps_the_same_options():
    service = _service()
    service._chat_request([], stream=False, force_cpu=True)
    assert service.client.options[0] == {"num_ctx": settings.llm_num_ctx, "temperature": settings.llm_temperature, "num_gpu": 0}


def test_app_defaults_match_the_evaluation_settings():
    from scripts.finetune.eval_reader import GEN_OPTIONS

    assert settings.llm_num_ctx == GEN_OPTIONS["num_ctx"] == 4096
    assert settings.llm_temperature == GEN_OPTIONS["temperature"] == 0
