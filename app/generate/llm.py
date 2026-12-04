"""LLM client behind one interface: watsonx.ai chat (Llama 4 Maverick by default)."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from app.config import get_settings


class LLMClient(Protocol):
    model_id: str

    def chat(self, messages: list[dict], max_tokens: int = 800, temperature: float = 0.0) -> str: ...


class WatsonxChat:
    def __init__(self, model_id: str):
        from ibm_watsonx_ai.foundation_models import ModelInference

        from app.watsonx import credentials, scope
        self.model_id = model_id
        self._model = ModelInference(model_id=model_id, credentials=credentials(), **scope())

    def chat(self, messages: list[dict], max_tokens: int = 800, temperature: float = 0.0) -> str:
        resp = self._model.chat(messages=messages, params={"max_tokens": max_tokens, "temperature": temperature})
        return (resp["choices"][0]["message"]["content"] or "").strip()


@lru_cache
def get_llm() -> LLMClient:
    return WatsonxChat(get_settings().watsonx_model_id)
