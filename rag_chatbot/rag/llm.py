"""Anthropic client wrapper."""
from __future__ import annotations

from typing import Iterator

import anthropic

from settings import settings


class LLM:
    def __init__(self) -> None:
        settings.validate()
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        resp = self.client.messages.create(
            model=settings.llm_model,
            system=system,
            messages=messages,
            max_tokens=max_tokens or settings.llm_max_tokens,
            temperature=settings.llm_temperature if temperature is None else temperature,
        )
        return "".join(b.text for b in resp.content if b.type == "text")

    def stream(self, system: str, messages: list[dict]) -> Iterator[str]:
        with self.client.messages.stream(
            model=settings.llm_model,
            system=system,
            messages=messages,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
        ) as stream:
            yield from stream.text_stream
