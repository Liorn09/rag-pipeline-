"""Thin wrapper around the Anthropic Messages API.

Kept deliberately small: one function, provider details isolated here.
Swap providers (or add fallbacks / retries / streaming) without touching
the rest of the pipeline. See https://docs.claude.com/en/api/overview
"""

from __future__ import annotations

from functools import lru_cache

from anthropic import Anthropic

from app.config import get_settings


@lru_cache
def _client() -> Anthropic:
    return Anthropic(api_key=get_settings().anthropic_api_key)


def complete(system: str, user_message: str) -> str:
    settings = get_settings()
    response = _client().messages.create(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    return "".join(block.text for block in response.content if block.type == "text")
