"""Text-only structured LLM calls, shared by the translate and summarize stages.

Separate from the audio provider because these stages operate on text that has
already been transcribed. Keeping them apart is what lets a bare ASR provider
(no translation of its own) reuse exactly the same summary/translation code.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel

from voicedecode.config import Settings
from voicedecode.providers.base import ProviderError

T = TypeVar("T", bound=BaseModel)


def generate_structured(
    settings: Settings,
    *,
    schema: type[T],
    system: str,
    prompt: str,
    model: str | None = None,
    temperature: float = 0.0,
) -> T:
    """One structured text call, validated into `schema`."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:  # pragma: no cover
        raise ProviderError("google-genai is not installed. Run `uv sync`.") from exc

    client = genai.Client(api_key=settings.require_api_key())
    try:
        response = client.models.generate_content(
            model=model or settings.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=temperature,
            ),
        )
    except Exception as exc:
        raise ProviderError(f"Gemini text request failed: {exc}") from exc

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ProviderError("Gemini returned no content for a text stage.")
    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"Gemini returned non-JSON text: {text[:200]}") from exc
    return schema.model_validate(payload)
