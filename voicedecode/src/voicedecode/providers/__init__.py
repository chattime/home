"""ASR providers."""

from __future__ import annotations

from voicedecode.config import Settings
from voicedecode.providers.base import ASRProvider, Capabilities, ProviderError
from voicedecode.providers.gemini import GeminiProvider

PROVIDERS = {"gemini": GeminiProvider}


def get_provider(name: str, settings: Settings, model: str | None = None) -> ASRProvider:
    try:
        factory = PROVIDERS[name.lower()]
    except KeyError:
        known = ", ".join(sorted(PROVIDERS))
        raise ProviderError(f"Unknown provider {name!r}. Available: {known}") from None
    return factory(settings, model=model)


__all__ = [
    "PROVIDERS",
    "ASRProvider",
    "Capabilities",
    "GeminiProvider",
    "ProviderError",
    "get_provider",
]
