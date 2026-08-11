"""The provider interface.

`Capabilities` is what makes this pluggable rather than aspirational: the
pipeline asks a provider what it already did, then runs only the stages that are
still missing. One audio-native call can therefore cover transcription,
diarization, language tagging, and translation at once, while a plain ASR
provider gets the staged text-only fallback — with no branching in either
provider's own code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from voicedecode.audio import NormalizedAudio
from voicedecode.models import Transcript


@dataclass(frozen=True)
class Capabilities:
    diarization: bool = False
    """Provider labels speakers itself."""

    language_tags: bool = False
    """Provider labels each segment's language itself."""

    translation: bool = False
    """Provider supplies English translations itself."""

    timestamps: bool = True
    """Provider returns per-segment start/end times."""


class ProviderError(RuntimeError):
    """A provider could not produce a transcript."""


@runtime_checkable
class ASRProvider(Protocol):
    name: str
    model: str
    capabilities: Capabilities

    def transcribe(self, audio: NormalizedAudio) -> Transcript:
        """Turn normalized audio into a transcript."""
        ...
