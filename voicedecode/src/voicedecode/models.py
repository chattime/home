"""The data contract.

Every pipeline stage reads and writes these types. Keeping the contract in one
place is what lets a provider that natively supplies diarization/translation
replace three stages, while a bare ASR provider falls back to running them.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# The languages this app is built for. `mixed` is not a cop-out: a Manglish
# clause genuinely interleaves two languages below segment granularity, and
# labelling that honestly is more useful than forcing a single winner.
Language = Literal["en", "en-MY", "ms", "zh", "yue", "ta", "mixed", "unknown"]

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "en-MY": "Malaysian English",
    "ms": "Bahasa Malaysia",
    "zh": "Mandarin",
    "yue": "Cantonese",
    "ta": "Tamil",
    "mixed": "Mixed",
    "unknown": "Unknown",
}

# Anything a provider might plausibly return, mapped onto our vocabulary.
LANGUAGE_ALIASES: dict[str, str] = {
    "english": "en",
    "en-us": "en",
    "en-gb": "en",
    "malaysian english": "en-MY",
    "manglish": "en-MY",
    "en-my": "en-MY",
    "malay": "ms",
    "bahasa": "ms",
    "bahasa malaysia": "ms",
    "bahasa melayu": "ms",
    "ms-my": "ms",
    "may": "ms",
    "mandarin": "zh",
    "chinese": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "cmn": "zh",
    "cantonese": "yue",
    "zh-hk": "yue",
    "zh-yue": "yue",
    "yue-hant": "yue",
    "tamil": "ta",
    "ta-my": "ta",
    "code-switching": "mixed",
    "multilingual": "mixed",
    "": "unknown",
}

# Languages that need no English translation.
ENGLISH_LANGUAGES = frozenset({"en", "en-MY"})


def normalize_language(raw: str | None) -> str:
    """Map a free-form provider language label onto our vocabulary.

    Providers are inconsistent here — the same model may say "Malay", "ms",
    or "ms-MY" across segments of one meeting. Normalizing at the boundary
    keeps every downstream stage and the UI dealing with one vocabulary.
    """
    if raw is None:
        return "unknown"
    candidate = raw.strip()
    if not candidate:
        return "unknown"
    if candidate in LANGUAGE_NAMES:
        return candidate
    lowered = candidate.lower()
    if lowered in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[lowered]
    # Fall back on the primary subtag: "ms-Latn-MY" -> "ms".
    primary = lowered.split("-")[0]
    if primary in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[primary]
    if primary in LANGUAGE_NAMES:
        return primary
    return "unknown"


class Segment(BaseModel):
    """One contiguous stretch of speech by one speaker."""

    start: float = Field(ge=0, description="Start time in seconds from the top of the audio.")
    end: float = Field(ge=0, description="End time in seconds.")
    speaker: str = Field(description='Speaker label, e.g. "Speaker 1".')
    text: str = Field(description="What was said, in the original language(s).")
    language: str = Field(default="unknown", description="Dominant language of this segment.")
    translation: str | None = Field(
        default=None,
        description="English rendering. None when the segment is already English.",
    )
    confidence: float | None = Field(default=None, ge=0, le=1)

    @field_validator("language", mode="before")
    @classmethod
    def _normalize_language(cls, value: object) -> str:
        return normalize_language(value if isinstance(value, str) else None)

    @field_validator("text", "speaker", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def needs_translation(self) -> bool:
        return self.language not in ENGLISH_LANGUAGES and self.language != "unknown"

    @property
    def display_text(self) -> str:
        """Best available English text, falling back to the original."""
        return self.translation or self.text

    def shifted(self, offset: float) -> Segment:
        """Return a copy moved along the timeline — used when stitching chunks."""
        return self.model_copy(update={"start": self.start + offset, "end": self.end + offset})


class ActionItem(BaseModel):
    owner: str = Field(description='Who owns it; "Unassigned" when nobody was named.')
    task: str
    due: str | None = Field(default=None, description="Verbatim due date if one was stated.")


class MeetingSummary(BaseModel):
    overview: str
    topics: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)


class Transcript(BaseModel):
    source: str = Field(description="Original filename or path.")
    duration: float = Field(default=0.0, ge=0)
    segments: list[Segment] = Field(default_factory=list)
    provider: str = "unknown"
    model: str = "unknown"
    summary: MeetingSummary | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def speakers(self) -> list[str]:
        """Speakers in order of first appearance."""
        seen: dict[str, None] = {}
        for segment in self.segments:
            seen.setdefault(segment.speaker, None)
        return list(seen)

    @property
    def languages_detected(self) -> list[str]:
        seen: dict[str, None] = {}
        for segment in self.segments:
            seen.setdefault(segment.language, None)
        return list(seen)

    @property
    def is_code_switching(self) -> bool:
        """True when more than one language is actually present.

        This is the property that justifies the whole app, so it is worth
        surfacing in the UI rather than leaving implicit.
        """
        substantive = {lang for lang in self.languages_detected if lang != "unknown"}
        return len(substantive) > 1 or "mixed" in substantive

    def sorted_segments(self) -> list[Segment]:
        return sorted(self.segments, key=lambda s: (s.start, s.end))

    def speaking_time(self) -> dict[str, float]:
        """Seconds of speech per speaker — cheap, and useful in meeting minutes."""
        totals: dict[str, float] = {}
        for segment in self.segments:
            totals[segment.speaker] = totals.get(segment.speaker, 0.0) + segment.duration
        return dict(sorted(totals.items(), key=lambda kv: kv[1], reverse=True))
