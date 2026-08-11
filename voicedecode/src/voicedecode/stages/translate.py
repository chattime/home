"""Fallback English translation, for providers that don't supply it.

Batches every non-English segment into one call rather than one call per segment
— a meeting can have hundreds of segments, and per-segment calls would dominate
both latency and cost.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from voicedecode.config import Settings
from voicedecode.llm import generate_structured
from voicedecode.models import Segment

SYSTEM_PROMPT = """\
You translate meeting speech into natural English. The source is a Malaysian \
meeting, so segments may be in Bahasa Malaysia, Mandarin, Cantonese, Tamil, or a \
mixture of those with English.

For each segment id you are given, return a fluent English translation.

- Translate the whole segment, including any parts already in English.
- Preserve names, job titles, figures, and dates exactly.
- Render meaning, not word order. Malaysian discourse particles ("lah", "lor") \
carry tone rather than content — convey the tone naturally instead of \
transliterating them.
- Do not add commentary, notes, or bracketed explanations.

Return a translation for every id you were given.
"""

# Batch size for one request. Large enough that most meetings are a single call,
# small enough to stay well inside output limits.
BATCH_SIZE = 60


class _Translation(BaseModel):
    id: int
    english: str


class _Translations(BaseModel):
    translations: list[_Translation] = Field(default_factory=list)


def translate_segments(
    segments: list[Segment], settings: Settings, model: str | None = None
) -> list[Segment]:
    """Attach English translations to segments that need one and lack one."""
    pending = [
        index
        for index, segment in enumerate(segments)
        if segment.needs_translation and not segment.translation
    ]
    if not pending:
        return segments

    resolved: dict[int, str] = {}
    for offset in range(0, len(pending), BATCH_SIZE):
        batch = pending[offset : offset + BATCH_SIZE]
        listing = "\n".join(
            f"{index} ({segments[index].language}): {segments[index].text}" for index in batch
        )
        raw = generate_structured(
            settings,
            schema=_Translations,
            system=SYSTEM_PROMPT,
            prompt=f"Translate these segments into English:\n{listing}",
            model=model,
            temperature=0.1,
        )
        for item in raw.translations:
            english = item.english.strip()
            if english:
                resolved[item.id] = english

    return [
        segment.model_copy(update={"translation": resolved[index]})
        if index in resolved
        else segment
        for index, segment in enumerate(segments)
    ]
