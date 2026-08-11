"""Fallback per-segment language tagging, for providers that don't supply it.

This is the weaker path by design — the audio is already gone by the time this
runs, so a mid-sentence switch has to be inferred from text alone. It exists so
that a bare ASR provider still produces language tags, not because it is as good
as tagging during the audio pass.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from voicedecode.config import Settings
from voicedecode.llm import generate_structured
from voicedecode.models import Segment, normalize_language

SYSTEM_PROMPT = """\
You label the language of transcript segments from a Malaysian meeting.

For each segment you are given an id and its text. Return one label per id, \
exactly one of: "en-MY", "en", "ms", "zh", "yue", "ta", "mixed".

- "mixed" when two or more languages are interleaved within that one segment. \
This is common in Malaysian speech; use it rather than forcing a single winner.
- "en-MY" for English carrying Malaysian features ("lah", "lor", "can or not").
- Distinguish Mandarin ("zh") from Cantonese ("yue") by the characters used: \
Cantonese uses 係, 唔, 嘅, 咗, 喺, 啲; Mandarin uses 是, 不, 的, 了, 在, 些.

Return a label for every id you were given.
"""

# Characters that only appear in written Cantonese. Used to correct an obvious
# Mandarin mislabel without another API round trip.
_CANTONESE_MARKERS = re.compile(r"[係唔嘅咗喺啲嗰乜嘢冇睇諗嚟畀]")
_CJK = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[A-Za-z]")
# Malaysian English discourse particles, as whole words.
_MANGLISH = re.compile(
    r"\b(lah|lor|meh|mah|leh|kan|bah|aiyo|aiyah|walao|can or not)\b", re.IGNORECASE
)


class _Label(BaseModel):
    id: int
    language: str = Field(description="One of: en-MY, en, ms, zh, yue, ta, mixed.")


class _Labels(BaseModel):
    labels: list[_Label] = Field(default_factory=list)


def guess_language(text: str) -> str:
    """Cheap script-based guess. Used as a fallback and a sanity check.

    Deliberately conservative: it distinguishes scripts reliably but cannot tell
    Malay from English, so it returns "unknown" rather than guessing between them.
    """
    has_cjk = bool(_CJK.search(text))
    has_latin = bool(_LATIN.search(text))

    if has_cjk and has_latin:
        return "mixed"
    if has_cjk:
        return "yue" if _CANTONESE_MARKERS.search(text) else "zh"
    if has_latin and _MANGLISH.search(text):
        return "en-MY"
    return "unknown"


def refine_chinese_variant(segments: list[Segment]) -> list[Segment]:
    """Re-label Mandarin as Cantonese when the text is plainly Cantonese.

    Models default to Mandarin for Chinese text; written Cantonese markers are
    unambiguous enough to correct that locally rather than paying for another call.
    """
    refined: list[Segment] = []
    for segment in segments:
        if segment.language == "zh" and _CANTONESE_MARKERS.search(segment.text):
            refined.append(segment.model_copy(update={"language": "yue"}))
        else:
            refined.append(segment)
    return refined


def tag_languages(
    segments: list[Segment], settings: Settings, model: str | None = None
) -> list[Segment]:
    """Fill in language tags for segments that don't have one."""
    pending = [
        index for index, segment in enumerate(segments) if segment.language == "unknown"
    ]
    if not pending:
        return refine_chinese_variant(segments)

    listing = "\n".join(f"{index}: {segments[index].text}" for index in pending)
    raw = generate_structured(
        settings,
        schema=_Labels,
        system=SYSTEM_PROMPT,
        prompt=f"Label these segments:\n{listing}",
        model=model,
    )

    resolved = {label.id: normalize_language(label.language) for label in raw.labels}
    updated: list[Segment] = []
    for index, segment in enumerate(segments):
        language = resolved.get(index, segment.language)
        if language == "unknown":
            language = guess_language(segment.text)
        updated.append(
            segment.model_copy(update={"language": language})
            if language != segment.language
            else segment
        )
    return refine_chinese_variant(updated)
