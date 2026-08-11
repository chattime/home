"""Meeting summary: overview, topics, decisions, action items."""

from __future__ import annotations

from pydantic import BaseModel, Field

from voicedecode.config import Settings
from voicedecode.llm import generate_structured
from voicedecode.models import ActionItem, MeetingSummary, Transcript

SYSTEM_PROMPT = """\
You write meeting minutes from a transcript of a Malaysian meeting. The transcript \
is multilingual — segments may be in Malaysian English, Bahasa Malaysia, Mandarin, \
or Cantonese, with English translations supplied where needed.

Write the minutes in English, but base them on the full meaning of every segment, \
whichever language it was spoken in. Do not ignore a point because it was not made \
in English.

Rules:
- `overview`: 2-4 sentences on what the meeting was actually about and where it landed.
- `topics`: the substantive subjects discussed. Short noun phrases.
- `decisions`: only things the group actually settled. If nothing was decided, \
return an empty list rather than inventing a decision.
- `action_items`: concrete commitments. Set `owner` to the person named in the \
transcript; use the speaker label only if no name was given, and "Unassigned" if \
nobody was identified. Put the due date in `due` verbatim as stated ("Friday", \
"end of month") or leave it empty if none was mentioned.

Report only what the transcript supports. Do not speculate about intent or add \
recommendations of your own.
"""


class _RawActionItem(BaseModel):
    owner: str = Field(description="Person responsible, or 'Unassigned'.")
    task: str = Field(description="What they committed to do.")
    due: str = Field(default="", description="Due date verbatim, or empty.")


class _RawSummary(BaseModel):
    overview: str
    topics: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[_RawActionItem] = Field(default_factory=list)


def _format_transcript(transcript: Transcript) -> str:
    """Render the transcript as prompt input.

    Both the original and the translation go in: the original carries names and
    terms the translation may smooth over, and the translation makes the meaning
    unambiguous.
    """
    lines: list[str] = []
    for segment in transcript.sorted_segments():
        stamp = f"[{int(segment.start // 60):02d}:{int(segment.start % 60):02d}]"
        lines.append(f"{stamp} {segment.speaker} ({segment.language}): {segment.text}")
        if segment.translation and segment.translation.strip() != segment.text.strip():
            lines.append(f"    EN: {segment.translation}")
    return "\n".join(lines)


def summarize(
    transcript: Transcript, settings: Settings, model: str | None = None
) -> MeetingSummary:
    if not transcript.segments:
        return MeetingSummary(overview="The recording contained no speech.")

    speakers = ", ".join(transcript.speakers)
    prompt = (
        f"Meeting recording: {transcript.source}\n"
        f"Speakers: {speakers}\n"
        f"Languages present: {', '.join(transcript.languages_detected)}\n\n"
        f"Transcript:\n{_format_transcript(transcript)}\n\n"
        "Produce the minutes."
    )

    raw = generate_structured(
        settings,
        schema=_RawSummary,
        system=SYSTEM_PROMPT,
        prompt=prompt,
        model=model,
        temperature=0.2,
    )

    return MeetingSummary(
        overview=raw.overview.strip(),
        topics=[topic.strip() for topic in raw.topics if topic.strip()],
        decisions=[decision.strip() for decision in raw.decisions if decision.strip()],
        action_items=[
            ActionItem(
                owner=item.owner.strip() or "Unassigned",
                task=item.task.strip(),
                due=item.due.strip() or None,
            )
            for item in raw.action_items
            if item.task.strip()
        ],
    )
