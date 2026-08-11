"""Markdown transcript — the primary human-readable output."""

from __future__ import annotations

from voicedecode.models import (
    LANGUAGE_NAMES,
    MeetingSummary,
    Segment,
    Transcript,
)


def format_timestamp(seconds: float) -> str:
    """Seconds -> H:MM:SS (or M:SS under an hour)."""
    seconds = max(0.0, seconds)
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _language_label(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code)


def _render_segment(segment: Segment) -> list[str]:
    stamp = format_timestamp(segment.start)
    header = f"**[{stamp}] {segment.speaker}** · _{_language_label(segment.language)}_"
    lines = [header, "", segment.text]
    # Only show a translation when there is one to show. A duplicated line for
    # an already-English segment is noise.
    if segment.translation and segment.translation.strip() != segment.text.strip():
        lines += ["", f"> **EN:** {segment.translation}"]
    lines.append("")
    return lines


def _render_summary(summary: MeetingSummary) -> list[str]:
    lines = ["## Summary", "", summary.overview, ""]

    if summary.topics:
        lines += ["### Topics", ""]
        lines += [f"- {topic}" for topic in summary.topics]
        lines.append("")

    if summary.decisions:
        lines += ["### Decisions", ""]
        lines += [f"- {decision}" for decision in summary.decisions]
        lines.append("")

    if summary.action_items:
        lines += ["### Action items", "", "| Owner | Task | Due |", "| --- | --- | --- |"]
        for item in summary.action_items:
            due = item.due or "—"
            task = item.task.replace("|", "\\|")
            lines.append(f"| {item.owner} | {task} | {due} |")
        lines.append("")

    return lines


def render_markdown(transcript: Transcript) -> str:
    lines = [f"# Meeting transcript — {transcript.source}", ""]

    # Metadata block. Worth stating the languages found and flagging
    # code-switching explicitly, since that is the thing this tool exists for.
    languages = ", ".join(_language_label(code) for code in transcript.languages_detected)
    lines += [
        f"- **Duration:** {format_timestamp(transcript.duration)}",
        f"- **Speakers:** {len(transcript.speakers)} ({', '.join(transcript.speakers)})",
        f"- **Languages:** {languages or 'none detected'}",
    ]
    if transcript.is_code_switching:
        lines.append("- **Code-switching:** yes — multiple languages in this meeting")
    lines += [f"- **Transcribed by:** {transcript.provider} / {transcript.model}", ""]

    speaking_time = transcript.speaking_time()
    if len(speaking_time) > 1:
        lines += ["### Speaking time", ""]
        lines += [
            f"- {speaker}: {format_timestamp(secs)}" for speaker, secs in speaking_time.items()
        ]
        lines.append("")

    if transcript.summary is not None:
        lines += _render_summary(transcript.summary)

    lines += ["## Transcript", ""]
    for segment in transcript.sorted_segments():
        lines += _render_segment(segment)

    return "\n".join(lines).rstrip() + "\n"


def demo_transcript() -> Transcript:
    """A hand-written transcript used to exercise the renderers offline.

    The content is deliberately the hard case: a mid-sentence English/Malay
    switch, a Mandarin turn, and a Cantonese turn in one short meeting.
    """
    return Transcript(
        source="demo_meeting.m4a",
        duration=47.0,
        provider="demo",
        model="none",
        segments=[
            Segment(
                start=0.0,
                end=6.4,
                speaker="Speaker 1",
                text="Okay everyone, let's start. Boleh kita mula dengan the Q3 numbers?",
                language="mixed",
                translation="Okay everyone, let's start. Can we begin with the Q3 numbers?",
            ),
            Segment(
                start=6.4,
                end=14.2,
                speaker="Speaker 2",
                text="Sure. Revenue is up eleven percent, but the margin is a bit tight lah.",
                language="en-MY",
            ),
            Segment(
                start=14.2,
                end=22.8,
                speaker="Speaker 3",
                text="我觉得我们应该先看成本，然后再决定价格。",
                language="zh",
                translation=(
                    "I think we should look at costs first, then decide on pricing."
                ),
            ),
            Segment(
                start=22.8,
                end=31.5,
                speaker="Speaker 2",
                text="係啊，我同意。不過我需要多啲時間睇個報告。",
                language="yue",
                translation="Yes, I agree. But I need more time to review the report.",
            ),
            Segment(
                start=31.5,
                end=40.0,
                speaker="Speaker 1",
                text="Fine. Ahmad, boleh hantar the cost breakdown by Friday?",
                language="mixed",
                translation="Fine. Ahmad, can you send the cost breakdown by Friday?",
            ),
            Segment(
                start=40.0,
                end=47.0,
                speaker="Speaker 2",
                text="No problem, I'll send it Thursday night.",
                language="en-MY",
            ),
        ],
        summary=MeetingSummary(
            overview=(
                "The team reviewed Q3 results. Revenue rose 11% but margins are tight, "
                "so the group agreed to analyse costs before revisiting pricing."
            ),
            topics=["Q3 revenue and margin", "Cost analysis before pricing"],
            decisions=["Review the cost breakdown before making any pricing decision."],
            action_items=[
                {"owner": "Ahmad", "task": "Send the Q3 cost breakdown", "due": "Friday"},
            ],
        ),
    )


def demo() -> str:
    """Render the demo transcript. Entry point for the offline smoke check."""
    return render_markdown(demo_transcript())
