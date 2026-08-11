"""SRT and WebVTT output, for playing the recording back with captions."""

from __future__ import annotations

from voicedecode.models import Segment, Transcript


def _clock(seconds: float, *, millis_separator: str) -> str:
    seconds = max(0.0, seconds)
    total_ms = round(seconds * 1000)
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{millis_separator}{millis:03d}"


def _caption_text(segment: Segment, *, translated: bool) -> str:
    """Caption body: speaker prefix, then the text.

    With translated=True a non-English segment shows the English line under the
    original, so a viewer who doesn't speak it can still follow along.
    """
    body = segment.text
    if translated and segment.translation and segment.translation.strip() != segment.text.strip():
        body = f"{segment.text}\n{segment.translation}"
    return f"{segment.speaker}: {body}"


def render_srt(transcript: Transcript, *, translated: bool = True) -> str:
    blocks: list[str] = []
    for index, segment in enumerate(transcript.sorted_segments(), start=1):
        start = _clock(segment.start, millis_separator=",")
        end = _clock(segment.end, millis_separator=",")
        blocks.append(
            f"{index}\n{start} --> {end}\n{_caption_text(segment, translated=translated)}\n"
        )
    return "\n".join(blocks)


def render_vtt(transcript: Transcript, *, translated: bool = True) -> str:
    blocks = ["WEBVTT", ""]
    for segment in transcript.sorted_segments():
        start = _clock(segment.start, millis_separator=".")
        end = _clock(segment.end, millis_separator=".")
        blocks.append(f"{start} --> {end}")
        blocks.append(_caption_text(segment, translated=translated))
        blocks.append("")
    return "\n".join(blocks)
