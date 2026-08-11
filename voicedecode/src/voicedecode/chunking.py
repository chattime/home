"""Splitting long meetings and stitching the pieces back together.

Two problems have to be solved, and the second is the one that quietly corrupts
output if ignored:

1. Where to cut. Cutting on a fixed clock lands mid-word and both sides get
   mistranscribed, so cuts are moved to the nearest detected silence.

2. Who is who. Speaker labels are per-request — chunk 2's "Speaker 1" is not
   necessarily chunk 1's "Speaker 1". Left unhandled, a three-person meeting
   split into four chunks reports a dozen speakers. Chunks therefore overlap,
   and the repeated speech in the overlap is used to map each chunk's labels
   onto a canonical set.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from voicedecode.audio import NormalizedAudio, detect_silences
from voicedecode.models import Segment

DEFAULT_TARGET_SECONDS = 900.0  # 15 minutes
DEFAULT_OVERLAP_SECONDS = 20.0
# How far from the ideal cut point we'll go to find a silence.
SILENCE_SEARCH_WINDOW = 90.0
# Text similarity above which two segments are considered the same speech.
MATCH_THRESHOLD = 0.6

_NORMALIZE_RE = re.compile(r"[^\w一-鿿]+")


@dataclass(frozen=True)
class ChunkSpec:
    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def _silence_midpoints(audio: NormalizedAudio) -> list[float]:
    try:
        return [(start + end) / 2 for start, end in detect_silences(audio)]
    except Exception:
        # Silence detection is an optimisation; if it fails, fixed cuts still work.
        return []


def plan_chunks(
    audio: NormalizedAudio,
    *,
    target_seconds: float = DEFAULT_TARGET_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
) -> list[ChunkSpec]:
    """Decide where to cut. A single chunk is returned when no split is needed."""
    duration = audio.duration
    if duration <= target_seconds:
        return [ChunkSpec(index=0, start=0.0, end=duration)]

    candidates = _silence_midpoints(audio)
    chunks: list[ChunkSpec] = []
    start = 0.0
    index = 0

    while start < duration:
        ideal_end = start + target_seconds
        if ideal_end >= duration - overlap_seconds:
            chunks.append(ChunkSpec(index=index, start=start, end=duration))
            break

        end = ideal_end
        nearby = [
            point
            for point in candidates
            if abs(point - ideal_end) <= SILENCE_SEARCH_WINDOW and point > start + overlap_seconds
        ]
        if nearby:
            end = min(nearby, key=lambda point: abs(point - ideal_end))

        chunks.append(ChunkSpec(index=index, start=start, end=end))
        start = max(start + 1.0, end - overlap_seconds)
        index += 1

    return chunks


def _normalize_text(text: str) -> str:
    return _NORMALIZE_RE.sub("", text.lower())


def _similarity(left: str, right: str) -> float:
    a, b = _normalize_text(left), _normalize_text(right)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _map_speakers(
    previous: list[Segment], current: list[Segment], overlap_start: float
) -> dict[str, str]:
    """Map the current chunk's speaker labels onto the previous chunk's.

    Works by matching repeated speech in the overlap region and letting the
    matches vote. Votes rather than first-match because a single mistranscribed
    segment shouldn't decide a speaker's identity for the rest of the meeting.
    """
    tail = [segment for segment in previous if segment.end >= overlap_start]
    head = [segment for segment in current if segment.start <= overlap_start + 60.0]
    if not tail or not head:
        return {}

    votes: dict[str, dict[str, int]] = {}
    for segment in head:
        best_score = 0.0
        best_label: str | None = None
        for candidate in tail:
            score = _similarity(segment.text, candidate.text)
            if score > best_score:
                best_score, best_label = score, candidate.speaker
        if best_label is not None and best_score >= MATCH_THRESHOLD:
            votes.setdefault(segment.speaker, {})
            votes[segment.speaker][best_label] = votes[segment.speaker].get(best_label, 0) + 1

    return {
        source: max(counts.items(), key=lambda kv: kv[1])[0] for source, counts in votes.items()
    }


def _is_duplicate(segment: Segment, existing: list[Segment]) -> bool:
    """True when this segment is the overlap re-transcription of one we already have."""
    for candidate in existing:
        if abs(candidate.start - segment.start) > 15.0:
            continue
        if _similarity(candidate.text, segment.text) >= MATCH_THRESHOLD:
            return True
    return False


def stitch(results: list[tuple[ChunkSpec, list[Segment]]]) -> list[Segment]:
    """Merge per-chunk segments into one timeline with consistent speakers.

    Each chunk's segments are expected in chunk-local time; they are shifted onto
    the meeting timeline here.
    """
    if not results:
        return []

    merged: list[Segment] = []
    # Cumulative mapping from each chunk's labels to canonical ones.
    canonical_of: dict[str, str] = {}
    next_speaker_number = 1

    for position, (spec, segments) in enumerate(results):
        shifted = [segment.shifted(spec.start) for segment in segments]

        if position == 0:
            merged.extend(shifted)
            for segment in shifted:
                canonical_of.setdefault(segment.speaker, segment.speaker)
            next_speaker_number = len(canonical_of) + 1
            continue

        mapping = _map_speakers(merged, shifted, overlap_start=spec.start)

        relabelled: list[Segment] = []
        for segment in shifted:
            label = mapping.get(segment.speaker)
            if label is None:
                # A voice first heard in this chunk, or one the overlap couldn't
                # match. Give it a fresh canonical label rather than silently
                # folding it into an existing speaker.
                key = f"{spec.index}:{segment.speaker}"
                if key not in canonical_of:
                    canonical_of[key] = f"Speaker {next_speaker_number}"
                    next_speaker_number += 1
                label = canonical_of[key]
            relabelled.append(
                segment.model_copy(update={"speaker": label})
                if label != segment.speaker
                else segment
            )

        for segment in relabelled:
            if not _is_duplicate(segment, merged):
                merged.append(segment)

    merged.sort(key=lambda segment: (segment.start, segment.end))
    return merged
