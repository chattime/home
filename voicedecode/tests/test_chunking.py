"""Chunk stitching — the boundary case that silently corrupts long meetings.

If speaker identity isn't reconciled across chunks, a three-person meeting split
into four parts reports a dozen speakers. These tests pin that behaviour.
"""

from __future__ import annotations

from voicedecode.chunking import ChunkSpec, stitch
from voicedecode.models import Segment


def seg(start: float, end: float, speaker: str, text: str) -> Segment:
    return Segment(start=start, end=end, speaker=speaker, text=text, language="en")


def test_single_chunk_passes_through():
    segments = [seg(0, 5, "Speaker 1", "hello there"), seg(5, 9, "Speaker 2", "hi back")]
    merged = stitch([(ChunkSpec(0, 0.0, 9.0), segments)])
    assert [s.text for s in merged] == ["hello there", "hi back"]
    assert [s.speaker for s in merged] == ["Speaker 1", "Speaker 2"]


def test_shifts_later_chunks_onto_the_meeting_timeline():
    """Chunk-local times must become absolute times."""
    first = [seg(0, 10, "Speaker 1", "opening remarks")]
    # Chunk two starts at 100s; its local 0-5 is really 100-105.
    second = [seg(0, 5, "Speaker 1", "closing remarks")]
    merged = stitch(
        [(ChunkSpec(0, 0.0, 110.0), first), (ChunkSpec(1, 100.0, 200.0), second)]
    )
    closing = [s for s in merged if s.text == "closing remarks"][0]
    assert closing.start == 100.0
    assert closing.end == 105.0


def test_reconciles_speaker_labels_across_a_boundary():
    """The core case: chunk 2 numbers the same voices differently.

    In the overlap both chunks transcribe the same speech, so the repeated text
    identifies which label maps to which.
    """
    first = [
        seg(0, 20, "Speaker 1", "let us review the quarterly budget numbers"),
        seg(20, 40, "Speaker 2", "revenue is up but margins are tight"),
        # Overlap region (80-100s in absolute time).
        seg(80, 90, "Speaker 1", "so what should we do about pricing"),
        seg(90, 100, "Speaker 2", "i think we need more cost data first"),
    ]
    # Chunk 2 starts at 80s and re-transcribes the overlap with swapped labels.
    second = [
        seg(0, 10, "Speaker 2", "so what should we do about pricing"),
        seg(10, 20, "Speaker 1", "i think we need more cost data first"),
        seg(20, 30, "Speaker 2", "let us decide by friday then"),
    ]
    merged = stitch(
        [(ChunkSpec(0, 0.0, 100.0), first), (ChunkSpec(1, 80.0, 110.0), second)]
    )

    # Three real speakers were never present — only two.
    assert len({s.speaker for s in merged}) == 2, (
        f"expected 2 speakers, got {sorted({s.speaker for s in merged})}"
    )
    # "let us decide by friday then" was Speaker 2 in chunk 2, which the overlap
    # shows corresponds to chunk 1's Speaker 1.
    closing = [s for s in merged if "friday" in s.text][0]
    assert closing.speaker == "Speaker 1"


def test_removes_duplicated_overlap_speech():
    """Overlapping audio is transcribed twice; the transcript must not repeat it."""
    first = [
        seg(0, 20, "Speaker 1", "opening statement about the agenda"),
        seg(80, 95, "Speaker 1", "the overlap section repeated verbatim here"),
    ]
    second = [
        seg(0, 15, "Speaker 1", "the overlap section repeated verbatim here"),
        seg(15, 25, "Speaker 1", "brand new content after the overlap"),
    ]
    merged = stitch(
        [(ChunkSpec(0, 0.0, 95.0), first), (ChunkSpec(1, 80.0, 105.0), second)]
    )
    overlap_count = sum(1 for s in merged if "overlap section repeated" in s.text)
    assert overlap_count == 1, "overlap speech should appear exactly once"
    assert any("brand new content" in s.text for s in merged)


def test_new_voice_in_a_later_chunk_gets_its_own_label():
    """Someone who joins late must not be folded into an existing speaker."""
    first = [seg(0, 20, "Speaker 1", "only one person is talking so far")]
    second = [
        seg(0, 10, "Speaker 1", "only one person is talking so far"),
        seg(10, 20, "Speaker 2", "a completely different person joining late"),
    ]
    merged = stitch(
        [(ChunkSpec(0, 0.0, 20.0), first), (ChunkSpec(1, 0.0, 40.0), second)]
    )
    assert len({s.speaker for s in merged}) == 2


def test_output_is_ordered_by_time():
    first = [seg(50, 60, "Speaker 1", "later in the first chunk")]
    second = [seg(0, 10, "Speaker 1", "start of the second chunk")]
    merged = stitch([(ChunkSpec(0, 0.0, 60.0), first), (ChunkSpec(1, 55.0, 70.0), second)])
    starts = [s.start for s in merged]
    assert starts == sorted(starts)


def test_empty_input_is_safe():
    assert stitch([]) == []
