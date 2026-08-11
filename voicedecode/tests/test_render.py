"""Renderer output and the JSON round trip."""

from __future__ import annotations

import json

import pytest

from voicedecode.render import render
from voicedecode.render.json_out import load_json, render_json
from voicedecode.render.markdown import demo_transcript, format_timestamp, render_markdown
from voicedecode.render.subtitles import render_srt, render_vtt


@pytest.fixture
def transcript():
    return demo_transcript()


class TestMarkdown:
    def test_includes_speakers_and_languages(self, transcript):
        out = render_markdown(transcript)
        assert "Speaker 1" in out
        assert "Cantonese" in out
        assert "Bahasa Malaysia" in out or "Mixed" in out

    def test_flags_code_switching(self, transcript):
        assert "**Code-switching:** yes" in render_markdown(transcript)

    def test_shows_translation_for_non_english(self, transcript):
        out = render_markdown(transcript)
        assert "I think we should look at costs first" in out
        assert "> **EN:**" in out

    def test_does_not_duplicate_english_segments(self, transcript):
        """An already-English segment should not get an identical EN: line."""
        out = render_markdown(transcript)
        line = "Sure. Revenue is up eleven percent, but the margin is a bit tight lah."
        assert out.count(line) == 1

    def test_renders_the_summary(self, transcript):
        out = render_markdown(transcript)
        assert "## Summary" in out
        assert "### Action items" in out
        assert "Ahmad" in out

    def test_escapes_pipes_in_action_items(self):
        """A pipe in a task would otherwise break the Markdown table."""
        from voicedecode.models import ActionItem, MeetingSummary, Transcript

        t = Transcript(
            source="x.mp3",
            summary=MeetingSummary(
                overview="o",
                action_items=[ActionItem(owner="A", task="run a | b pipeline")],
            ),
        )
        assert r"a \| b" in render_markdown(t)


class TestTimestamps:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(0, "0:00"), (5, "0:05"), (65, "1:05"), (600, "10:00"), (3661, "1:01:01"), (-5, "0:00")],
    )
    def test_formatting(self, seconds, expected):
        assert format_timestamp(seconds) == expected


class TestJson:
    def test_round_trip_preserves_segments(self, transcript):
        restored = load_json(render_json(transcript))
        assert len(restored.segments) == len(transcript.segments)
        assert [s.text for s in restored.segments] == [s.text for s in transcript.segments]
        assert [s.language for s in restored.segments] == [
            s.language for s in transcript.segments
        ]

    def test_round_trip_preserves_the_summary(self, transcript):
        restored = load_json(render_json(transcript))
        assert restored.summary is not None
        assert restored.summary.action_items[0].owner == "Ahmad"

    def test_includes_derived_fields(self, transcript):
        payload = json.loads(render_json(transcript))
        # Derived properties aren't model fields, so they must be added explicitly.
        assert payload["speakers"] == transcript.speakers
        assert payload["is_code_switching"] is True
        assert "speaking_time" in payload

    def test_is_valid_utf8_json_with_cjk(self, transcript):
        payload = json.loads(render_json(transcript))
        joined = " ".join(s["text"] for s in payload["segments"])
        assert "我觉得" in joined  # not escaped into \uXXXX


class TestSubtitles:
    def test_srt_structure(self, transcript):
        out = render_srt(transcript)
        assert out.startswith("1\n")
        assert "00:00:00,000 --> 00:00:06,400" in out
        assert "Speaker 1:" in out

    def test_vtt_has_a_header(self, transcript):
        assert render_vtt(transcript).startswith("WEBVTT")

    def test_translated_captions_include_both_lines(self, transcript):
        out = render_srt(transcript, translated=True)
        assert "我觉得我们应该先看成本，然后再决定价格。" in out
        assert "I think we should look at costs first" in out

    def test_untranslated_captions_omit_english(self, transcript):
        out = render_srt(transcript, translated=False)
        assert "I think we should look at costs first" not in out


class TestDispatch:
    @pytest.mark.parametrize("fmt", ["md", "markdown", "json", "srt", "vtt", "MD", ".md"])
    def test_known_formats(self, transcript, fmt):
        assert render(transcript, fmt)

    def test_unknown_format_lists_the_valid_ones(self, transcript):
        with pytest.raises(ValueError, match="Known formats"):
            render(transcript, "pdf")
