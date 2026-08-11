"""Provider response parsing — where the bugs actually live.

Driven entirely from a canned fixture, so these run offline and deterministically.
The fixture deliberately contains the messy cases a real provider produces.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voicedecode.audio import NormalizedAudio
from voicedecode.config import Settings
from voicedecode.models import normalize_language
from voicedecode.providers.gemini import GeminiProvider
from voicedecode.stages.language import guess_language, refine_chinese_variant

FIXTURE = Path(__file__).parent / "fixtures" / "gemini_response.json"


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def audio() -> NormalizedAudio:
    return NormalizedAudio(
        path=Path("/nonexistent/meeting.mp3"),
        source="meeting.m4a",
        duration=47.0,
        size_bytes=1024,
        sha256="a" * 64,
    )


@pytest.fixture
def provider() -> GeminiProvider:
    # No API key needed: parse() never touches the network.
    return GeminiProvider(Settings(GEMINI_API_KEY="", VOICEDECODE_MODEL="test-model"))


def test_parses_all_usable_segments(provider, payload, audio):
    transcript = provider.parse(payload, audio)
    # Seven in the fixture, but one is whitespace-only and must be dropped.
    assert len(transcript.segments) == 6
    assert transcript.source == "meeting.m4a"
    assert transcript.provider == "gemini"
    assert transcript.model == "test-model"


def test_drops_whitespace_only_segments(provider, payload, audio):
    transcript = provider.parse(payload, audio)
    assert all(segment.text.strip() for segment in transcript.segments)


def test_normalizes_free_form_language_names(provider, payload, audio):
    transcript = provider.parse(payload, audio)
    # "Mandarin" -> zh, "MIXED" -> mixed, "en-my" -> en-MY.
    languages = [segment.language for segment in transcript.segments]
    assert "zh" in languages or "yue" in languages
    assert "mixed" in languages
    assert "en-MY" in languages
    # Nothing should survive as an unrecognized label.
    assert "Mandarin" not in languages
    assert "MIXED" not in languages


def test_reversed_timestamps_are_corrected(provider, payload, audio):
    transcript = provider.parse(payload, audio)
    # The fixture has one segment with end < start; a model slip shouldn't
    # invalidate the whole meeting.
    for segment in transcript.segments:
        assert segment.end >= segment.start


def test_empty_translation_becomes_none(provider, payload, audio):
    transcript = provider.parse(payload, audio)
    english = [s for s in transcript.segments if s.language == "en-MY"]
    assert english, "expected some already-English segments"
    assert all(segment.translation is None for segment in english)


def test_non_english_segments_keep_their_translation(provider, payload, audio):
    transcript = provider.parse(payload, audio)
    for segment in transcript.segments:
        if segment.needs_translation:
            assert segment.translation, f"{segment.language} segment lost its translation"


def test_duration_is_clamped_to_the_audio(provider, payload, audio):
    transcript = provider.parse(payload, audio)
    assert all(segment.end <= audio.duration for segment in transcript.segments)


def test_empty_response_is_an_error(provider, audio):
    from voicedecode.providers.base import ProviderError

    with pytest.raises(ProviderError, match="no usable segments"):
        provider.parse({"segments": []}, audio)


def test_malformed_segments_list_is_an_error(provider, audio):
    from voicedecode.providers.base import ProviderError

    with pytest.raises(ProviderError, match="not a list"):
        provider.parse({"segments": "nope"}, audio)


class TestLanguageNormalization:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Malay", "ms"),
            ("bahasa malaysia", "ms"),
            ("ms-MY", "ms"),
            ("Cantonese", "yue"),
            ("zh-HK", "yue"),
            ("Mandarin", "zh"),
            ("zh-CN", "zh"),
            ("Manglish", "en-MY"),
            ("en-MY", "en-MY"),
            ("English", "en"),
            ("ms-Latn-MY", "ms"),  # falls back to the primary subtag
            ("", "unknown"),
            (None, "unknown"),
            ("Klingon", "unknown"),
        ],
    )
    def test_maps_onto_our_vocabulary(self, raw, expected):
        assert normalize_language(raw) == expected


class TestCantoneseDetection:
    """Mandarin vs Cantonese is the distinction models most often get wrong."""

    def test_relabels_mislabelled_cantonese(self, provider, payload, audio):
        transcript = provider.parse(payload, audio)
        refined = refine_chinese_variant(transcript.segments)
        cantonese = [s for s in refined if "係啊" in s.text]
        assert cantonese, "fixture should contain a Cantonese segment"
        # The fixture labels it "zh", but 係/唔/嘅/睇 make it unambiguously Cantonese.
        assert cantonese[0].language == "yue"

    def test_leaves_real_mandarin_alone(self, provider, payload, audio):
        transcript = provider.parse(payload, audio)
        refined = refine_chinese_variant(transcript.segments)
        mandarin = [s for s in refined if "我觉得我们" in s.text]
        assert mandarin
        assert mandarin[0].language == "zh"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("係啊，我同意", "yue"),
            ("我觉得应该先看成本", "zh"),
            ("Can you hantar it lah", "en-MY"),
            ("我 think 应该 review", "mixed"),
            ("Please send the report", "unknown"),  # can't tell English from Malay
        ],
    )
    def test_script_based_guess(self, text, expected):
        assert guess_language(text) == expected
