"""Gemini provider — audio-native transcription in a single pass.

This is the primary path. Gemini accepts the audio directly, so transcription,
speaker labelling, per-segment language tagging, and English translation all
happen in one call, while the model still has access to the audio.

That co-location is the whole point. Deciding that "hantar" is Malay inside an
otherwise-English clause needs both the acoustics and language competence at the
same time. A Whisper-family model commits to one language per ~30s window and
structurally cannot label a mid-sentence switch; a text-only language-ID pass
runs after the audio is gone. Doing it here is what makes Manglish work.
"""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel, Field

from voicedecode.audio import NormalizedAudio
from voicedecode.config import Settings
from voicedecode.models import Segment, Transcript
from voicedecode.providers.base import Capabilities, ProviderError

# Bump when the prompt or schema changes, so cached responses from an older
# prompt are not silently reused.
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """\
You are a transcriptionist for meetings recorded in Malaysia. Speakers routinely \
move between Malaysian English, Bahasa Malaysia, Mandarin, and Cantonese — often \
inside a single sentence. Transcribe what was actually said.

Rules:

1. VERBATIM, IN THE ORIGINAL LANGUAGE. Write each language in its own script: \
Latin for English and Malay, Chinese characters for Mandarin and Cantonese. Never \
translate inside the `text` field and never romanise Chinese into pinyin.

2. KEEP MALAYSIAN SPEECH AS SPOKEN. Discourse particles carry real meaning — \
retain "lah", "lor", "meh", "kan", "ah", "one", "already", "can or not". Do not \
correct Malaysian English into standard British or American English.

3. SPEAKERS. Label them "Speaker 1", "Speaker 2", ... in order of first speaking, \
and use the same label for the same voice throughout. If a speaker states their \
own name, still use the numbered label — names go in the transcript text.

4. LANGUAGE TAG per segment, exactly one of:
   - "en-MY"  Malaysian English (including Manglish particles)
   - "en"     Standard English with no Malaysian features
   - "ms"     Bahasa Malaysia
   - "zh"     Mandarin
   - "yue"    Cantonese
   - "ta"     Tamil
   - "mixed"  Two or more languages interleaved WITHIN this one segment
   Use "mixed" whenever the segment genuinely switches language mid-utterance — \
that is the normal case here, not an edge case. Do not force a single winner.

5. MANDARIN vs CANTONESE is a distinction you must actually make; do not default \
to Mandarin. Cantonese is marked by 係, 唔, 嘅, 咗, 喺, 啲, 嗰, 乜, 邊, and by \
sentence-final 呀/嘅/喎/囉. Mandarin uses 是, 不, 的, 了, 在, 些, 那, 什麼, 哪. \
Judge by the audio, and write Cantonese in the characters actually used.

6. TRANSLATION. For every segment whose language is not "en" or "en-MY", give a \
natural English translation in `translation`. For a "mixed" segment, translate the \
whole segment into fluent English. Leave `translation` empty ONLY for segments \
that are already entirely English.

7. TIMESTAMPS in seconds from the start of the audio. Split on speaker change and \
on natural pauses. Aim for segments of a few seconds up to about thirty; never \
emit one giant segment for the whole recording.

Transcribe the entire recording through to the end. Do not summarise, skip, or \
abridge any part of it.
"""


class RawSegment(BaseModel):
    """Wire format. Deliberately separate from `Segment`.

    The schema sent to the model should be as plain as possible — no validators,
    no aliases, no computed fields — so the model isn't fighting our internal
    representation. Normalization happens on the way in.
    """

    start_seconds: float = Field(description="Start time in seconds from the start of the audio.")
    end_seconds: float = Field(description="End time in seconds.")
    speaker: str = Field(description='Speaker label such as "Speaker 1".')
    text: str = Field(description="Verbatim speech in its original language and script.")
    language: str = Field(description="One of: en-MY, en, ms, zh, yue, ta, mixed.")
    translation: str = Field(
        default="",
        description="Natural English translation. Empty only if already entirely English.",
    )


class RawTranscript(BaseModel):
    segments: list[RawSegment]


class GeminiProvider:
    """Audio-native ASR + diarization + language tagging + translation."""

    name = "gemini"
    capabilities = Capabilities(
        diarization=True,
        language_tags=True,
        translation=True,
        timestamps=True,
    )

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.settings = settings
        self.model = model or settings.model
        self._client: Any | None = None

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:  # pragma: no cover
                raise ProviderError(
                    "google-genai is not installed. Run `uv sync`."
                ) from exc
            self._client = genai.Client(api_key=self.settings.require_api_key())
        return self._client

    def list_models(self) -> list[str]:
        """Model names this API key can actually reach.

        Worth exposing: which Gemini models an account can see varies, so
        guessing an ID produces a confusing 404 rather than a useful message.
        """
        client = self._get_client()
        names: list[str] = []
        for entry in client.models.list():
            name = getattr(entry, "name", "") or ""
            actions = getattr(entry, "supported_actions", None)
            if actions and "generateContent" not in actions:
                continue
            names.append(name.removeprefix("models/"))
        return sorted(names)

    # --- request construction -------------------------------------------------

    def _audio_part(self, audio: NormalizedAudio) -> Any:
        """Inline bytes for small files, Files API for large ones."""
        from google.genai import types

        if audio.size_bytes <= self.settings.inline_upload_limit_bytes:
            return types.Part.from_bytes(data=audio.read_bytes(), mime_type=audio.mime_type)
        return self._upload_and_wait(audio)

    def _upload_and_wait(self, audio: NormalizedAudio, timeout: float = 300.0) -> Any:
        """Upload via the Files API and wait for it to finish processing.

        Audio uploads land in PROCESSING and are unusable until ACTIVE; sending
        one too early fails with an opaque error, so poll rather than assume.
        """
        client = self._get_client()
        handle = client.files.upload(file=str(audio.path))
        deadline = time.monotonic() + timeout
        while getattr(handle.state, "name", str(handle.state)) == "PROCESSING":
            if time.monotonic() > deadline:
                raise ProviderError(
                    f"Gemini was still processing the upload after {timeout:.0f}s. "
                    "Try a shorter recording."
                )
            time.sleep(2.0)
            handle = client.files.get(name=handle.name)

        state = getattr(handle.state, "name", str(handle.state))
        if state == "FAILED":
            raise ProviderError(f"Gemini rejected the uploaded audio ({audio.source}).")
        return handle

    def _call(self, audio: NormalizedAudio) -> dict[str, Any]:
        from google.genai import types

        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=[
                    self._audio_part(audio),
                    "Transcribe this meeting recording following your instructions exactly.",
                ],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=RawTranscript,
                    # Low temperature: this is a transcription task, and
                    # invention is the failure mode we care most about.
                    temperature=0.0,
                ),
            )
        except Exception as exc:
            raise ProviderError(self._explain(exc)) from exc

        return self._extract_payload(response)

    def _extract_payload(self, response: Any) -> dict[str, Any]:
        """Get a plain dict out of the response.

        Prefer the SDK's parsed object, but fall back to parsing the raw text —
        `.parsed` is not populated in every SDK version.
        """
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, RawTranscript):
            return parsed.model_dump()
        if isinstance(parsed, dict) and parsed.get("segments") is not None:
            return parsed

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            feedback = getattr(response, "prompt_feedback", None)
            raise ProviderError(
                "Gemini returned no content"
                + (f" (prompt_feedback: {feedback})" if feedback else "")
                + ". The audio may have been rejected or contain no speech."
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"Gemini returned text that is not valid JSON: {text[:200]}"
            ) from exc
        if not isinstance(payload, dict):
            raise ProviderError(
                f"Expected a JSON object from Gemini, got {type(payload).__name__}."
            )
        return payload

    @staticmethod
    def _explain(exc: Exception) -> str:
        """Turn common API failures into something actionable."""
        message = str(exc)
        lowered = message.lower()
        if "api key" in lowered or "api_key" in lowered or "unauthenticated" in lowered:
            return (
                "Gemini rejected the API key. Check GEMINI_API_KEY in .env "
                "(get one at https://aistudio.google.com/apikey)."
            )
        if "not found" in lowered or "404" in message:
            return (
                f"Gemini has no model matching this configuration ({message}). "
                "Run `voicedecode models` to see what your key can access, then set "
                "VOICEDECODE_MODEL in .env."
            )
        if "quota" in lowered or "429" in message or "resource_exhausted" in lowered:
            return f"Gemini rate limit or quota exceeded: {message}"
        return f"Gemini request failed: {message}"

    # --- public API -----------------------------------------------------------

    def parse(self, payload: dict[str, Any], audio: NormalizedAudio) -> Transcript:
        """Turn a raw response into a Transcript.

        Kept public and free of network calls so the offline tests can drive it
        with a canned fixture — the parsing rules are where the bugs live.
        """
        raw_segments = payload.get("segments") or []
        if not isinstance(raw_segments, list):
            raise ProviderError("Gemini response 'segments' was not a list.")

        segments: list[Segment] = []
        for raw in raw_segments:
            if not isinstance(raw, dict):
                continue
            text = (raw.get("text") or "").strip()
            if not text:
                continue
            start = _as_float(raw.get("start_seconds"))
            end = _as_float(raw.get("end_seconds"))
            # A zero-length or reversed span is a model slip, not a fatal error;
            # clamp it so one bad segment doesn't lose the whole meeting.
            if end < start:
                start, end = end, start
            translation = (raw.get("translation") or "").strip() or None
            segments.append(
                Segment(
                    start=start,
                    end=min(end, audio.duration) if audio.duration else end,
                    speaker=(raw.get("speaker") or "Speaker 1").strip(),
                    text=text,
                    language=raw.get("language") or "unknown",
                    translation=translation,
                )
            )

        if not segments:
            raise ProviderError(
                "Gemini returned no usable segments. The recording may be silent, "
                "too short, or contain no speech."
            )

        return Transcript(
            source=audio.source,
            duration=audio.duration,
            segments=segments,
            provider=self.name,
            model=self.model,
        )

    def transcribe(self, audio: NormalizedAudio) -> Transcript:
        return self.parse(self._call(audio), audio)

    def transcribe_raw(self, audio: NormalizedAudio) -> dict[str, Any]:
        """The raw provider response — what the cache stores."""
        return self._call(audio)


def _as_float(value: object) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, result)
