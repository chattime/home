"""Pipeline orchestration.

The design point: the pipeline asks the provider what it already did and runs
only the stages still missing. That is what keeps "pluggable" real — a
one-call audio-native provider and a bare ASR provider go through the same
code path and produce the same shape of output.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from voicedecode import audio as audio_module
from voicedecode.audio import NormalizedAudio
from voicedecode.cache import ResponseCache
from voicedecode.chunking import ChunkSpec, plan_chunks, stitch
from voicedecode.config import Settings, load_settings
from voicedecode.models import Segment, Transcript
from voicedecode.providers import get_provider
from voicedecode.providers.base import ASRProvider
from voicedecode.stages.language import refine_chinese_variant, tag_languages
from voicedecode.stages.summarize import summarize
from voicedecode.stages.translate import translate_segments

# Called with (message, fraction complete 0..1).
ProgressCallback = Callable[[str, float], None]


@dataclass
class PipelineOptions:
    provider: str = "gemini"
    model: str | None = None
    translate: bool = True
    summarize: bool = True
    chunk: bool = True


def _noop(message: str, fraction: float) -> None:  # noqa: ARG001
    pass


def _transcribe_whole(
    provider: ASRProvider,
    normalized: NormalizedAudio,
    cache: ResponseCache,
) -> Transcript:
    """Transcribe in one request, using the cache when possible."""
    prompt_version = getattr(provider, "prompt_version", "v1")
    key = cache.key(
        audio_sha256=normalized.sha256,
        provider=provider.name,
        model=provider.model,
        prompt_version=prompt_version,
    )

    cached = cache.get(key)
    if cached is not None and hasattr(provider, "parse"):
        return provider.parse(cached, normalized)

    if hasattr(provider, "transcribe_raw") and hasattr(provider, "parse"):
        payload = provider.transcribe_raw(normalized)
        cache.put(key, payload)
        return provider.parse(payload, normalized)

    # A provider that only implements transcribe() still works; it just doesn't
    # participate in caching.
    return provider.transcribe(normalized)


def _transcribe_chunked(
    provider: ASRProvider,
    normalized: NormalizedAudio,
    cache: ResponseCache,
    chunks: list[ChunkSpec],
    progress: ProgressCallback,
) -> Transcript:
    """Transcribe chunk by chunk, then stitch onto one timeline."""
    workdir = Path(tempfile.mkdtemp(prefix="voicedecode-chunks-"))
    results: list[tuple[ChunkSpec, list[Segment]]] = []

    for position, spec in enumerate(chunks):
        progress(
            f"Transcribing part {position + 1} of {len(chunks)}",
            0.1 + 0.6 * (position / len(chunks)),
        )
        piece_path = audio_module.slice_audio(
            normalized, spec.start, spec.end, workdir / f"chunk_{spec.index:03d}.mp3"
        )
        payload = piece_path.read_bytes()
        import hashlib

        piece = NormalizedAudio(
            path=piece_path,
            source=f"{normalized.source}#part{spec.index}",
            duration=spec.duration,
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            mime_type=normalized.mime_type,
        )
        chunk_transcript = _transcribe_whole(provider, piece, cache)
        results.append((spec, chunk_transcript.segments))

    return Transcript(
        source=normalized.source,
        duration=normalized.duration,
        segments=stitch(results),
        provider=provider.name,
        model=provider.model,
    )


def transcribe_file(
    path: str | Path,
    settings: Settings | None = None,
    options: PipelineOptions | None = None,
    progress: ProgressCallback | None = None,
) -> Transcript:
    """Run the full pipeline over an audio file."""
    settings = settings or load_settings()
    options = options or PipelineOptions()
    report = progress or _noop

    report("Reading and normalizing audio", 0.02)
    normalized = audio_module.normalize(Path(path))

    provider = get_provider(options.provider, settings, model=options.model)
    cache = ResponseCache(settings.cache_dir, enabled=not settings.no_cache)

    chunks = (
        plan_chunks(normalized, target_seconds=settings.chunk_threshold_seconds)
        if options.chunk
        else [ChunkSpec(index=0, start=0.0, end=normalized.duration)]
    )

    if len(chunks) > 1:
        report(f"Long recording — splitting into {len(chunks)} parts", 0.08)
        transcript = _transcribe_chunked(provider, normalized, cache, chunks, report)
    else:
        report("Transcribing", 0.15)
        transcript = _transcribe_whole(provider, normalized, cache)

    caps = provider.capabilities
    segments = transcript.segments

    # Run only what the provider didn't already do.
    if not caps.language_tags:
        report("Identifying languages", 0.72)
        segments = tag_languages(segments, settings, model=options.model)
    else:
        # Even a language-tagging provider tends to default Chinese to Mandarin;
        # this is a local text check, not another API call.
        segments = refine_chinese_variant(segments)

    if options.translate and not caps.translation:
        report("Translating to English", 0.82)
        segments = translate_segments(segments, settings, model=options.model)

    transcript = transcript.model_copy(update={"segments": segments})

    if options.summarize:
        report("Writing the summary", 0.92)
        transcript = transcript.model_copy(
            update={"summary": summarize(transcript, settings, model=options.model)}
        )

    report("Done", 1.0)
    return transcript
