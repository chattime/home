"""Audio ingest and normalization.

ffmpeg comes from the `imageio-ffmpeg` wheel rather than the system, so
`uv sync` is enough to get a working decoder on a machine with no ffmpeg
installed. Note the wheel ships ffmpeg only — there is no ffprobe — so duration
is parsed out of ffmpeg's own stderr.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg

# 16 kHz mono is the standard ASR input rate; anything above it is wasted
# upload. MP3 keeps meeting-length audio small while being a format every
# provider accepts (Opus is smaller but its Ogg container support is patchier).
TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
TARGET_BITRATE = "64k"
TARGET_MIME = "audio/mpeg"
TARGET_SUFFIX = ".mp3"

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_TIME_RE = re.compile(r"time=\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


class AudioError(RuntimeError):
    """Raised when audio cannot be read or converted."""


@dataclass(frozen=True)
class NormalizedAudio:
    """Audio converted to a known shape, ready to send to a provider."""

    path: Path
    source: str
    duration: float
    size_bytes: int
    sha256: str
    mime_type: str = TARGET_MIME

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - environment-specific
        raise AudioError(
            "Could not locate the bundled ffmpeg. Reinstall dependencies with `uv sync`."
        ) from exc


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_clock(hours: str, minutes: str, seconds: str) -> float:
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def probe_duration(path: Path) -> float:
    """Duration in seconds.

    Reads the `Duration:` header ffmpeg prints when asked to describe a file.
    Some containers (notably a stream-copied MP4) report no header, so fall
    back to decoding to null and taking the last reported timestamp — slower,
    but it always produces an answer.
    """
    result = _run(["-i", str(path)])
    match = _DURATION_RE.search(result.stderr)
    if match:
        return _parse_clock(*match.groups())

    decoded = _run(["-i", str(path), "-f", "null", "-"])
    times = _TIME_RE.findall(decoded.stderr)
    if times:
        return _parse_clock(*times[-1])

    raise AudioError(
        f"Could not determine the duration of {path.name}. "
        "It may be corrupt or not an audio/video file."
    )


def normalize(source: Path, workdir: Path | None = None) -> NormalizedAudio:
    """Convert any input to 16 kHz mono MP3 and hash the result.

    The hash is taken over the *normalized* bytes, not the original file, so the
    same meeting re-exported from a different recorder still hits the cache.
    """
    source = Path(source)
    if not source.exists():
        raise AudioError(f"No such file: {source}")
    if source.stat().st_size == 0:
        raise AudioError(f"{source.name} is empty.")

    if workdir is None:
        workdir = Path(tempfile.mkdtemp(prefix="voicedecode-"))
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / f"{source.stem}.normalized{TARGET_SUFFIX}"

    result = _run(
        [
            "-i",
            str(source),
            "-vn",  # drop any video stream; meeting recordings often have one
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-c:a",
            "libmp3lame",
            "-b:a",
            TARGET_BITRATE,
            "-y",
            str(target),
        ]
    )
    if result.returncode != 0 or not target.exists():
        tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise AudioError(f"ffmpeg could not convert {source.name}:\n{tail}")

    payload = target.read_bytes()
    return NormalizedAudio(
        path=target,
        source=source.name,
        duration=probe_duration(target),
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        mime_type=TARGET_MIME,
    )


def slice_audio(audio: NormalizedAudio, start: float, end: float, target: Path) -> Path:
    """Cut [start, end) out of normalized audio. Used when chunking long meetings."""
    if end <= start:
        raise AudioError(f"Invalid slice: start={start} end={end}")
    target.parent.mkdir(parents=True, exist_ok=True)
    result = _run(
        [
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{end - start:.3f}",
            "-i",
            str(audio.path),
            "-c:a",
            "libmp3lame",
            "-b:a",
            TARGET_BITRATE,
            "-y",
            str(target),
        ]
    )
    if result.returncode != 0 or not target.exists():
        tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise AudioError(f"ffmpeg could not slice {audio.source}:\n{tail}")
    return target


def detect_silences(
    audio: NormalizedAudio, *, noise_db: int = -30, min_duration: float = 0.6
) -> list[tuple[float, float]]:
    """Find silent stretches via ffmpeg's silencedetect filter.

    Returns (start, end) pairs. Chunking uses these so a split lands in a pause
    rather than mid-word, which would otherwise corrupt both sides.
    """
    result = _run(
        [
            "-i",
            str(audio.path),
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_duration}",
            "-f",
            "null",
            "-",
        ]
    )
    starts = [float(m) for m in re.findall(r"silence_start:\s*(-?[\d.]+)", result.stderr)]
    ends = [float(m) for m in re.findall(r"silence_end:\s*([\d.]+)", result.stderr)]
    return [(s, e) for s, e in zip(starts, ends, strict=False) if e > s]
