"""Background job tracking for the web UI.

Transcribing a meeting takes minutes, so the upload request cannot wait for it.
Jobs run on a small thread pool (the work is network-bound, not CPU-bound) and
the browser polls for progress.

State is in-process and therefore lost on restart. That is a deliberate choice
for a single-user tool — adding a database would buy durability nobody asked for.
The consequence is documented in the README rather than hidden.
"""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from voicedecode.config import Settings
from voicedecode.models import LANGUAGE_NAMES, Transcript
from voicedecode.pipeline import PipelineOptions, transcribe_file
from voicedecode.web.store import TranscriptArchive

logger = logging.getLogger(__name__)


def _parse_timestamp(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(UTC)
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return datetime.now(UTC)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)

JobStatus = Literal["queued", "running", "done", "error"]

# Two at a time: enough to overlap uploads, few enough not to hit provider rate
# limits from a single user.
MAX_CONCURRENT_JOBS = 2


@dataclass
class Job:
    id: str
    filename: str
    status: JobStatus = "queued"
    message: str = "Queued"
    progress: float = 0.0
    transcript: Transcript | None = None
    error: str | None = None
    owner: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_public(self, *, include_transcript: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "filename": self.filename,
            "status": self.status,
            "message": self.message,
            "progress": round(self.progress, 3),
            "created_at": self.created_at.isoformat(),
            "error": self.error,
        }
        # `owner` is deliberately not exposed: it's an opaque session id, and with a
        # shared password everyone is the same principal anyway.
        if include_transcript and self.transcript is not None:
            payload["transcript"] = _transcript_payload(self.transcript)
        return payload


def _transcript_payload(transcript: Transcript) -> dict[str, Any]:
    """Shape the transcript for the browser.

    Language display names are resolved here rather than in JavaScript so the
    vocabulary has exactly one definition (in models.py).
    """
    return {
        "source": transcript.source,
        "duration": transcript.duration,
        "provider": transcript.provider,
        "model": transcript.model,
        "speakers": transcript.speakers,
        "languages": [
            {"code": code, "name": LANGUAGE_NAMES.get(code, code)}
            for code in transcript.languages_detected
        ],
        "is_code_switching": transcript.is_code_switching,
        "speaking_time": transcript.speaking_time(),
        "segments": [
            {
                "start": segment.start,
                "end": segment.end,
                "speaker": segment.speaker,
                "text": segment.text,
                "language": segment.language,
                "language_name": LANGUAGE_NAMES.get(segment.language, segment.language),
                "translation": segment.translation,
            }
            for segment in transcript.sorted_segments()
        ],
        "summary": transcript.summary.model_dump() if transcript.summary else None,
    }


class JobStore:
    def __init__(self, settings: Settings, archive: TranscriptArchive | None = None) -> None:
        self.settings = settings
        self.archive = archive or TranscriptArchive(
            settings.data_dir, retention_days=settings.retention_days
        )
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=MAX_CONCURRENT_JOBS, thread_name_prefix="voicedecode"
        )

    def restore(self) -> int:
        """Load persisted transcripts back into memory. Returns how many.

        Called at startup so a restart doesn't lose finished work. Persisted jobs
        come back as `done` — an in-flight job cannot be resumed, since its upload
        was deleted when the process ended.
        """
        restored = 0
        for meta, transcript in self.archive.load_all():
            job_id = meta["id"]
            created = _parse_timestamp(meta.get("created_at"))
            job = Job(
                id=job_id,
                filename=meta.get("filename") or transcript.source,
                status="done",
                message="Done",
                progress=1.0,
                transcript=transcript,
                owner=meta.get("owner", ""),
                created_at=created,
            )
            with self._lock:
                self._jobs.setdefault(job_id, job)
            restored += 1
        return restored

    def submit(
        self, path: Path, filename: str, options: PipelineOptions, owner: str = ""
    ) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], filename=filename, owner=owner)
        with self._lock:
            self._jobs[job.id] = job
        self._pool.submit(self._run, job, path, options)
        return job

    def add_completed(
        self, transcript: Transcript, filename: str, owner: str = "", *, persist: bool = False
    ) -> Job:
        """Register an already-finished transcript. Used by the demo endpoint.

        Not persisted by default — the built-in sample is regenerable, and writing
        it to disk on every visit would clutter the archive.
        """
        job = Job(
            id=uuid.uuid4().hex[:12],
            filename=filename,
            status="done",
            message="Done",
            progress=1.0,
            transcript=transcript,
            owner=owner,
        )
        with self._lock:
            self._jobs[job.id] = job
        if persist:
            self._persist(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return sorted(jobs, key=lambda job: job.created_at, reverse=True)

    def active_count(self, owner: str) -> int:
        """How many jobs this owner has queued or running.

        Backs the per-session cap, so one person can't queue dozens of meetings
        and drain the shared API quota.
        """
        with self._lock:
            return sum(
                1
                for job in self._jobs.values()
                if job.owner == owner and job.status in {"queued", "running"}
            )

    def delete(self, job_id: str) -> bool:
        with self._lock:
            existed = self._jobs.pop(job_id, None) is not None
        try:
            removed_from_disk = self.archive.delete(job_id)
        except ValueError:
            removed_from_disk = False
        return existed or removed_from_disk

    def sweep(self) -> int:
        """Apply the retention policy, in memory and on disk."""
        removed = self.archive.sweep()
        if removed:
            surviving = {meta["id"] for meta, _ in self.archive.load_all()}
            with self._lock:
                for job_id in [
                    job.id
                    for job in self._jobs.values()
                    if job.status == "done" and job.id not in surviving
                ]:
                    self._jobs.pop(job_id, None)
        return removed

    def _persist(self, job: Job) -> None:
        if job.transcript is None:
            return
        try:
            self.archive.save(
                job.id,
                job.transcript,
                filename=job.filename,
                owner=job.owner,
                created_at=job.created_at,
            )
        except Exception as exc:  # noqa: BLE001
            # A failed write must not lose the in-memory result — the user can still
            # download it from this process.
            logger.warning("Could not persist transcript %s: %s", job.id, exc)

    def _update(self, job: Job, **changes: Any) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(job, key, value)

    def _run(self, job: Job, path: Path, options: PipelineOptions) -> None:
        self._update(job, status="running", message="Starting", progress=0.01)

        def report(message: str, fraction: float) -> None:
            self._update(job, message=message, progress=fraction)

        try:
            transcript = transcribe_file(path, self.settings, options, progress=report)
        except Exception as exc:  # noqa: BLE001
            # Surface the message rather than a stack trace — these are almost
            # always actionable (missing key, bad model, unreadable audio).
            self._update(
                job,
                status="error",
                message="Failed",
                error=f"{type(exc).__name__}: {exc}",
                progress=1.0,
            )
            return
        finally:
            # The upload is only needed during transcription.
            path.unlink(missing_ok=True)

        self._update(
            job, status="done", message="Done", progress=1.0, transcript=transcript
        )
        self._persist(job)
