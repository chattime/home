"""Disk persistence for finished transcripts.

A transcript costs real money to produce, so losing one to a browser refresh or a
`docker compose restart` is the wrong default. Finished jobs are written to disk as
JSON and reloaded on startup.

Real meeting content shouldn't accumulate on a server forever either, so a
retention sweep deletes anything past `VOICEDECODE_RETENTION_DAYS`.

The on-disk format is the existing `render_json` / `load_json` pair from
`render/json_out.py` — already round-trip tested, so nothing new is invented here.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from voicedecode.models import Transcript
from voicedecode.render.json_out import load_json, render_json

logger = logging.getLogger(__name__)

# Sidecar metadata that isn't part of the Transcript model itself.
META_SUFFIX = ".meta.json"
TRANSCRIPT_SUFFIX = ".transcript.json"


class TranscriptArchive:
    """Stores finished transcripts under a directory, one pair of files each."""

    def __init__(self, directory: Path, retention_days: int = 30) -> None:
        self.directory = Path(directory)
        self.retention_days = retention_days
        self._lock = threading.Lock()

    # --- paths ----------------------------------------------------------------

    def _transcript_path(self, job_id: str) -> Path:
        return self.directory / f"{_safe_id(job_id)}{TRANSCRIPT_SUFFIX}"

    def _meta_path(self, job_id: str) -> Path:
        return self.directory / f"{_safe_id(job_id)}{META_SUFFIX}"

    # --- writing --------------------------------------------------------------

    def save(
        self,
        job_id: str,
        transcript: Transcript,
        *,
        filename: str,
        owner: str = "",
        created_at: datetime | None = None,
    ) -> None:
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            _atomic_write(self._transcript_path(job_id), render_json(transcript))
            meta = {
                "id": job_id,
                "filename": filename,
                "owner": owner,
                "created_at": (created_at or datetime.now(UTC)).isoformat(),
            }
            _atomic_write(self._meta_path(job_id), json.dumps(meta, ensure_ascii=False))

    def delete(self, job_id: str) -> bool:
        with self._lock:
            transcript_path = self._transcript_path(job_id)
            meta_path = self._meta_path(job_id)
            existed = transcript_path.exists() or meta_path.exists()
            transcript_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return existed

    # --- reading --------------------------------------------------------------

    def load_all(self) -> list[tuple[dict[str, str], Transcript]]:
        """Every stored transcript, newest first.

        A single unreadable file is logged and skipped rather than failing startup —
        one corrupt transcript should not take the service down.
        """
        if not self.directory.exists():
            return []

        found: list[tuple[dict[str, str], Transcript]] = []
        for transcript_path in sorted(self.directory.glob(f"*{TRANSCRIPT_SUFFIX}")):
            job_id = transcript_path.name.removesuffix(TRANSCRIPT_SUFFIX)
            try:
                transcript = load_json(transcript_path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping unreadable transcript %s: %s", transcript_path.name, exc)
                continue

            meta_path = self._meta_path(job_id)
            meta: dict[str, str] = {"id": job_id, "filename": transcript.source, "owner": ""}
            if meta_path.exists():
                try:
                    meta.update(json.loads(meta_path.read_text(encoding="utf-8")))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Ignoring unreadable metadata for %s: %s", job_id, exc)
            meta.setdefault("created_at", transcript.created_at.isoformat())
            found.append((meta, transcript))

        found.sort(key=lambda pair: pair[0].get("created_at", ""), reverse=True)
        return found

    # --- retention ------------------------------------------------------------

    def sweep(self) -> int:
        """Delete transcripts older than the retention window.

        Returns how many were removed. A retention_days of 0 disables the sweep,
        which is a deliberate opt-out rather than an accident.
        """
        if self.retention_days <= 0 or not self.directory.exists():
            return 0

        cutoff = datetime.now(UTC) - timedelta(days=self.retention_days)
        removed = 0
        for meta, _ in self.load_all():
            stamp = meta.get("created_at", "")
            try:
                created = datetime.fromisoformat(stamp)
            except ValueError:
                continue
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            if created < cutoff and self.delete(meta["id"]):
                removed += 1

        if removed:
            logger.info("Retention sweep removed %d transcript(s)", removed)
        return removed


def _safe_id(job_id: str) -> str:
    """Job ids are server-generated hex, but never build a path from unvalidated
    input — reject anything that isn't plain alphanumeric so a crafted id can't
    traverse out of the data directory."""
    cleaned = "".join(char for char in job_id if char.isalnum() or char in "-_")
    if not cleaned or cleaned != job_id:
        raise ValueError(f"Invalid job id: {job_id!r}")
    return cleaned


def _atomic_write(path: Path, content: str) -> None:
    """Write via a temp file so an interrupted write can't leave a half-parsed file
    that looks valid."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)
