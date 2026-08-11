"""FastAPI app: upload a recording, poll for progress, read the transcript."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from voicedecode import __version__
from voicedecode.config import load_settings
from voicedecode.pipeline import PipelineOptions
from voicedecode.render import RENDERERS, render
from voicedecode.web.jobs import JobStore

STATIC_DIR = Path(__file__).parent / "static"

# Guardrails on upload. Generous enough for a long meeting, bounded enough that a
# stray file can't fill the disk.
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
ALLOWED_SUFFIXES = {
    ".mp3", ".m4a", ".wav", ".aac", ".ogg", ".opus", ".flac", ".aiff", ".wma",
    ".mp4", ".mov", ".mkv", ".webm",  # video containers: audio is extracted
}

settings = load_settings()
store = JobStore(settings)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    # Rendered downloads are throwaway; the container is ephemeral anyway.
    shutil.rmtree(settings.upload_dir / "renders", ignore_errors=True)


app = FastAPI(title="voicedecode", version=__version__, lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/config")
def config() -> dict[str, object]:
    """What the UI needs to know up front.

    Notably whether a key is configured — better to warn before an upload than
    to let someone wait for a job that was always going to fail.
    """
    return {
        "version": __version__,
        "model": settings.model,
        "has_api_key": bool(settings.gemini_api_key),
        "formats": sorted(set(RENDERERS)),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "allowed_extensions": sorted(ALLOWED_SUFFIXES),
    }


@app.post("/jobs")
async def create_job(
    file: Annotated[UploadFile, File()],
    summarize: Annotated[bool, Form()] = True,
    translate: Annotated[bool, Form()] = True,
    model: Annotated[str | None, Form()] = None,
) -> dict[str, object]:
    filename = Path(file.filename or "recording").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix or '(none)'}. "
            f"Supported: {', '.join(sorted(ALLOWED_SUFFIXES))}",
        )

    upload_dir = settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{uuid.uuid4().hex[:12]}{suffix}"

    # Stream to disk and enforce the size cap as we go, so an oversized upload
    # is rejected without ever being held in memory.
    written = 0
    try:
        with target.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    handle.close()
                    target.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                    )
                handle.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc

    if written == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    options = PipelineOptions(
        model=model or None,
        summarize=summarize,
        translate=translate,
    )
    job = store.submit(target, filename, options)
    return {"job_id": job.id, "status": job.status}


@app.post("/jobs/demo")
def create_demo_job() -> dict[str, object]:
    """Load the built-in code-switching sample as a finished job.

    Lets the interface be evaluated before anyone has an API key — and gives the
    results view something to render offline.
    """
    from voicedecode.render.markdown import demo_transcript

    job = store.add_completed(demo_transcript(), filename="demo_meeting.m4a")
    return {"job_id": job.id, "status": job.status}


@app.get("/jobs")
def list_jobs() -> dict[str, object]:
    return {"jobs": [job.to_public(include_transcript=False) for job in store.list()]}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job.")
    return job.to_public()


@app.get("/jobs/{job_id}/download")
def download(job_id: str, fmt: str = "md") -> FileResponse:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job.")
    if job.transcript is None:
        raise HTTPException(status_code=409, detail=f"Job is {job.status}, not finished.")

    try:
        body = render(job.transcript, fmt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    stem = Path(job.filename).stem
    suffix = "md" if fmt in {"md", "markdown"} else fmt
    out_dir = settings.upload_dir / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.{suffix}"
    out_path.write_text(body, encoding="utf-8")
    return FileResponse(
        out_path, filename=f"{stem}.{suffix}", media_type="text/plain; charset=utf-8"
    )


@app.get("/healthz", response_class=PlainTextResponse)
def healthz() -> str:
    return "ok"
