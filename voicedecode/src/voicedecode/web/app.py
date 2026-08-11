"""FastAPI app: upload a recording, poll for progress, read the transcript.

Access control is applied as a **global dependency** with a small explicit
allowlist of public paths, rather than per-route. A new endpoint added later is
therefore protected by default — the failure mode of forgetting a decorator is an
accidentally public endpoint, which is exactly what this deployment must avoid.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import shutil
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from voicedecode import __version__
from voicedecode.config import load_settings
from voicedecode.pipeline import PipelineOptions
from voicedecode.render import RENDERERS, render
from voicedecode.web.auth import (
    SESSION_KEY,
    LoginThrottle,
    LoginThrottled,
    _RedirectToLogin,
    client_ip,
    redirect_to_login,
    require_session,
    safe_next_path,
    verify_password,
)
from voicedecode.web.jobs import JobStore

STATIC_DIR = Path(__file__).parent / "static"

# Guardrails on upload. Generous enough for a long meeting, bounded enough that a
# stray file can't fill the disk.
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
ALLOWED_SUFFIXES = {
    ".mp3", ".m4a", ".wav", ".aac", ".ogg", ".opus", ".flac", ".aiff", ".wma",
    ".mp4", ".mov", ".mkv", ".webm",  # video containers: audio is extracted
}

# The page is fully self-contained (no CDN), so a strict policy costs nothing and
# removes script injection as a class of problem. 'unsafe-inline' is required only
# because the script and styles are inline in the single HTML file.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'"
)

logger = logging.getLogger(__name__)

settings = load_settings()
store = JobStore(settings)
throttle = LoginThrottle()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.settings = settings
    application.state.store = store

    # Bring previously finished transcripts back, then apply retention. Order
    # matters: sweep after restore so expired entries leave memory too.
    restored = store.restore()
    expired = store.sweep()
    if restored or expired:
        logger.info("Restored %d transcript(s); retention removed %d", restored, expired)

    sweeper = _start_retention_sweeper()
    try:
        yield
    finally:
        sweeper.cancel()
        shutil.rmtree(settings.upload_dir / "renders", ignore_errors=True)


def _start_retention_sweeper() -> asyncio.Task[None]:
    """Run the retention sweep once a day for long-lived deployments."""

    async def loop() -> None:
        while True:
            await asyncio.sleep(24 * 3600)
            try:
                await asyncio.to_thread(store.sweep)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Retention sweep failed: %s", exc)

    return asyncio.create_task(loop())


app = FastAPI(
    title="voicedecode",
    version=__version__,
    lifespan=lifespan,
    dependencies=[Depends(require_session)],
)
# Available before lifespan runs, so TestClient construction and direct ASGI use
# both see it.
app.state.settings = settings
app.state.store = store

app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret(),
    session_cookie="voicedecode_session",
    same_site="lax",
    https_only=settings.secure_cookies,
    max_age=14 * 24 * 3600,
)

if settings.allowed_host_list() != ["*"]:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_host_list())


@app.middleware("http")
async def security_headers(request: Request, call_next):  # noqa: ANN001, ANN201
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
    # Transcripts are private; don't let a shared proxy or the browser cache them.
    if request.url.path.startswith("/jobs"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.exception_handler(_RedirectToLogin)
async def _handle_login_redirect(_: Request, exc: _RedirectToLogin) -> RedirectResponse:
    return redirect_to_login(exc.next_path)


# --- authentication ---------------------------------------------------------


def _render_login(action: str = "/login", error: str | None = None) -> HTMLResponse:
    html = (STATIC_DIR / "login.html").read_text(encoding="utf-8")
    error_block = f'<div class="error">{error}</div>' if error else ""
    html = html.replace("__ACTION__", action).replace("__ERROR__", error_block)
    # 401 on a failed attempt so logs and monitoring can distinguish it from a
    # first visit.
    return HTMLResponse(html, status_code=401 if error else 200)


@app.get("/login", response_model=None)
def login_form(request: Request, next: str = "/") -> HTMLResponse | RedirectResponse:
    if not settings.auth_enabled:
        return RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
    if request.session.get(SESSION_KEY):
        return RedirectResponse(safe_next_path(next), status_code=status.HTTP_303_SEE_OTHER)
    action = "/login" if next == "/" else f"/login?next={safe_next_path(next)}"
    return _render_login(action)


@app.post("/login", response_model=None)
def login(
    request: Request,
    password: Annotated[str, Form()] = "",
    next: str = "/",
) -> HTMLResponse | RedirectResponse:
    if not settings.auth_enabled:
        return RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)

    ip = client_ip(request)
    action = "/login" if next == "/" else f"/login?next={safe_next_path(next)}"

    try:
        throttle.check(ip)
    except LoginThrottled as exc:
        return _render_login(
            action,
            f"Too many failed attempts. Try again in about "
            f"{max(1, exc.retry_after_seconds // 60)} minute(s).",
        )

    if not verify_password(settings, password):
        throttle.record_failure(ip)
        return _render_login(action, "Incorrect password.")

    throttle.record_success(ip)
    # Rotate the session on login so a pre-login cookie can't be fixated into an
    # authenticated one.
    request.session.clear()
    request.session[SESSION_KEY] = True
    request.session["sid"] = secrets.token_urlsafe(16)
    return RedirectResponse(safe_next_path(next), status_code=status.HTTP_303_SEE_OTHER)


@app.post("/logout")
def logout(request: Request) -> RedirectResponse:
    request.session.clear()
    return RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)


def session_id(request: Request) -> str:
    """Stable per-browser id, used to scope the concurrent-job cap."""
    try:
        return str(request.session.get("sid") or "anonymous")
    except AssertionError:
        return "anonymous"


# --- application ------------------------------------------------------------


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
        "auth_enabled": settings.auth_enabled,
        "retention_days": settings.retention_days,
    }


@app.post("/jobs")
async def create_job(
    request: Request,
    file: Annotated[UploadFile, File()],
    summarize: Annotated[bool, Form()] = True,
    translate: Annotated[bool, Form()] = True,
    model: Annotated[str | None, Form()] = None,
) -> dict[str, object]:
    owner = session_id(request)
    active = store.active_count(owner)
    if active >= settings.max_jobs_per_session:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"You already have {active} transcription(s) running. "
                "Wait for one to finish before starting another."
            ),
        )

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
    job = store.submit(target, filename, options, owner=owner)
    return {"job_id": job.id, "status": job.status}


@app.post("/jobs/demo")
def create_demo_job(request: Request) -> dict[str, object]:
    """Load the built-in code-switching sample as a finished job.

    Lets the interface be evaluated before anyone has an API key — and gives the
    results view something to render offline.
    """
    from voicedecode.render.markdown import demo_transcript

    job = store.add_completed(
        demo_transcript(), filename="demo_meeting.m4a", owner=session_id(request)
    )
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


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, object]:
    """Remove a transcript now, rather than waiting for the retention sweep."""
    if not store.delete(job_id):
        raise HTTPException(status_code=404, detail="No such job.")
    return {"deleted": job_id}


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

    # Job ids are server-generated hex, but the filename comes from user input —
    # take only the basename so a crafted name can't escape the render directory.
    stem = Path(Path(job.filename).name).stem or "transcript"
    suffix = "md" if fmt in {"md", "markdown"} else fmt
    out_dir = settings.upload_dir / "renders" / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.{suffix}"
    out_path.write_text(body, encoding="utf-8")
    return FileResponse(
        out_path, filename=f"{stem}.{suffix}", media_type="text/plain; charset=utf-8"
    )


@app.get("/healthz", response_class=PlainTextResponse)
def healthz() -> str:
    return "ok"
