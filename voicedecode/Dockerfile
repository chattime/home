# voicedecode application image.
#
# Kept at the project root rather than under deploy/ so the build context is the
# project itself — a Dockerfile in a subdirectory needs the context pointed
# elsewhere, which is a recurring source of confusion.

FROM python:3.11-slim AS base

# uv for dependency installation — same tool and lockfile as local development,
# so the container resolves to exactly the versions that were tested.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Dependencies first, in their own layer: application edits then don't invalidate
# the (slow) dependency install.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev

# Run as a non-root user. The app writes only to the directories below, all of
# which are volumes in compose.
RUN useradd --create-home --uid 10001 voicedecode \
    && mkdir -p /data /uploads /cache \
    && chown -R voicedecode:voicedecode /data /uploads /cache /app
USER voicedecode

ENV VOICEDECODE_DATA_DIR=/data \
    VOICEDECODE_UPLOAD_DIR=/uploads \
    VOICEDECODE_CACHE_DIR=/cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status == 200 else 1)"

# --proxy-headers with --forwarded-allow-ips is what makes the real client IP
# visible behind the reverse proxy. Without it every request looks like it came
# from the proxy and the login throttle would lock out all users at once.
#
# The container is only reachable from the proxy on the compose network, so
# trusting the forwarded headers here is safe. Do not publish this port directly.
CMD ["uvicorn", "voicedecode.web.app:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*", \
     "--log-level", "info"]
