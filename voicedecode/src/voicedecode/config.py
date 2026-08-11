"""Settings, loaded from the environment or a local .env file."""

from __future__ import annotations

import ipaddress
import secrets
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Confirmed to exist and accept audio input. Which models a given key can
# actually reach varies by account, so this is a starting point rather than a
# guarantee — `voicedecode models` lists what yours can see.
DEFAULT_MODEL = "gemini-3.5-flash"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    model: str = Field(default=DEFAULT_MODEL, alias="VOICEDECODE_MODEL")
    cache_dir: Path = Field(default=Path(".voicedecode-cache"), alias="VOICEDECODE_CACHE_DIR")
    no_cache: bool = Field(default=False, alias="VOICEDECODE_NO_CACHE")
    upload_dir: Path = Field(default=Path("uploads"), alias="VOICEDECODE_UPLOAD_DIR")

    # Audio above this many seconds gets chunked rather than sent whole.
    chunk_threshold_seconds: float = Field(
        default=1800.0, alias="VOICEDECODE_CHUNK_THRESHOLD_SECONDS"
    )
    # Files above this many bytes go via the Files API instead of inline bytes.
    inline_upload_limit_bytes: int = Field(
        default=15_000_000, alias="VOICEDECODE_INLINE_LIMIT_BYTES"
    )

    # --- deployment / access control -----------------------------------------

    password: str = Field(default="", alias="VOICEDECODE_PASSWORD")
    """Shared password for the web UI. Empty means the UI is unauthenticated,
    which is only acceptable when bound to localhost."""

    secret_key: str = Field(default="", alias="VOICEDECODE_SECRET_KEY")
    """Signing key for session cookies. Rotating it logs everyone out."""

    allowed_hosts: str = Field(default="*", alias="VOICEDECODE_ALLOWED_HOSTS")
    """Comma-separated Host values to accept. Narrow this in production so the
    app can't be reached by pointing an unrelated name at the server's IP."""

    data_dir: Path = Field(default=Path("data"), alias="VOICEDECODE_DATA_DIR")
    """Where finished transcripts are persisted."""

    retention_days: int = Field(default=30, alias="VOICEDECODE_RETENTION_DAYS")
    """Delete stored transcripts older than this. 0 disables the sweep."""

    max_jobs_per_session: int = Field(default=3, alias="VOICEDECODE_MAX_JOBS_PER_SESSION")
    """How many jobs one signed-in browser may have in flight, so a single
    person cannot queue dozens of meetings and drain the API quota."""

    secure_cookies: bool = Field(default=True, alias="VOICEDECODE_SECURE_COOKIES")
    """Send session cookies only over HTTPS. Must be false for plain-HTTP local
    testing, true in production (which is why it defaults to true)."""

    def require_api_key(self) -> str:
        if not self.gemini_api_key:
            raise MissingAPIKey(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
                "(get one at https://aistudio.google.com/apikey), or export GEMINI_API_KEY."
            )
        return self.gemini_api_key

    @property
    def auth_enabled(self) -> bool:
        return bool(self.password)

    def allowed_host_list(self) -> list[str]:
        hosts = [host.strip() for host in self.allowed_hosts.split(",") if host.strip()]
        return hosts or ["*"]

    def session_secret(self) -> str:
        """The key used to sign session cookies.

        Falls back to a random per-process key when none is configured. That keeps
        local development frictionless; the cost is that sessions don't survive a
        restart, which is why production must set one explicitly (checked by
        `verify_deployable`).
        """
        return self.secret_key or secrets.token_urlsafe(32)

    def verify_deployable(self, *, host: str) -> None:
        """Refuse to expose an unauthenticated instance beyond localhost.

        A deployment that silently runs wide open is the failure mode most worth
        engineering against — it fails safe rather than quietly serving the world.
        """
        if _is_loopback(host):
            return

        problems: list[str] = []
        if not self.password:
            problems.append(
                "VOICEDECODE_PASSWORD is not set, so anyone reaching this address could "
                "upload audio and spend your API quota."
            )
        if not self.secret_key:
            problems.append(
                "VOICEDECODE_SECRET_KEY is not set, so sessions would be signed with a "
                "random key and every restart would log all users out."
            )
        if self.allowed_host_list() == ["*"]:
            problems.append(
                "VOICEDECODE_ALLOWED_HOSTS is unset, so the app would answer to any "
                'hostname pointed at this server. Set it to your domain, e.g. '
                '"voice.example.com".'
            )

        if problems:
            listed = "\n".join(f"  - {problem}" for problem in problems)
            raise InsecureDeployment(
                f"Refusing to bind {host} without a safe configuration:\n{listed}\n\n"
                "Set these in .env (see .env.example), or bind to 127.0.0.1 for local use."
            )


def _is_loopback(host: str) -> bool:
    if host in {"localhost", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class MissingAPIKey(RuntimeError):
    """Raised when an operation needs a key and none is configured."""


class InsecureDeployment(RuntimeError):
    """Raised when the app would be exposed publicly without protection."""


def load_settings() -> Settings:
    return Settings()
