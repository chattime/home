"""Shared-password authentication for the web UI.

A single password guarding a small internal team, held in a signed session cookie
(Starlette's `SessionMiddleware`) so there is no user table and no server-side
session store to operate.

The two details that matter for a shared password on a public address:

1. **Constant-time comparison.** `==` on strings short-circuits at the first
   differing byte, so response timing leaks the password prefix. `compare_digest`
   does not.
2. **Attempt throttling.** One password with no rate limit is brute-forceable at
   HTTP speed. Failures are counted per client IP and locked out for a while.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field

from fastapi import HTTPException, Request, status
from fastapi.responses import RedirectResponse

from voicedecode.config import Settings

SESSION_KEY = "authenticated"

# Lock out an IP after this many failures inside the window.
MAX_ATTEMPTS = 10
LOCKOUT_WINDOW_SECONDS = 15 * 60

# Paths reachable without a session. Deliberately tiny and explicit — an allowlist
# rather than a denylist, so a new endpoint is protected by default.
PUBLIC_PATHS = frozenset({"/login", "/logout", "/healthz", "/favicon.ico"})


class LoginThrottled(Exception):
    """Raised when an IP has failed too many times recently."""

    def __init__(self, retry_after_seconds: int) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(f"Too many failed attempts. Try again in {retry_after_seconds}s.")


@dataclass
class _Attempts:
    count: int = 0
    first_failure: float = field(default_factory=time.monotonic)


class LoginThrottle:
    """Per-IP failed-login counter.

    In-process, which is the right scope here: one container, one process. It
    would need to move to shared storage only if this were ever run replicated.
    """

    def __init__(
        self, max_attempts: int = MAX_ATTEMPTS, window: float = LOCKOUT_WINDOW_SECONDS
    ) -> None:
        self.max_attempts = max_attempts
        self.window = window
        self._by_ip: dict[str, _Attempts] = {}
        self._lock = threading.Lock()

    def check(self, client_ip: str) -> None:
        """Raise LoginThrottled if this IP is currently locked out."""
        with self._lock:
            record = self._by_ip.get(client_ip)
            if record is None:
                return
            elapsed = time.monotonic() - record.first_failure
            if elapsed > self.window:
                # Window expired — forget the failures entirely.
                del self._by_ip[client_ip]
                return
            if record.count >= self.max_attempts:
                raise LoginThrottled(int(self.window - elapsed) + 1)

    def record_failure(self, client_ip: str) -> None:
        with self._lock:
            record = self._by_ip.get(client_ip)
            now = time.monotonic()
            if record is None or now - record.first_failure > self.window:
                self._by_ip[client_ip] = _Attempts(count=1, first_failure=now)
            else:
                record.count += 1

    def record_success(self, client_ip: str) -> None:
        with self._lock:
            self._by_ip.pop(client_ip, None)


def client_ip(request: Request) -> str:
    """Best-effort client address.

    Behind a reverse proxy this is only correct if uvicorn runs with
    `--proxy-headers --forwarded-allow-ips`; otherwise every request appears to
    come from the proxy and the throttle would lock out all users at once. The
    deployment sets those flags.
    """
    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"


def verify_password(settings: Settings, candidate: str) -> bool:
    if not settings.password:
        return False
    return secrets.compare_digest(candidate.encode("utf-8"), settings.password.encode("utf-8"))


def is_authenticated(request: Request, settings: Settings) -> bool:
    if not settings.auth_enabled:
        # No password configured: local-use mode. `verify_deployable` prevents this
        # from happening on a non-loopback bind.
        return True
    try:
        return bool(request.session.get(SESSION_KEY))
    except AssertionError:
        # SessionMiddleware isn't installed — treat as unauthenticated rather than
        # crashing, so a misconfiguration fails closed.
        return False


def wants_html(request: Request) -> bool:
    """True for a browser navigation, false for a fetch/XHR or API client.

    Drives the response to an unauthenticated request: a navigation should land on
    the login page, but a `fetch` should get a 401 it can act on rather than a
    login page rendered into a JSON parse.
    """
    if request.headers.get("x-requested-with") == "fetch":
        return False
    accept = request.headers.get("accept", "")
    return "text/html" in accept


async def require_session(request: Request) -> None:
    """Global dependency enforcing a valid session.

    Applied app-wide with a small allowlist, so an endpoint added later is
    protected unless someone deliberately makes it public.
    """
    if request.url.path in PUBLIC_PATHS:
        return

    settings: Settings = request.app.state.settings
    if is_authenticated(request, settings):
        return

    if wants_html(request):
        # RedirectResponse raised as an HTTPException won't work, so signal the
        # redirect via a dedicated exception the app translates.
        raise _RedirectToLogin(next_path=request.url.path)

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Sign in required.",
        headers={"WWW-Authenticate": 'Cookie realm="voicedecode"'},
    )


class _RedirectToLogin(Exception):
    def __init__(self, next_path: str = "/") -> None:
        self.next_path = next_path
        super().__init__("Redirect to login")


def redirect_to_login(next_path: str = "/") -> RedirectResponse:
    target = "/login"
    # Only ever propagate a same-site path, never an absolute URL — otherwise
    # ?next= becomes an open redirect.
    if next_path.startswith("/") and not next_path.startswith("//") and next_path != "/":
        target = f"/login?next={next_path}"
    return RedirectResponse(target, status_code=status.HTTP_303_SEE_OTHER)


def safe_next_path(raw: str | None) -> str:
    """Sanitize a ?next= value down to a local path."""
    if not raw or not raw.startswith("/") or raw.startswith("//"):
        return "/"
    return raw
