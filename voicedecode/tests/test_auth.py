"""Authentication and deployment-safety behaviour.

The app is built at import time from environment settings, so these tests reload
the module with a password configured. Without that reload the suite would only
ever exercise the unauthenticated local-use path.
"""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("httpx", reason="fastapi TestClient needs httpx")

from fastapi.testclient import TestClient  # noqa: E402

from voicedecode.config import InsecureDeployment, Settings  # noqa: E402
from voicedecode.web.auth import LoginThrottle, LoginThrottled, safe_next_path  # noqa: E402

PASSWORD = "correct horse battery staple"
FETCH = {"x-requested-with": "fetch"}


@pytest.fixture
def secure_client(monkeypatch, tmp_path):
    """A client for an app with the shared password enabled."""
    monkeypatch.setenv("VOICEDECODE_PASSWORD", PASSWORD)
    monkeypatch.setenv("VOICEDECODE_SECRET_KEY", "test-signing-key")
    # TestClient speaks plain HTTP, so a Secure-only cookie would never be stored.
    monkeypatch.setenv("VOICEDECODE_SECURE_COOKIES", "false")
    monkeypatch.setenv("VOICEDECODE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VOICEDECODE_UPLOAD_DIR", str(tmp_path / "uploads"))

    import voicedecode.web.app as app_module

    importlib.reload(app_module)
    try:
        with TestClient(app_module.app, follow_redirects=False) as client:
            yield client
    finally:
        # Restore the default (unauthenticated) app for the rest of the suite.
        for var in (
            "VOICEDECODE_PASSWORD",
            "VOICEDECODE_SECRET_KEY",
            "VOICEDECODE_SECURE_COOKIES",
            "VOICEDECODE_DATA_DIR",
            "VOICEDECODE_UPLOAD_DIR",
        ):
            monkeypatch.delenv(var, raising=False)
        importlib.reload(app_module)


def sign_in(client: TestClient, password: str = PASSWORD):
    return client.post("/login", data={"password": password})


class TestGate:
    def test_browser_navigation_redirects_to_login(self, secure_client):
        response = secure_client.get("/", headers={"accept": "text/html"})
        assert response.status_code == 303
        assert response.headers["location"] == "/login"

    def test_api_request_gets_401_not_a_login_page(self, secure_client):
        """A fetch must get a status it can branch on, not HTML in a JSON parse."""
        response = secure_client.get("/api/config", headers=FETCH)
        assert response.status_code == 401
        assert response.json()["detail"] == "Sign in required."

    @pytest.mark.parametrize(
        "path", ["/", "/api/config", "/jobs", "/jobs/anything", "/jobs/anything/download"]
    )
    def test_every_app_path_is_protected(self, secure_client, path):
        assert secure_client.get(path, headers=FETCH).status_code == 401

    def test_upload_is_protected(self, secure_client):
        import io

        response = secure_client.post(
            "/jobs",
            files={"file": ("m.mp3", io.BytesIO(b"x"), "audio/mpeg")},
            headers=FETCH,
        )
        assert response.status_code == 401

    def test_demo_endpoint_is_protected(self, secure_client):
        assert secure_client.post("/jobs/demo", headers=FETCH).status_code == 401

    def test_healthz_stays_public(self, secure_client):
        """Needed for container health checks before anyone signs in."""
        response = secure_client.get("/healthz")
        assert response.status_code == 200
        assert response.text == "ok"

    def test_login_page_is_public(self, secure_client):
        response = secure_client.get("/login")
        assert response.status_code == 200
        assert 'name="password"' in response.text


class TestSignIn:
    def test_correct_password_grants_access(self, secure_client):
        response = sign_in(secure_client)
        assert response.status_code == 303
        assert response.headers["location"] == "/"
        # The session cookie now works on a protected route.
        assert secure_client.get("/api/config", headers=FETCH).status_code == 200

    def test_wrong_password_is_rejected(self, secure_client):
        response = sign_in(secure_client, "wrong")
        assert response.status_code == 401
        assert "Incorrect password" in response.text
        assert secure_client.get("/api/config", headers=FETCH).status_code == 401

    def test_empty_password_is_rejected(self, secure_client):
        assert sign_in(secure_client, "").status_code == 401

    def test_logout_revokes_access(self, secure_client):
        sign_in(secure_client)
        assert secure_client.get("/api/config", headers=FETCH).status_code == 200
        assert secure_client.post("/logout").status_code == 303
        assert secure_client.get("/api/config", headers=FETCH).status_code == 401

    def test_signed_in_user_visiting_login_is_sent_onward(self, secure_client):
        sign_in(secure_client)
        response = secure_client.get("/login")
        assert response.status_code == 303
        assert response.headers["location"] == "/"

    def test_full_flow_reaches_the_app(self, secure_client):
        sign_in(secure_client)
        response = secure_client.get("/")
        assert response.status_code == 200
        assert "voicedecode" in response.text


class TestOpenRedirect:
    """?next= must never send a user off-site after login."""

    @pytest.mark.parametrize(
        "raw",
        [
            "//evil.example.com",
            "https://evil.example.com",
            "http://evil",
            "javascript:alert(1)",
            "",
        ],
    )
    def test_offsite_targets_are_discarded(self, raw):
        assert safe_next_path(raw) == "/"

    def test_local_paths_are_kept(self):
        assert safe_next_path("/jobs") == "/jobs"

    def test_login_does_not_redirect_offsite(self, secure_client):
        response = secure_client.post(
            "/login", data={"password": PASSWORD}, params={"next": "//evil.example.com"}
        )
        assert response.headers["location"] == "/"


class TestThrottle:
    def test_locks_out_after_repeated_failures(self):
        throttle = LoginThrottle(max_attempts=3, window=600)
        for _ in range(3):
            throttle.check("10.0.0.1")  # still allowed
            throttle.record_failure("10.0.0.1")
        with pytest.raises(LoginThrottled):
            throttle.check("10.0.0.1")

    def test_lockout_is_per_ip(self):
        throttle = LoginThrottle(max_attempts=2, window=600)
        for _ in range(2):
            throttle.record_failure("10.0.0.1")
        with pytest.raises(LoginThrottled):
            throttle.check("10.0.0.1")
        throttle.check("10.0.0.2")  # a different client is unaffected

    def test_success_clears_the_counter(self):
        throttle = LoginThrottle(max_attempts=3, window=600)
        throttle.record_failure("10.0.0.1")
        throttle.record_failure("10.0.0.1")
        throttle.record_success("10.0.0.1")
        throttle.record_failure("10.0.0.1")
        throttle.check("10.0.0.1")  # count restarted, so no lockout

    def test_window_expiry_forgets_failures(self):
        throttle = LoginThrottle(max_attempts=2, window=-1)  # already expired
        throttle.record_failure("10.0.0.1")
        throttle.record_failure("10.0.0.1")
        throttle.check("10.0.0.1")

    def test_endpoint_engages_the_throttle(self, secure_client):
        """The wired-up path, not just the class."""
        import voicedecode.web.app as app_module

        app_module.throttle = LoginThrottle(max_attempts=2, window=600)
        assert sign_in(secure_client, "nope").status_code == 401
        assert sign_in(secure_client, "nope").status_code == 401
        blocked = sign_in(secure_client, "nope")
        assert blocked.status_code == 401
        assert "Too many failed attempts" in blocked.text
        # Even the right password is refused while locked out.
        assert "Too many failed attempts" in sign_in(secure_client).text


class TestSecurityHeaders:
    def test_headers_are_present(self, secure_client):
        response = secure_client.get("/login")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in response.headers["content-security-policy"]

    def test_transcript_responses_are_not_cached(self, secure_client):
        sign_in(secure_client)
        assert secure_client.get("/jobs", headers=FETCH).headers["cache-control"] == "no-store"


class TestDeploymentSafety:
    """`verify_deployable` is the guard against silently serving the world."""

    def test_localhost_needs_nothing(self):
        Settings(GEMINI_API_KEY="").verify_deployable(host="127.0.0.1")
        Settings(GEMINI_API_KEY="").verify_deployable(host="localhost")

    def test_public_bind_without_a_password_is_refused(self):
        with pytest.raises(InsecureDeployment, match="VOICEDECODE_PASSWORD"):
            Settings(GEMINI_API_KEY="").verify_deployable(host="0.0.0.0")

    def test_public_bind_reports_every_problem_at_once(self):
        with pytest.raises(InsecureDeployment) as caught:
            Settings(GEMINI_API_KEY="").verify_deployable(host="203.0.113.10")
        message = str(caught.value)
        assert "VOICEDECODE_PASSWORD" in message
        assert "VOICEDECODE_SECRET_KEY" in message
        assert "VOICEDECODE_ALLOWED_HOSTS" in message

    def test_fully_configured_public_bind_is_allowed(self):
        Settings(
            GEMINI_API_KEY="k",
            VOICEDECODE_PASSWORD="pw",
            VOICEDECODE_SECRET_KEY="key",
            VOICEDECODE_ALLOWED_HOSTS="voice.example.com",
        ).verify_deployable(host="0.0.0.0")

    def test_allowed_hosts_parsing(self):
        settings = Settings(
            GEMINI_API_KEY="", VOICEDECODE_ALLOWED_HOSTS="a.example.com, b.example.com"
        )
        assert settings.allowed_host_list() == ["a.example.com", "b.example.com"]
