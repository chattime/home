"""Web API behaviour. No network and no API key — nothing here reaches a provider."""

from __future__ import annotations

import io
import json

import pytest

pytest.importorskip("httpx", reason="fastapi TestClient needs httpx")

from fastapi.testclient import TestClient  # noqa: E402

from voicedecode.web.app import app  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_healthz(client):
    assert client.get("/healthz").text == "ok"


def test_index_serves_the_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "voicedecode" in response.text
    assert "<script>" in response.text


def test_config_reports_key_state_and_formats(client):
    payload = client.get("/api/config").json()
    assert "has_api_key" in payload
    assert "md" in payload["formats"]
    assert payload["max_upload_mb"] > 0
    assert ".m4a" in payload["allowed_extensions"]


class TestUploadValidation:
    """Rejections must happen before a job is created, not during it."""

    def test_rejects_unsupported_extension(self, client):
        response = client.post(
            "/jobs", files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
        )
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_rejects_empty_file(self, client):
        response = client.post(
            "/jobs", files={"file": ("empty.mp3", io.BytesIO(b""), "audio/mpeg")}
        )
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()


class TestDemoJob:
    """The demo path is how the UI is usable without a key."""

    def test_creates_a_finished_job(self, client):
        created = client.post("/jobs/demo").json()
        assert created["status"] == "done"

        job = client.get(f"/jobs/{created['job_id']}").json()
        assert job["status"] == "done"
        transcript = job["transcript"]
        assert len(transcript["segments"]) == 6
        assert transcript["is_code_switching"] is True

    def test_resolves_language_display_names_server_side(self, client):
        created = client.post("/jobs/demo").json()
        transcript = client.get(f"/jobs/{created['job_id']}").json()["transcript"]
        names = {segment["language_name"] for segment in transcript["segments"]}
        # The vocabulary is defined once, in models.py — not in JavaScript.
        assert "Cantonese" in names
        assert "Malaysian English" in names

    @pytest.mark.parametrize("fmt", ["md", "json", "srt", "vtt"])
    def test_downloads_in_every_format(self, client, fmt):
        created = client.post("/jobs/demo").json()
        response = client.get(f"/jobs/{created['job_id']}/download", params={"fmt": fmt})
        assert response.status_code == 200
        assert response.text.strip()
        if fmt == "json":
            json.loads(response.text)

    def test_rejects_an_unknown_download_format(self, client):
        created = client.post("/jobs/demo").json()
        response = client.get(f"/jobs/{created['job_id']}/download", params={"fmt": "pdf"})
        assert response.status_code == 400


def test_unknown_job_is_404(client):
    assert client.get("/jobs/doesnotexist").status_code == 404


def test_download_before_completion_is_409(client, monkeypatch):
    """A queued job has no transcript yet; that's a conflict, not a 404."""
    from voicedecode.web import app as web_app
    from voicedecode.web.jobs import Job

    pending = Job(id="pending123", filename="x.mp3", status="queued")
    monkeypatch.setattr(web_app.store, "get", lambda job_id: pending)

    response = client.get(f"/jobs/{pending.id}/download")
    assert response.status_code == 409
    assert "queued" in response.json()["detail"]
