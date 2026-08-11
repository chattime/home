"""Transcript persistence and retention."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from voicedecode.render.markdown import demo_transcript
from voicedecode.web.store import TranscriptArchive


@pytest.fixture
def archive(tmp_path) -> TranscriptArchive:
    return TranscriptArchive(tmp_path / "data", retention_days=30)


class TestRoundTrip:
    def test_saved_transcript_loads_back_intact(self, archive):
        original = demo_transcript()
        archive.save("abc123", original, filename="meeting.m4a", owner="sid-1")

        loaded = archive.load_all()
        assert len(loaded) == 1
        meta, transcript = loaded[0]
        assert meta["id"] == "abc123"
        assert meta["filename"] == "meeting.m4a"
        assert meta["owner"] == "sid-1"
        assert len(transcript.segments) == len(original.segments)

    def test_preserves_cjk_and_language_tags(self, archive):
        """The whole point of the app must survive a save/load cycle."""
        archive.save("abc123", demo_transcript(), filename="m.m4a")
        _, transcript = archive.load_all()[0]
        assert any("我觉得" in segment.text for segment in transcript.segments)
        assert "yue" in transcript.languages_detected
        assert transcript.is_code_switching

    def test_preserves_the_summary(self, archive):
        archive.save("abc123", demo_transcript(), filename="m.m4a")
        _, transcript = archive.load_all()[0]
        assert transcript.summary is not None
        assert transcript.summary.action_items[0].owner == "Ahmad"

    def test_newest_first(self, archive):
        now = datetime.now(UTC)
        archive.save(
            "older", demo_transcript(), filename="a.m4a", created_at=now - timedelta(days=2)
        )
        archive.save("newer", demo_transcript(), filename="b.m4a", created_at=now)
        assert [meta["id"] for meta, _ in archive.load_all()] == ["newer", "older"]

    def test_empty_directory_is_not_an_error(self, archive):
        assert archive.load_all() == []

    def test_writes_leave_no_temp_files(self, archive):
        archive.save("abc123", demo_transcript(), filename="m.m4a")
        assert not list(archive.directory.glob("*.tmp"))


class TestDelete:
    def test_removes_both_files(self, archive):
        archive.save("abc123", demo_transcript(), filename="m.m4a")
        assert archive.delete("abc123") is True
        assert archive.load_all() == []
        assert not list(archive.directory.glob("*.json"))

    def test_deleting_a_missing_entry_reports_false(self, archive):
        assert archive.delete("nothinghere") is False


class TestRetention:
    def test_removes_entries_past_the_window(self, archive):
        now = datetime.now(UTC)
        archive.save(
            "old", demo_transcript(), filename="a.m4a", created_at=now - timedelta(days=45)
        )
        archive.save("new", demo_transcript(), filename="b.m4a", created_at=now)

        assert archive.sweep() == 1
        assert [meta["id"] for meta, _ in archive.load_all()] == ["new"]

    def test_keeps_entries_inside_the_window(self, archive):
        created = datetime.now(UTC) - timedelta(days=29)
        archive.save("recent", demo_transcript(), filename="a.m4a", created_at=created)
        assert archive.sweep() == 0
        assert len(archive.load_all()) == 1

    def test_zero_days_disables_the_sweep(self, tmp_path):
        """An explicit opt-out must not silently delete everything."""
        archive = TranscriptArchive(tmp_path / "data", retention_days=0)
        archive.save(
            "ancient",
            demo_transcript(),
            filename="a.m4a",
            created_at=datetime.now(UTC) - timedelta(days=9999),
        )
        assert archive.sweep() == 0
        assert len(archive.load_all()) == 1

    def test_sweep_on_a_missing_directory_is_safe(self, tmp_path):
        assert TranscriptArchive(tmp_path / "never-created").sweep() == 0


class TestResilience:
    def test_a_corrupt_transcript_is_skipped_not_fatal(self, archive):
        """One bad file must not take the service down at startup."""
        archive.save("good", demo_transcript(), filename="a.m4a")
        archive.save("bad", demo_transcript(), filename="b.m4a")
        (archive.directory / "bad.transcript.json").write_text("{truncated", encoding="utf-8")

        loaded = archive.load_all()
        assert [meta["id"] for meta, _ in loaded] == ["good"]

    def test_missing_metadata_falls_back_to_the_transcript(self, archive):
        archive.save("abc123", demo_transcript(), filename="meeting.m4a")
        (archive.directory / "abc123.meta.json").unlink()

        meta, transcript = archive.load_all()[0]
        assert meta["id"] == "abc123"
        assert meta["filename"] == transcript.source

    def test_corrupt_metadata_is_ignored(self, archive):
        archive.save("abc123", demo_transcript(), filename="meeting.m4a")
        (archive.directory / "abc123.meta.json").write_text("nonsense", encoding="utf-8")
        meta, _ = archive.load_all()[0]
        assert meta["id"] == "abc123"


class TestPathSafety:
    """Job ids are server-generated, but a path is never built from raw input."""

    @pytest.mark.parametrize("job_id", ["../escape", "a/b", "..", "with space", "semi;colon", ""])
    def test_rejects_unsafe_ids(self, archive, job_id):
        with pytest.raises(ValueError, match="Invalid job id"):
            archive.save(job_id, demo_transcript(), filename="m.m4a")

    def test_accepts_normal_ids(self, archive):
        archive.save("a1b2c3-d4_e5", demo_transcript(), filename="m.m4a")
        assert len(archive.load_all()) == 1

    def test_files_stay_inside_the_directory(self, archive):
        archive.save("abc123", demo_transcript(), filename="m.m4a")
        for path in archive.directory.glob("*"):
            assert path.parent == archive.directory


class TestJobStoreIntegration:
    def test_finished_jobs_survive_a_restart(self, tmp_path, monkeypatch):
        """The behaviour the persistence exists for."""
        from voicedecode.config import Settings
        from voicedecode.web.jobs import JobStore

        settings = Settings(GEMINI_API_KEY="", VOICEDECODE_DATA_DIR=str(tmp_path / "data"))

        first = JobStore(settings)
        job = first.add_completed(demo_transcript(), filename="meeting.m4a", persist=True)

        # A fresh store stands in for a restarted process.
        second = JobStore(settings)
        assert second.get(job.id) is None
        assert second.restore() == 1

        recovered = second.get(job.id)
        assert recovered is not None
        assert recovered.status == "done"
        assert recovered.filename == "meeting.m4a"
        assert recovered.transcript is not None
        assert len(recovered.transcript.segments) == 6

    def test_demo_jobs_are_not_persisted_by_default(self, tmp_path):
        """The sample is regenerable; it shouldn't clutter the archive."""
        from voicedecode.config import Settings
        from voicedecode.web.jobs import JobStore

        settings = Settings(GEMINI_API_KEY="", VOICEDECODE_DATA_DIR=str(tmp_path / "data"))
        store = JobStore(settings)
        store.add_completed(demo_transcript(), filename="demo_meeting.m4a")
        assert store.archive.load_all() == []

    def test_active_count_scopes_to_one_owner(self, tmp_path):
        from voicedecode.config import Settings
        from voicedecode.web.jobs import Job, JobStore

        settings = Settings(GEMINI_API_KEY="", VOICEDECODE_DATA_DIR=str(tmp_path / "data"))
        store = JobStore(settings)
        store._jobs["a"] = Job(id="a", filename="1.mp3", owner="sid-1", status="running")
        store._jobs["b"] = Job(id="b", filename="2.mp3", owner="sid-1", status="queued")
        store._jobs["c"] = Job(id="c", filename="3.mp3", owner="sid-2", status="running")
        store._jobs["d"] = Job(id="d", filename="4.mp3", owner="sid-1", status="done")

        assert store.active_count("sid-1") == 2  # done doesn't count
        assert store.active_count("sid-2") == 1
        assert store.active_count("nobody") == 0

    def test_delete_removes_from_memory_and_disk(self, tmp_path):
        from voicedecode.config import Settings
        from voicedecode.web.jobs import JobStore

        settings = Settings(GEMINI_API_KEY="", VOICEDECODE_DATA_DIR=str(tmp_path / "data"))
        store = JobStore(settings)
        job = store.add_completed(demo_transcript(), filename="m.m4a", persist=True)

        assert store.delete(job.id) is True
        assert store.get(job.id) is None
        assert store.archive.load_all() == []
