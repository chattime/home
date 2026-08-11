"""Response cache. This is the difference between iterating cheaply and re-paying
for transcription on every run, so its invalidation rules are worth pinning."""

from __future__ import annotations

from voicedecode.cache import ResponseCache


def make_key(cache: ResponseCache, **overrides) -> str:
    params = {
        "audio_sha256": "a" * 64,
        "provider": "gemini",
        "model": "gemini-3.5-flash",
        "prompt_version": "v1",
    }
    params.update(overrides)
    return cache.key(**params)


def test_round_trip(tmp_path):
    cache = ResponseCache(tmp_path)
    key = make_key(cache)
    assert cache.get(key) is None
    cache.put(key, {"segments": [{"text": "hello"}]})
    assert cache.get(key) == {"segments": [{"text": "hello"}]}


def test_different_audio_is_a_different_entry(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put(make_key(cache), {"v": 1})
    assert cache.get(make_key(cache, audio_sha256="b" * 64)) is None


def test_changing_the_prompt_invalidates(tmp_path):
    """A changed prompt must not reuse a response produced by the old one."""
    cache = ResponseCache(tmp_path)
    cache.put(make_key(cache), {"v": 1})
    assert cache.get(make_key(cache, prompt_version="v2")) is None


def test_changing_the_model_invalidates(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put(make_key(cache), {"v": 1})
    assert cache.get(make_key(cache, model="gemini-3.6-flash")) is None


def test_disabled_cache_never_reads_or_writes(tmp_path):
    cache = ResponseCache(tmp_path, enabled=False)
    key = make_key(cache)
    cache.put(key, {"v": 1})
    assert cache.get(key) is None
    assert not list(tmp_path.glob("*.json"))


def test_model_names_with_slashes_are_safe_filenames(tmp_path):
    """Some providers use "models/name"; that must not create a subdirectory."""
    cache = ResponseCache(tmp_path)
    key = make_key(cache, model="models/gemini-3.5-flash")
    cache.put(key, {"v": 1})
    assert cache.get(key) == {"v": 1}
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_corrupt_entry_reads_as_a_miss(tmp_path):
    """A truncated write shouldn't be a hard failure — just re-fetch."""
    cache = ResponseCache(tmp_path)
    key = make_key(cache)
    cache.put(key, {"v": 1})
    corrupted = next(tmp_path.glob("*.json"))
    corrupted.write_text("{not json", encoding="utf-8")
    assert cache.get(key) is None


def test_writes_leave_no_temp_files(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put(make_key(cache), {"v": 1})
    assert not list(tmp_path.glob("*.tmp"))


def test_clear_reports_how_many_it_removed(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put(make_key(cache), {"v": 1})
    cache.put(make_key(cache, audio_sha256="c" * 64), {"v": 2})
    assert cache.clear() == 2
    assert cache.clear() == 0
