"""On-disk cache for provider responses.

Transcription is the expensive stage. Without this, every iteration on a
translation or summary prompt re-pays to transcribe the whole meeting — which
during development is most of the cost. Keying on the normalized audio hash plus
the provider, model, and a prompt version means changing a prompt correctly
invalidates only what it should.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ResponseCache:
    def __init__(self, directory: Path, *, enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.enabled = enabled

    def key(self, *, audio_sha256: str, provider: str, model: str, prompt_version: str) -> str:
        return f"{provider}.{model}.{prompt_version}.{audio_sha256[:32]}"

    def _path(self, key: str) -> Path:
        # Slashes appear in model names on some providers.
        return self.directory / f"{key.replace('/', '_')}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A corrupt or truncated entry is not worth failing over — treat it
            # as a miss and let it be overwritten.
            return None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        # Write via a temp file so an interrupted write can't leave a half-parsed
        # entry that looks valid.
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)

    def clear(self) -> int:
        """Delete all entries. Returns how many were removed."""
        if not self.directory.exists():
            return 0
        removed = 0
        for path in self.directory.glob("*.json"):
            path.unlink()
            removed += 1
        return removed
