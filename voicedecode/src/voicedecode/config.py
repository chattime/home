"""Settings, loaded from the environment or a local .env file."""

from __future__ import annotations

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

    def require_api_key(self) -> str:
        if not self.gemini_api_key:
            raise MissingAPIKey(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
                "(get one at https://aistudio.google.com/apikey), or export GEMINI_API_KEY."
            )
        return self.gemini_api_key


class MissingAPIKey(RuntimeError):
    """Raised when an operation needs a key and none is configured."""


def load_settings() -> Settings:
    return Settings()
