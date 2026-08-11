"""JSON transcript — the machine-readable output and the re-import format."""

from __future__ import annotations

import json

from voicedecode.models import Transcript


def render_json(transcript: Transcript) -> str:
    """Serialize a transcript, including the derived fields a consumer wants.

    The derived properties (speakers, languages_detected, speaking_time) are
    computed rather than stored, so they have to be added explicitly here —
    a consumer of the JSON shouldn't have to recompute them.
    """
    payload = json.loads(transcript.model_dump_json())
    payload["speakers"] = transcript.speakers
    payload["languages_detected"] = transcript.languages_detected
    payload["is_code_switching"] = transcript.is_code_switching
    payload["speaking_time"] = transcript.speaking_time()
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def load_json(raw: str) -> Transcript:
    """Read back a rendered transcript.

    Derived keys are ignored by the model (they aren't fields), so a round-trip
    through render_json/load_json is lossless for the real data.
    """
    return Transcript.model_validate_json(raw)
