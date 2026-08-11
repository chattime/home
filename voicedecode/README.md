# voicedecode

Meeting transcription for recordings where people switch language mid-sentence —
Malaysian English, Bahasa Malaysia, Mandarin, and Cantonese.

Produces a transcript with **speaker labels**, **per-segment language tags**,
**English translation alongside each non-English segment**, and a **summary with
decisions and action items**. Web UI first, CLI for scripting.

## Why this exists

Off-the-shelf transcription assumes one language per utterance. A Malaysian
meeting doesn't work that way:

> "Can you *hantar* the report by Friday, then we 讲 about the budget."

Whisper-family models are structurally worse here — they commit to a single
language per ~30 second window, so a mid-sentence switch is either dropped or
hallucinated into the wrong language.

**The approach:** send the audio to an audio-native model and get transcription,
speaker labels, language tags, and translation back from one pass. Deciding that
*hantar* is Malay inside an otherwise-English clause needs the acoustics and
language competence at the same time. A separate text-only language-ID pass runs
after the audio is gone; a plain ASR model never had the language competence. Doing
it in one pass is what makes Manglish work.

## Setup

```bash
cd voicedecode
uv sync
cp .env.example .env      # then add your GEMINI_API_KEY
```

Get a key at <https://aistudio.google.com/apikey>. No system ffmpeg is needed —
it ships as a Python wheel, so `uv sync` is enough.

Check which models your key can reach, since this varies by account:

```bash
uv run voicedecode models
```

If the configured model isn't listed, set `VOICEDECODE_MODEL` in `.env`.

## Web UI

```bash
uv run voicedecode serve            # http://127.0.0.1:8000
```

Drag a recording in, watch progress, read the result. Toggle between original /
English / both, and download as `.md`, `.json`, `.srt`, or `.vtt`.

**No key yet?** Click **View sample** to see the interface rendered with a built-in
code-switching example. Nothing hits the network.

## CLI

```bash
# Transcribe (format inferred from the output extension)
uv run voicedecode transcribe meeting.m4a -o minutes.md

# Other formats
uv run voicedecode transcribe meeting.m4a -o meeting.json
uv run voicedecode transcribe meeting.m4a -o meeting.srt

# Faster / cheaper passes
uv run voicedecode transcribe meeting.m4a --no-summary --no-translate

# Re-render a saved transcript into another format — no API call
uv run voicedecode render meeting.json -o meeting.srt

# See the built-in sample, offline
uv run voicedecode demo
```

## How it works

```
audio file
  ↓  audio.py        normalize to 16 kHz mono MP3 (bundled ffmpeg)
  ↓  chunking.py     long meetings split on silence, with overlap
  ↓  providers/      one audio-native call: transcribe + diarize + tag + translate
  ↓  cache.py        response cached by audio hash + model + prompt version
  ↓  stages/         only the stages the provider didn't already cover
  ↓  render/         markdown · json · srt · vtt
```

The pipeline asks each provider what it already did (`Capabilities`) and runs only
the missing stages. So a one-call audio-native provider and a plain ASR provider go
through the same code and produce the same output shape — which is what keeps the
provider layer genuinely pluggable.

### Things worth knowing

- **Transcription responses are cached** under `.voicedecode-cache/`, keyed on the
  normalized audio hash plus model and prompt version. Iterating on a summary
  prompt therefore doesn't re-pay to transcribe the meeting. `voicedecode
  clear-cache` empties it; `VOICEDECODE_NO_CACHE=1` bypasses it.
- **Long meetings are chunked**, and speaker identity is reconciled across chunk
  boundaries using the overlap. Without that, a 3-person meeting split into 4 parts
  reports a dozen speakers.
- **Mandarin vs Cantonese** is checked locally after transcription: models default
  to Mandarin for Chinese text, so segments containing 係/唔/嘅/咗 are re-tagged
  Cantonese without another API call.
- **Web job state is in-process** and lost on restart. Deliberate for a single-user
  tool — a finished transcript should be downloaded, not left on the server.
- **Uploaded audio is deleted** as soon as transcription finishes.

## Configuration

All optional except the key. Set in `.env` or the environment.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | **Required.** |
| `VOICEDECODE_MODEL` | `gemini-3.5-flash` | Which model to use. |
| `VOICEDECODE_CACHE_DIR` | `.voicedecode-cache` | Where responses are cached. |
| `VOICEDECODE_NO_CACHE` | `0` | Set `1` to always call the API. |
| `VOICEDECODE_CHUNK_THRESHOLD_SECONDS` | `1800` | Split recordings longer than this. |
| `VOICEDECODE_INLINE_LIMIT_BYTES` | `15000000` | Above this, upload via the Files API. |

## Development

```bash
uv run pytest -q          # 88 tests, fully offline — no key, no network
uv run ruff check .
```

Unit tests run against canned provider responses in `tests/fixtures/`, so the suite
is deterministic and free. The fixture deliberately contains the messy real-world
cases: free-form language names, Cantonese mislabelled as Mandarin, reversed
timestamps, and whitespace-only segments.

## Privacy

Audio is uploaded to Google's Gemini API for transcription. Don't use this for
meetings you can't send to a third-party service. A fully local path would need a
GPU and would be substantially worse at code-switching — that tradeoff was made
deliberately, not by accident.
