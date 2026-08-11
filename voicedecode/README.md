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

## Deploying to a subdomain

The app is designed to sit behind a reverse proxy on a host you control, guarded by
a shared password. **It refuses to start** on a non-localhost address unless
`VOICEDECODE_PASSWORD`, `VOICEDECODE_SECRET_KEY`, and `VOICEDECODE_ALLOWED_HOSTS`
are all set — a deployment silently running wide open is the failure mode most worth
preventing.

### What you need first

1. A Linux host with a public IP. Transcription happens at Google, not on your box,
   so 1 vCPU / 1 GB RAM is enough.
2. A DNS **A record** pointing your subdomain at that host.
3. **Ports 80 and 443** open — 80 is required for the TLS certificate challenge.

Confirm DNS has propagated before starting, or certificate issuance will fail:

```bash
dig +short voice.sentinalogistics.com.my    # must print your server's IP
```

### Path A — fresh host (Docker + Caddy, TLS automatic)

```bash
git clone <this repo> && cd home/voicedecode
cp .env.example .env
```

Fill in `.env` — generate the secrets rather than inventing them:

```bash
openssl rand -base64 24    # -> VOICEDECODE_PASSWORD
openssl rand -hex 32       # -> VOICEDECODE_SECRET_KEY
```

Then:

```bash
docker compose up -d
docker compose logs -f caddy      # watch the certificate being issued
curl -sI https://voice.sentinalogistics.com.my   # expect 303 -> /login
```

Caddy obtains and renews the Let's Encrypt certificate itself. The app is **not**
published to the host — only Caddy can reach it, over the compose network.

### Path B — host that already serves the main site

Do not use the bundled Caddy; it would fight the existing server for ports 80/443.
Check what's running first:

```bash
sudo ss -ltnp | grep -E ':(80|443)\s'    # what owns the web ports
systemctl is-active nginx caddy apache2
```

Then run the app alone, published on localhost only. Add to the `app` service in
`docker-compose.yml`:

```yaml
    ports:
      - "127.0.0.1:8000:8000"
```

```bash
docker compose up -d app
```

And add the subdomain to your existing proxy. For nginx, `deploy/nginx-voicedecode.conf`
is a standalone vhost that touches nothing else:

```bash
sudo cp deploy/nginx-voicedecode.conf /etc/nginx/sites-available/voicedecode
sudo ln -s /etc/nginx/sites-available/voicedecode /etc/nginx/sites-enabled/
sudo certbot --nginx -d voice.sentinalogistics.com.my   # get the cert
sudo nginx -t && sudo systemctl reload nginx            # test before reloading
```

Two settings in that file are load-bearing and easy to miss if you write your own:
`client_max_body_size 500M` (nginx defaults to 1 MB, which rejects every real
recording) and `proxy_read_timeout 3600s` (the default 60s severs the connection
mid-transcription).

### Operating it

```bash
docker compose logs -f app                    # what it's doing
docker compose restart app                     # transcripts survive this
docker compose down                            # stop; volumes are kept
```

**Rotating the password:** change `VOICEDECODE_PASSWORD` in `.env`, then
`docker compose up -d app`. Existing sessions stay valid until they expire — to
force everyone out immediately, change `VOICEDECODE_SECRET_KEY` at the same time.

**Backups:** transcripts live in the `transcripts` Docker volume.

```bash
docker run --rm -v voicedecode_transcripts:/data -v "$PWD:/backup" \
  alpine tar czf /backup/transcripts.tar.gz -C /data .
```

### What protects it

| Concern | Measure |
| --- | --- |
| Unauthorized access | Shared password; every route protected by default via a global dependency with a small explicit allowlist |
| Password guessing | Constant-time comparison; per-IP lockout after 10 failures in 15 minutes |
| Quota abuse | Per-session cap on concurrent jobs (`VOICEDECODE_MAX_JOBS_PER_SESSION`) |
| Host-header probing | `VOICEDECODE_ALLOWED_HOSTS` — the app ignores requests for any other name |
| Session theft | Signed cookies, `HttpOnly`, `Secure`, `SameSite=Lax`; session rotated on login |
| Disk exhaustion | 500 MB upload cap enforced while streaming; uploads deleted after transcription |
| Data accumulation | Retention sweep deletes transcripts past `VOICEDECODE_RETENTION_DAYS` |
| XSS | Strict CSP; all transcript text escaped before insertion into the DOM |

**One thing a shared password cannot do:** separate users from each other. Everyone
who signs in is the same principal and can see every transcript in the list. That's
the right trade for a small team that already shares the meetings, and the wrong one
if you need per-person isolation — that would need named accounts.

## Configuration

All optional except the key. Set in `.env` or the environment.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | **Required.** |
| `VOICEDECODE_PASSWORD` | — | Shared web password. Required for any non-localhost bind. |
| `VOICEDECODE_SECRET_KEY` | — | Session cookie signing key. Required for any non-localhost bind. |
| `VOICEDECODE_ALLOWED_HOSTS` | `*` | Comma-separated hostnames to accept. Required for any non-localhost bind. |
| `VOICEDECODE_MODEL` | `gemini-3.5-flash` | Which model to use. |
| `VOICEDECODE_DATA_DIR` | `data` | Where transcripts are persisted. |
| `VOICEDECODE_RETENTION_DAYS` | `30` | Delete transcripts older than this. `0` disables. |
| `VOICEDECODE_MAX_JOBS_PER_SESSION` | `3` | Concurrent transcriptions per signed-in browser. |
| `VOICEDECODE_SECURE_COOKIES` | `true` | HTTPS-only cookies. Set `false` only for local HTTP testing. |
| `VOICEDECODE_CACHE_DIR` | `.voicedecode-cache` | Where responses are cached. |
| `VOICEDECODE_NO_CACHE` | `0` | Set `1` to always call the API. |
| `VOICEDECODE_CHUNK_THRESHOLD_SECONDS` | `1800` | Split recordings longer than this. |
| `VOICEDECODE_INLINE_LIMIT_BYTES` | `15000000` | Above this, upload via the Files API. |

## Development

```bash
uv run pytest -q          # 151 tests, fully offline — no key, no network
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
