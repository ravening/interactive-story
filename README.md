# ಕಥೆ ಚಿಗುರು (Story Sprout) — Local Kannada Interactive Story App

100% local, zero-cloud interactive storytelling app for children (ages 4–8) in **Kannada (`kn-IN`)**.

It runs on Apple Silicon, Windows and Linux. The machine is probed at boot and the speech stack is
picked from a small per-platform profile, so the code has no `if mac` / `if windows` branches — see
[Speech runtime](#speech-runtime-why-the-same-code-runs-everywhere).

## Key Features

- **Six Kannada stories, one folder each:** add a story by dropping a folder into
  `content/stories/` — no code change. See [`docs/story-authoring.md`](docs/story-authoring.md).
- **Bilingual answers:** the child can answer in Kannada script, romanized Kannada (`hakki`) or
  English (`bird`). Every interactive beat carries all three pattern sets.
- **Kannada-tuned recognition:** answers are read by Vaani Kannada Whisper (a Whisper-medium
  fine-tune, MIT) by default, with stock Whisper as the built-in fallback. On this project's own
  clips it made about half the errors (0.059 vs 0.105 consonant CER) and picked the right branch
  12/15 times against 9/15. The weights are 2.9 GB and live outside the repo; set
  `KATHE_VAANI_DIR` in `.env` to point at them, and unplug the drive and the app quietly falls back
  to the stock recognizer this machine can run.
- **Two voices:** `facebook/mms-tts-kan` is the single speaker; the male voice is the same model
  pitched down with `ffmpeg` (`asetrate` + `aresample` + inverse `atempo`) so clip length is
  preserved. Default is **female**. Parents pick the baseline in the dashboard; a child can switch
  voice inside the player for that one story.
- **Two TTS engines:** `mms-tts-kan` is the default and measured clearer on story lines; `svara`
  (`mlx-community/svara-tts-v1-4bit`) has a real Kannada female and male speaker and is one setting
  away for anyone who prefers its voice. `ttsEngine` in parent settings picks one; the measured
  comparison lives in
  [`docs/implementation-plan-local-kannada.md`](docs/implementation-plan-local-kannada.md#why-these-speech-models-measurements-not-preferences).
- **Praise on correct answers:** `praise` / `praiseAfterRetry` / `praiseBilingual` templates are
  rendered locally and played before the next scene, so a right answer is celebrated out loud.
- **Mute-to-think button:** a child can silence the story, think or ask a grown-up, then unmute to
  hear the question again. While muted nothing is submitted and no attempt is spent.
- **Pronunciation control:**
  - every story ships a `pronunciation.tts` lexicon for character names (`ಮಿಣುಕು ಹುಳು` →
    `ಮಿನುಗು ಹುಳು`);
  - narrators avoid long compounds and written-register Kannada (the validator warns);
  - the parent **Pronunciation Lab** suggests three clearer respellings for any word, plays each,
    and saves the chosen one as an override that always wins;
  - `scripts/pronunciation_qa.py` renders real lines, transcribes them back and reports which words
    a child would hear wrong, with `--tune` to measure candidate respellings instead of guessing.
- **Strict turn-taking:** the whole Kannada question plays with the mic closed, then the mic opens
  and waits patiently for the answer.
- **Intent engine:** full-sentence Kannada, phonetic variation, counting, choices, repeat / help /
  pause requests, and safety escalation.
- **Separate kid and parent surfaces:** a play-only kid view; a PIN-gated dashboard (default
  `1234`) for permissions, voice, wait timing, pronunciation, audio pre-rendering and activity logs.

## Stories

| Story id | Title | Age | Beats |
|---|---|---|---|
| `muni_and_the_lost_star` | ಮುನಿ ಮತ್ತು ಕಳೆದುಹೋದ ನಕ್ಷತ್ರ | 4–7 | Muni, Twi and the owl |
| `crow_and_the_pot` | ಕಾಗೆ ಮತ್ತು ನೀರಿನ ಮಡಕೆ | 4–7 | the crow and the water pot |
| `lion_and_the_little_mouse` | ಸಿಂಹ ಮತ್ತು ಪುಟ್ಟ ಇಲಿ | 4–7 | the lion and the mouse |
| `rainy_night` | ಮಳೆ ಬಂದ ರಾತ್ರಿ | 4–6 | the puppy and the thunder |
| `festival_sweet` | ಹಬ್ಬದ ಸಿಹಿ | 5–8 | a brother, a sister and a sweet |
| `fish_and_the_pearl` | ಮೀನು ಮತ್ತು ಮುತ್ತು | 4–6 | the fish and the pearl |

New stories appear for an existing family automatically: startup reconciliation enables any story
id the family has never seen and leaves a story the parent disabled switched off.

## Run locally

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Node 18+, and **`ffmpeg` on your PATH**
(microphone decoding and the male voice both shell out to it). Install ffmpeg with your platform's
package manager: `brew install ffmpeg`, `winget install Gyan.FFmpeg` or `apt install ffmpeg`.

On Windows, run `set PYTHONUTF8=1` before the backend: the validator and the tests print Kannada,
and a legacy console code page cannot encode it.

### 1. Copy the environment file

```bash
cp .env.example .env
```

`.env` is gitignored and is the only place machine-specific values belong. Every value is optional:
`KATHE_VAANI_DIR` points at the Kannada checkpoint wherever it lives, `KATHE_CONTENT_DIR` and
`KATHE_DB_PATH` move the stories and the database, `KATHE_STT_MODEL` forces a model, `KATHE_DEVICE`
forces an inference device, `KATHE_FFMPEG` points at an ffmpeg that is not on PATH. A real
environment variable always beats the file, so `KATHE_OFFLINE_ONLY=false uv run ...` still wins.

`KATHE_OFFLINE_ONLY` defaults to `true`, so a fresh machine needs its weights seeded once, with the
network allowed:

```bash
cd backend
KATHE_OFFLINE_ONLY=false uv run python -c "from transformers import VitsModel; VitsModel.from_pretrained('facebook/mms-tts-kan')"
KATHE_OFFLINE_ONLY=false uv run python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3', device='cpu', compute_type='int8')"
```

The second line is the stock recognizer on Windows and Linux; on Apple Silicon the equivalent is
`mlx-whisper`'s `mlx-community/whisper-large-v3-turbo`. `GET /api/v1/runtime/speech` says which
backend this machine resolved and whether it is available.

### 2. Start the Python FastAPI backend

```bash
cd backend
uv sync --python 3.12
uv run uvicorn app.main:app --reload --port 8080
```

### 3. Start the React + Vite frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 4. Render story audio

Female clips are committed. Male clips are generated locally and gitignored, because 24 kHz WAVs
are large:

```bash
cd backend
uv run python scripts/prerender_audio.py --voice female        # gaps only, skips existing clips
uv run python scripts/prerender_audio.py --voice male          # local only, never committed
uv run python scripts/prerender_audio.py --story rainy_night --voice both --force
```

### 5. Validate content and run the tests

```bash
cd backend
uv run pytest -q
uv run python scripts/validate_stories.py
uv run python scripts/validate_stories.py --include-drafts   # also checks content/stories/_template
cd ../frontend && npm run build
```

The validator fails on a missing pattern set, an unreachable beat, a dead end, a broken
transition, a missing illustration or clip, and an out-of-range duration. It warns when a beat is
too long or uses written-register Kannada, because that is what makes the narrator hard to follow.

## Speech runtime: why the same code runs everywhere

`sys.platform` and `platform.machine()` are read in exactly one place,
`backend/app/runtime/host.py`. Every profile under `backend/app/runtime/profiles/` declares which
hosts it claims and which backends it prefers, and the narrowest match wins:

| Profile | Claims | Recognizer order |
|---|---|---|
| `apple-silicon` | `darwin` + `arm64` | `mlx-whisper` → `faster-whisper` → `transformers-whisper` |
| `windows` | `win32`, `cygwin`, `msys` | `faster-whisper` → `transformers-whisper` |
| `generic` | anything unclaimed (Linux today) | `faster-whisper` → `transformers-whisper` |

The order is a preference, not a promise: each backend reports whether its wheels are importable
and `backend/app/services/stt/resolve()` takes the first one that runs. So a machine that matches a
profile but is missing a wheel still answers, and an Apple laptop running Python under Rosetta
(`x86_64`, no Metal) correctly falls through to the generic profile.

**Adding a platform is additive.** Support for a new system is one new file under
`profiles/` exposing a `PROFILE` object; nothing else changes, and `tests/test_runtime_profiles.py`
fails if a platform string appears anywhere else. A new recognizer is likewise one new file under
`services/stt/` exposing `BACKEND`.

Inference device and precision are capability probes, not platform checks
(`backend/app/runtime/devices.py`): CUDA if torch reports it, Metal if torch reports it, CPU
otherwise, with `KATHE_DEVICE` to override. `GET /api/v1/runtime/speech` reports what a machine
resolved — profile, backend order with availability, device — and the parent dashboard reads it, so
the UI never has to guess.

## Layout

```
backend/          FastAPI app, engine, TTS/STT services, scripts, tests
  app/runtime/    host probe, per-platform profiles, device selection
  app/services/stt/  pluggable recognizers (mlx, faster-whisper, transformers)
frontend/         React + Vite kid player and parent dashboard
content/stories/  one folder per story: story.yaml, kn-IN.yaml, illustrations/, audio/
docs/             authoring guide and plans
data/             local SQLite, settings and TTS cache (gitignored)
.env.example      every machine-specific value, with defaults
```
