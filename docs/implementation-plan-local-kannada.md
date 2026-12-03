# ಕಥೆ ಚಿಗುರು (Story Sprout) — Local Kannada-Only Implementation Plan

## Architecture Decisions (Locked)
- **Language:** 100% Kannada (`kn-IN`, warm everyday spoken Kannada / ಆಡುಭಾಷೆ) for all narration, prompts, hints, feedback, and child-facing UI.
- **Execution:** 100% local on Apple Silicon (MacBook Pro M1, 16 GB RAM). Zero cloud subscriptions or external API calls.
- **Backend:** Python 3.14 + FastAPI + Pydantic v2 + PyYAML + RapidFuzz + SQLite.
- **Frontend:** React + TypeScript + Vite + Web Audio API (sound/clap detection & sound effects).
- **Audio & AI Strategy:**
  - **Phase 1 (Current):** Deterministic Story Engine FSM, `story.yaml` + `kn-IN.yaml` separation, custom SVG illustrations, Web Audio SFX + clap/sound transient detection + touch fallbacks, local SQLite progress persistence.
  - **Phase 2 (Local Voice Loop):** Pre-rendered Kannada audio clips (AI4Bharat Indic Parler-TTS or native voice recording) + local Kannada STT (`mlx-whisper` / `IndicWhisper` gated by `silero-vad`) + strict Kannada Unicode guard (`\u0C80–\u0CFF`) + optional local Ollama fallback.

## Story Graph Schema (`story.yaml` + `kn-IN.yaml`)
- Story definitions use translation keys (`textKey`, `promptKey`, `hintKey`) in `story.yaml`, keeping all spoken strings and locale-specific `acceptedPatterns` inside `kn-IN.yaml`.
- Every interactive beat defines `maxAttempts` and a guaranteed `onMaxAttempts` / `onHelp` transition so a child can never get stuck.
- `SafetyGuard` provides `escalateSafetyConcern` which immediately halts playback and locks into a calm grown-up pause screen until a parent gate is cleared.
