# ಕಥೆ ಚಿಗುರು (Story Sprout) — Local Kannada Implementation Plan

## Architecture decisions (locked)

- **Language:** 100% Kannada (`kn-IN`) for every spoken and child-facing string, in warm everyday
  spoken Kannada (ಆಡುಭಾಷೆ), written the way a parent talks at home. English and romanized Kannada
  exist only inside answer patterns, so a child answering `bird` or `hakki` is still understood.
- **Execution:** 100% local, no cloud calls. First shipped on Apple Silicon (MacBook Pro M1,
  16 GB RAM); the runtime profile now decides the speech stack at boot, so Windows and Linux run the
  same code (see the README's speech runtime section).
- **Backend:** Python 3.12–3.13 + FastAPI + Pydantic v2 + PyYAML + RapidFuzz + SQLite.
- **Frontend:** React + TypeScript + Vite + Web Audio API (SFX, clap/stomp detection).
- **Audio & speech:**
  - TTS `facebook/mms-tts-kan` (single speaker), rendered to 24 kHz mono WAV. This is the default
    because it measured clearer than the alternative on real story lines, see below.
  - Female voice is the model's neutral voice; male is the same model pitched down with
    `ffmpeg` (`asetrate` + `aresample` + inverse `atempo`) so clip length is preserved.
  - `ttsEngine: "svara"` switches to `mlx-community/svara-tts-v1-4bit`, which has a real Kannada
    female (≈212 Hz) and male (≈110 Hz) speaker and needs no pitch shifting. It costs ~30-45 s per
    line instead of ~2 s, so the CLI can still pre-render it.
  - STT: `vaani-whisper` (ARTPARK-IISc `whisper-medium-vaani-kannada`, MIT) is the default. It is
    PyTorch, on whatever device torch reports, loaded from a local folder named by
    `KATHE_VAANI_DIR` in `.env` (default `data/models/vaani-whisper-kannada`), and falls back to the
    machine's stock Whisper whenever those weights are absent or fail to load.
  - STT fallback: whatever the runtime profile offers first — `mlx-whisper`
    (`mlx-community/whisper-large-v3-turbo`) on Apple Silicon, `faster-whisper` (CTranslate2)
    elsewhere, and stock transformers Whisper as the net. Language auto-detect, then a
    forced-Kannada / forced-English second pass only after a miss. The parent setting is named
    `stock-whisper`, so the same choice keeps working on a laptop without MLX.
  - Clips live at `content/stories/<id>/audio/kn-IN/<voice>/`. Female clips are committed and male
    clips are generated locally and gitignored.

### Why these speech models: measurements, not preferences

Twelve real beats (two per story) were rendered with both engines and transcribed back with
Whisper large-v3. Scored on **consonant-skeleton CER** — consonants carry the word, vowel-length
spelling drift does not — the smaller model won:

| Engine | Consonant CER | Mean F0 | Cost per line |
|---|---|---|---|
| `mms-tts-kan` | **0.152** | 156 Hz | ~2 s |
| `svara-tts-v1-4bit` | 0.169 | 202 Hz | ~40 s |

Both engines make real mistakes (`ನಾಯಿಮರಿ` heard as `ನಯಿಮರಿ`, `ಮಳೆ` as `ಮಾಳೆ`), so the model is
not the whole answer: `scripts/pronunciation_qa.py` finds the lines that still go wrong, and
`--tune WORD` measures candidate respellings before any of them reaches a story.

### Recognition: the same discipline, and a clear winner

24 narration clips (four per story) and 15 answer clips, each scored with the app's own intent
engine, comparing stock Whisper with a Kannada fine-tune:

| Recognizer | narration CER | consonant CER | correct branch | per clip |
|---|---|---|---|---|
| `whisper-large-v3-turbo` (MLX) | 0.119 | 0.105 | 9/15 | 2.5 s |
| `whisper-medium-vaani-kannada` (MPS) | **0.059** | **0.059** | **12/15** | 6.8 s |

The failures differ in kind: turbo answered short clips in Arabic, Cyrillic and Chinese, while the
Kannada fine-tune stayed in Kannada and landed close (`ನೀವ್` for `ನೀರು`). It is slower and needs
2.9 GB of weights, which is why it also has a fallback, but it is the recognizer to use.

## Story graph schema

- `story.yaml` holds the graph: ids, types, illustration paths, translation keys, audio keys,
  interactions, transitions and rewards.
- `kn-IN.yaml` holds every spoken string plus `acceptedPatterns`, `englishPatterns`,
  `romanizedPatterns`, `pronunciation.tts`, rewards and feedback.
- Every interactive beat defines `interaction.maxAttempts` and a `transitions.onMaxAttempts`, so a
  child can never get stuck. Choice beats reconverge.
- `validate_stories.py` enforces the contract; the graph tests walk every story in all three answer
  spellings and every choice branch.
- `SafetyGuard` escalates a worried child into a calm grown-up pause that needs the parent PIN. A
  question that *asks about* a feeling may list that feeling word as an accepted answer, and it is
  then treated as an answer instead of an escalation.

## Pronunciation and recognition strategy

The two quality problems — the model misreading a word, the recogniser mishearing a child — are
attacked on the content side first, because that is where they are cheapest to fix:

1. **Plain language:** short casual sentences, everyday vocabulary, no digits, no literary register.
   The validator warns on beats over 22 words, on words over 13 letters, and on a blocklist of
   written-register words.
2. **Short, simple character names**, with a `pronunciation.tts` entry for any name that contains a
   cluster (`ಟ್ವ`, `ಕ್ಷ`, `ಜ್ಞ`), an aspirated consonant or a long vowel. The lexicon is token-aware,
   so `ಟ್ವಿ` never rewrites `ಟ್ವಿಂಕಲ್`.
3. **Generation-time normalisation:** digits become Kannada words, dashes and quotes become gentle
   pauses, then the story lexicon, then parent overrides (parent always wins).
4. **Parent Pronunciation Lab:** any word → three candidate respellings (de-aspirated, lengthened
   vowels, cluster split) → listen to each → pick one → saved as a PIN-gated override.
5. **Recognition:** every interactive beat carries the answer in Kannada, romanized Kannada and
   English, including the short form a child actually says; matching is phonetic (aspiration and
   vowel length tolerant) with a cross-script key, and Latin comparisons are discounted so an
   English word cannot hijack a Kannada answer.

## Voice, mute and praise

- Voice is a session field. Parent settings hold the baseline (default female); the player has a
  kid-facing switch that changes only that session (`POST /api/v1/sessions/{id}/voice`).
- A **Mute to think** button stops narration and SFX, releases the microphone, hides the listening
  panel and disables every answer control, so nothing is submitted and no attempt is spent.
  Unmuting replays the question and listens again.
- A correct answer produces `praiseText` plus a locally rendered `praiseAudioUrl`, played before the
  next scene; `praiseAfterRetry` and `praiseBilingual` variants exist for a second attempt and for
  an English answer.

## Story library

Six titles under `content/stories/`, each with `story.yaml`, `kn-IN.yaml`, five illustrations and
pre-rendered female audio. `StoryRepository` discovers folders automatically and skips `_`-prefixed
drafts. `ParentSettings.knownStoryIds` is reconciled at startup: a story id the family has never
seen is enabled once, and a story the parent disabled stays disabled.

## Testing and quality gates

```bash
cd backend && uv run pytest -q
cd backend && uv run python scripts/validate_stories.py
cd backend && uv run python scripts/validate_stories.py --include-drafts
cd backend && uv run python scripts/prerender_audio.py --voice female --dry-run
cd frontend && npm run build
```

- Graph tests walk every story in Kannada, romanized and English, and every choice branch.
- The validator owns the structural and plain-language rules; tests and CI run the same code.
- Manual playthrough per story in both voices, answering three ways, plus a by-ear check of every
  character name.
