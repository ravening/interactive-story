# New Kannada Stories — Plan
### ಹೊಸ ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆಗಳ ಯೋಜನೆ — ಚಿತ್ರ, ಚಲನೆ, ಶಬ್ದ ಮತ್ತು ಧ್ವನಿಗಳು

How this project adds new Kannada children's stories, with pictures, motion, sound and voice.
All six titles, both voices, the kid-facing controls and the parent tools are built; §13 records what
shipped, how it was verified and what is deliberately out of scope.

> This document was rewritten in English for precision after an earlier machine-transliterated
> draft. Kannada titles and spoken strings are kept as Kannada. Section 13 is the status of record and
> the only place that tracks what shipped.

---

## 1. What already exists

- Six stories on disk, discovered automatically: `muni_and_the_lost_star`, `crow_and_the_pot`,
  `lion_and_the_little_mouse`, `rainy_night`, `festival_sweet`, `fish_and_the_pearl`. Each folder holds:
  - `story.yaml` — the beat graph: `id`, `type`, `illustration`, `textKey`/`hintKey`, `audioKey`, `sfx`, `interaction`, `transitions`, `reward`.
  - `kn-IN.yaml` — Kannada title/theme/characters, `pronunciation.tts`, rewards, feedback, and per-beat `acceptedPatterns` + `englishPatterns` + `romanizedPatterns`.
  - `illustrations/*.svg` — flat vector art, some with SMIL animation.
  - `audio/kn-IN/female/*.wav` — pre-rendered narration, kept in the repo (not gitignored);
    `audio/kn-IN/male/` is generated locally and gitignored. The old flat `audio/kn-IN/*.wav` layout is
    gone: Muni's stale clips were deleted and the other titles never used it.
- `StoryRepository` discovers every folder under `content/stories/` that has `story.yaml` and a locale file. Adding a story folder needs **no code change**; `/content` is mounted statically so art and audio are served as-is.
- The validator inside `StoryRepository` already enforces: known transition targets, a reachable `startBeatId`, at least one ending, and Kannada-only spoken text via `ensure_kannada_only`.
- Parent Dashboard lists all stories and stores `enabledStories`; `knownStoryIds` is reconciled at startup so a new title reaches an existing family once and a disabled title stays disabled.
- Frontend: `StoryLibrary` (cover, duration, age range), `StoryPlayer` (illustration, audio, SFX, voice/touch interaction, praise banner), `soundEngine` (WebAudio oscillator SFX plus clap/stomp detection).
- Speech: TTS `facebook/mms-tts-kan` with an ffmpeg pitch profile for the male voice, plus an optional `svara` engine with real Kannada speakers; STT `mlx-whisper` with language auto-detect and a forced-Kannada/forced-English second chance. Answer matching understands Kannada, romanized Kannada and English. `scripts/pronunciation_qa.py` measures what a child actually hears.

## 2. What is content-only and what needs code

| Work | Code change? |
|---|---|
| New story folder (`story.yaml` + `kn-IN.yaml` + illustrations + audio) | No — auto-discovered |
| Making a story appear for a family that already ran the app | No — startup reconciliation of `knownStoryIds` handles it |
| Pronouncing a new character name correctly | No — add a `pronunciation.tts` entry |
| Accepting English and romanized answers | No — add `englishPatterns` / `romanizedPatterns` |
| Recorded SFX library per story | Yes — deferred, see §13.4 |
| Per-character voice profiles (Muni/Twi/owl) | Yes — deferred, see §13.4 |
| Background music with ducking | Yes — deferred, see §13.4 |
| Lottie moments, extra animation passes | Yes — deferred, see §13.4 |

## 3. Approved story line-up

| # | Title | Theme | Age | Length | Characters | Interactions |
|---|---|---|---|---|---|---|
| 1 | ಮುನಿ ಮತ್ತು ಕಳೆದುಹೋದ ನಕ್ಷತ್ರ | nature, friendship | 4–7 | ~14 min | elephant, firefly, owl | 14 |
| 2 | ಕಾಗೆ ಮತ್ತು ನೀರಿನ ಮಡಕೆ | thinking before giving up | 4–7 | 8–10 min | crow, sparrow | 8 |
| 3 | ಸಿಂಹ ಮತ್ತು ಪುಟ್ಟ ಇಲಿ | kindness returns | 4–7 | 8–10 min | lion, mouse | 8 |
| 4 | ಮಳೆ ಬಂದ ರಾತ್ರಿ | courage, comfort | 4–6 | 8–10 min | puppy, mother dog | 7 |
| 5 | ಹಬ್ಬದ ಸಿಹಿ | sharing, family | 5–8 | 8–10 min | two siblings | 7 |
| 6 | ಮೀನು ಮತ್ತು ಮುತ್ತು | curiosity, honesty | 4–6 | 8–10 min | fish, turtle | 8 |

Shipped: Muni 46 beats / 14 interactions, the five new titles 31–32 beats / 7–8 interactions, all of the
same types. Measured female narration: Muni 6.6 min, new titles 4.2–5.9 min.

## 4. Story folder structure

```
content/stories/<story_id>/
├── story.yaml            beat graph
├── kn-IN.yaml            Kannada text, patterns, pronunciation, feedback
├── illustrations/        cover + 4–6 scene SVGs + option icons
└── audio/kn-IN/
    ├── female/           committed to git
    └── male/             generated locally, gitignored
```

Optional `sfx/` for recorded sound (deferred). `StoryRepository` validates on load and `backend/scripts/validate_stories.py` adds the structural and plain-language rules.

## 5. Illustrations

- Flat vector style, `viewBox="0 0 800 480"`, hand-written SVG, under 100 KB each.
- Five SVGs per title: one cover-quality opening scene plus four scenes; option cards reuse scene art deliberately rather than duplicating it.
- Motion inside the SVG uses SMIL, which still animates through `<img>`.
- Motion must respect `prefers-reduced-motion`.

## 6. Animation

- Today: SMIL inside SVGs (twinkle, float, ear wiggle) plus the `gentleSceneFade` CSS transition between beats.
- Adding more SMIL accents, pop/zoom variants, a confidence/starburst overlay, or Lottie moments is deferred (§13.4). None of it is required for a story to ship.

## 7. Sound

- Today: `playSfx` synthesizes tones with WebAudio (`sparkle`, `twinkle`, `gate_open`, `stomp`, `celebration`), and clap/stomp detection comes from the microphone energy path.
- Recorded bird/rain/drum/door/splash/firework files and per-story background music with narration ducking are deferred (§13.4).
- New stories reuse the existing SFX keys unless a genuinely new sound is needed.

## 8. Voices

- The TTS model has a single speaker. Female is neutral; male is the same model with an ffmpeg pitch profile (`asetrate` + `aresample` + inverse `atempo`), so clip length is preserved and only pitch moves.
- Voice is a session field (`voiceGender`), set from parent settings, default **female**. The player has a kid-facing female/male switch that changes only that session.
- Clips live at `audio/<lang>/<voice>/`. Female clips are committed; male clips are generated locally because 24 kHz WAVs are large.
- A per-story `pronunciation.tts` lexicon fixes names the model reads badly, applied before parent overrides, token-aware so `ಟ್ವಿಂಕಲ್` is never rewritten by a `ಟ್ವಿ` rule.
- Per-character voices are deferred (§13.4).

## 9. Production pipeline for one story

1. Write the Kannada script: beats, questions, acceptable answers in all three spellings.
2. Build `story.yaml` — ids, types, illustration paths, text keys, audio keys, interactions, transitions, fallbacks.
3. Build `kn-IN.yaml` — Kannada text, characters, feedback, `acceptedPatterns`, `englishPatterns`, `romanizedPatterns`, `pronunciation.tts`.
4. Draw the SVGs (cover + scenes), with SMIL where it helps.
5. Load through `StoryRepository`; run `validate_stories.py` until clean.
6. Render audio for both voices (`prerender_audio.py`); keep female, regenerate male locally.
7. Run the graph test and do a manual playthrough in all three answer spellings.
8. Restart: startup reconciliation enables it and the library shows it.
9. Update README/docs if anything about the process changed.

## 10. Phases

- **Phase A — foundation (done):** voice plumbing, two-voice TTS, pronunciation lexicon, bilingual STT, cross-script answer matching, praise.
- **Phase B — library (done):** validator and template, Muni expansion to 46 beats, five new titles, enablement migration, both voices rendered.
- **Phase C — polish (done):** mute/think button, in-player voice switch, parent pronunciation lab and voice picker, docs.
- **Phase D — deferred:** recorded SFX, background music, per-character voices, extra animation, Lottie.

## 11. Testing and quality gates

- `cd backend && uv run pytest -q` — unit, API, graph and invariant tests.
- `cd frontend && npm run build` — TypeScript and production bundle.
- Validator (`validate_stories.py`) — patterns, fallbacks, reachability, keys, durations, plain language.
- Manual playthrough per story, in both voices, answering in Kannada, romanized and English.
- Every character name checked by ear in both voices.
- Playtime within 8–10 minutes per new title and ~20 minutes for Muni, counting narration, answering and praise. Measured narration runs ~12 s per beat, so that is ~4–6 min of clips per new title and ~9–11 min for Muni.
- Accessibility: keyboard reachable controls, `aria-pressed` on toggles, `prefers-reduced-motion`.

## 12. Risks

- **STT accuracy on child speech and code-mixed answers** — mitigated by the cross-script matcher, second-chance transcription, and explicit English/romanized patterns per beat.
- **Whisper transliterating English into Kannada script** — covered by matching both scripts; tested with `ಯೆಲ್ಲೋ` → `yellow`.
- **Two voices × six stories is a long render** — mitigated by the per-story CLI, skip-if-exists and caching. Measured: 25 clips in 41 s, so a full six-story pass is a few minutes per voice.
- **Male audio bloats the repository** — mitigated by committing female only.
- **New stories never appear on an existing install** — mitigated by the `knownStoryIds` migration, tested against an existing database.
- **Content volume causes quality drift** — mitigated by the contract, validator, parent tone review per title, and shipping in waves.

---

## 13. Status — everything in this plan is implemented

### 13.1 What shipped

| Area | State | Evidence |
|---|---|---|
| Story contract, template, validator | done | `docs/story-authoring.md`, `content/stories/_template/`, `backend/scripts/validate_stories.py` |
| Muni expansion | done | 46 beats, 14 interactions, 4 new SVGs, 6.6 min of female narration |
| Five new titles | done | `crow_and_the_pot`, `lion_and_the_little_mouse`, `rainy_night`, `festival_sweet`, `fish_and_the_pearl`, 31–32 beats each |
| Enablement migration | done | `ParentSettings.knownStoryIds` + `story_enablement.reconcile_known_stories` on startup |
| Audio, both voices | done | 202 female clips (31.1 min) and 202 male clips (31.0 min), every clip 24 kHz mono and resampled from the final text |
| Graph tests | done | `scripts/story_walker.py`, `tests/test_story_graphs.py`, three spellings and every choice branch |
| Mute / think button | done | `StoryPlayer` mute control: no narration, no mic, answer controls inert, attempt not spent |
| Kid voice switch | done | `POST /api/v1/sessions/{id}/voice`, session-only, never touches parent settings |
| Parent voice picker + pronunciation lab | done | female/male radio with per-voice preview; word → three respellings → listen → pick → PIN-gated override |
| Documentation | done | README, `docs/implementation-plan-local-kannada.md`, `docs/story-authoring.md` |
| Second TTS engine | done | `ttsEngine: "svara"` (real Kannada female/male speakers) alongside the `mms-tts-kan` default, wired through settings, API, preview and `prerender_audio.py --engine` |
| Kannada-tuned recognition | done | `sttEngine: "vaani-whisper"` (ARTPARK-IISc whisper-medium-vaani-kannada, MIT) by default with MLX Whisper fallback; 24 narration + 15 answer clips: CER 0.059 vs 0.105 and 12/15 vs 9/15 branches; parent switch in the dashboard, weights via `KATHE_VAANI_DIR` |
| Pronunciation QA | done | `backend/scripts/pronunciation_qa.py`: renders real lines, transcribes back, reports consonant error per line and the words that came out wrong; `--tune` measures candidate respellings |
| Firefly renamed | done | `ಟ್ವಿಂಕಲ್` is unpronounceable by the model (`ತ್ವಿನ್ಕರ್ನು` in every respelling), so she is `ಚುಕ್ಕಿ`; her song line went from 0.42 to 0.23 consonant error, `ಟ್ವಿ` still accepted as an answer |

**Verified:** 161 backend tests pass, `npm run build` clean, 404 clips checked by width and freshness, validator reports 0 errors and 0 warnings on
all six titles (and on the draft template with `--include-drafts`), an API playthrough of `rainy_night`
in English reaches the ending with six praise lines and unlocks its badge, and a voice switch mid-story
serves `/male/` clips without changing the saved parent default.

### 13.2 Pronunciation and recognition work

The user-facing complaint — the model misreads Kannada words, the recogniser mishears children — is
addressed at four layers, not one:

1. **Plain spoken language, enforced.** Beats stay under 22 words, words under 13 letters, and a
   blocklist of written-register words is rejected with a warning. Every story was rewritten to short
   casual sentences (`ಹೋಗೋಣ`, `ನೋಡು`, `ಸರಿ`, `ಬೇಗ`) with no digits and no literary register. The
   validator is the gate, so this does not drift back.
2. **Names made easy, then respelled for the voice.** Short simple character names; a
   `pronunciation.tts` entry for every name with a cluster, aspirated consonant or long vowel
   (`ಟ್ವಿ` → `ಟ್ವೀ`, `ಮಿಣುಕು ಹುಳು` → `ಮಿನುಗು ಹುಳು`, `ಡಾಲಿ` → `ಡಾಲೀ`, `ಚಿಣ್ಣಿ` → `ಚಿನ್ನಿ`). The lexicon
   is token-aware, so `ಟ್ವಿ` never rewrites `ಟ್ವಿಂಕಲ್`.
3. **A pronunciation lab for what is left.** `POST /api/v1/speech/pronunciation-candidates` returns
   three respellings (de-aspirated, lengthened vowels, cluster split); the dashboard plays each in the
   chosen voice and saves the pick as an override that beats the story lexicon.
4. **Recognition that expects how a child talks.** Every interactive beat lists the answer in Kannada,
   romanized Kannada and English, including the short form and the baby word. Matching is
   aspiration- and vowel-length-tolerant with a cross-script key, Latin comparisons are discounted so
   English cannot hijack a Kannada answer, and a question that asks about a feeling can list that
   feeling as its answer instead of tripping the safety pause.

### 13.3 Deferred ideas (still not in scope)

Each needs its own specification before anyone builds it:

- Recorded SFX library per story (`sfx/`), replacing WebAudio tones
- Background music per story with ducking during narration
- Per-character voice profiles on top of the global female/male setting
- Extra SMIL/CSS animation passes and Lottie moments
- Theme filters in the library, per-story reward variants

### 13.4 Verification commands

```bash
cd backend && uv run pytest -q
cd backend && uv run python scripts/validate_stories.py
cd backend && uv run python scripts/validate_stories.py --include-drafts
cd backend && uv run python scripts/prerender_audio.py --voice female --dry-run
cd frontend && npm run build
```

### 13.5 Known limits

- The automated checks prove structure, language rules, audio geometry and API behaviour. They cannot
  judge how a word actually sounds: a parent still has to listen to each story in both voices once, and
  use the pronunciation lab for anything that still sounds off.
- Browser interaction (mute, voice switch, lab previews) builds cleanly and is wired end to end, but no
  browser automation runs in this environment, so it has not been clicked through by a machine.
- Male audio is reproducible but not committed; a fresh clone needs one `--voice male` run per story.

### 13.6 Three more titles, deterministic pauses, player animation

- `who_is_hiding` (35 beats), `little_train_journey` (31) and `seed_story` (32) shipped: guess-and-reveal,
  a counting train journey with a two-route junction, and raising a seed to a flower. Each keeps
  interactive beats at roughly a third or more, branches that last several beats, two badges, and
  10–13 animated SVG scenes (10+ unique illustrations per title instead of five).
- Narration rendering is sentence-segmented: each sentence renders separately and joins with a fixed
  silence (450ms `.`, 500ms `!`/`?`, 800ms `...`, before the speed stage), because VITS samples its
  own pause at `.` and sometimes produces almost none. `RENDER_PIPELINE_VERSION` is 3; all 300 clips
  were re-rendered in both voices. The validator now also warns when a story is mostly narration,
  runs narration beats in a row, or reuses one illustration for a large share of its beats.
- The pronunciation lexicon reaches inflected forms (approved Kannada endings after the stem), and
  `pronunciation_qa.py` resamples rendered 24kHz audio to 16kHz before transcribing.
- The player animates with story state: speaking zoom, listening pulse, praise star-burst, counting
  pop-ins, movement tap dots, and sound-prompt rings (all disabled under `prefers-reduced-motion`).
