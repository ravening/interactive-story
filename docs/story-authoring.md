# Authoring a Kannada story

Everything a story needs lives in one folder under `content/stories/`. No code changes: the
backend discovers any folder that has a `story.yaml` and a locale file, and `/content` is
mounted statically so the art and audio are served as-is.

Start by copying `content/stories/_template/` to `content/stories/<new_story_id>/`. Folders
whose name starts with `_` are treated as templates and drafts; they are loaded by the
validator with `--include-drafts` and never appear in the kid library.

---

## 1. Folder layout

```
content/stories/<story_id>/
├── story.yaml            beat graph
├── kn-IN.yaml            Kannada text, answer patterns, pronunciation, feedback
├── illustrations/        cover + scene SVGs + option icons
└── audio/kn-IN/
    ├── female/           committed to git
    └── male/             generated locally, gitignored
```

`<story_id>` must equal `storyId` in `story.yaml` and use snake_case.

## 2. `story.yaml`

```yaml
storyId: crow_and_the_pot
defaultLanguage: kn-IN
supportedLanguages: [kn-IN]
ageRange: [4, 7]
estimatedDurationMinutes: 9
characters:
  - id: crow
    nameKey: characters.crow
startBeatId: intro
beats: [...]
```

| Field | Rule |
|---|---|
| `storyId` | snake_case, same as the folder name |
| `defaultLanguage` | must also appear in `supportedLanguages` |
| `ageRange` | two ints, youngest first |
| `estimatedDurationMinutes` | 1–30; 8–10 for a new title, 16–24 for Muni's length |
| `characters[].nameKey` | must resolve in the locale file |
| `startBeatId` | must be the id of a real beat |

### Beats

Every beat needs `id`, `type`, `illustration`, `textKey`. `hintKey`, `audioKey`, `sfx`,
`interaction`, `transitions` and `reward` are optional.

```yaml
- id: gate_sound
  type: sound_prompt
  illustration: illustrations/wooden_gate.svg
  textKey: beats.gate_sound.prompt
  hintKey: beats.gate_sound.hint
  audioKey: audio/kn-IN/gate_sound.wav
  sfx: gate_open
  interaction:
    mode: sound_or_speech
    expectedSoundEvent: clap
    minSoundCount: 1
    maxAttempts: 3
    quickChoices:
      - id: click_click
        labelKey: beats.gate_sound.choices.click_click
  transitions:
    onSuccess: gate_opens
    onMaxAttempts: gate_help
```

Beat types and what each needs:

| Type | Interaction | Transitions |
|---|---|---|
| `narration` | none | `next` |
| `choice` | `options[]` with `id`, `labelKey`, optional `illustration`, `setVariable` | `branches` keyed by option id, plus `onMaxAttempts` |
| `sound_prompt` | `expectedSoundEvent` and/or `quickChoices` | `onSuccess`, `onMaxAttempts` |
| `movement_prompt` | `targetId` and `requiredTaps` | `onSuccess`, `onMaxAttempts` |
| `counting` | `expectedNumber`, `maxAttempts`, `quickChoices` | `onSuccess`, `onMaxAttempts` |
| `speech_question` | `quickChoices` as the keyboard fallback | `onSuccess`, `onMaxAttempts` |
| `ending` | none | none, and it carries `reward` |

Rules the validator enforces:

- every transition target exists, `startBeatId` is a beat, at least one `ending` exists;
- every beat is reachable from `startBeatId` and every non-ending beat has an exit;
- every interactive beat defines `onMaxAttempts` (a stuck child still moves on) and
  `onSuccess` or `branches`;
- `maxAttempts` is at least 1 (above 5 is a warning);
- spoken text stays plain (warnings): at most 22 words per beat, no word longer than 13 letters,
  no written-register words from the blocklist in `validate_stories.py`;
- `counting` needs `expectedNumber`, `sound_prompt` needs `expectedSoundEvent` or
  `quickChoices`;
- every illustration and audio key points to a file that exists;
- `estimatedDurationMinutes` is between 1 and 30.

`sfx` is one of `sparkle`, `twinkle`, `gate_open`, `stomp`, `celebration`. New stories reuse
these; recorded sound is not in scope yet.

## 3. Language: how a parent talks, not how a book is written

The narration is spoken by a small TTS model to a 4–7 year old, so every line has to be short,
common and casual. This is a content rule, not a style preference: the validator warns when it
slips, and the parent pronunciation lab exists for the leftovers.

- One idea per sentence, at most ~10 words. A whole beat stays under 22 words.
- Speak the way a parent speaks at home: `ಹೋಗೋಣ`, `ಬನ್ನಿ`, `ನೋಡು`, `ಸರಿ`, `ಚೆನ್ನಾಗಿದೆ`,
  `ಬೇಗ`, `ಜೊತೆ`, `ಸಹಾಯ`, `ಪ್ರಯತ್ನ`, `ಸಂತೋಷ`.
- Write numbers as Kannada words (`ಮೂರು`), never digits.
- No written/literary register: `ಪರಿಶ್ರಮ`, `ಸಂಕಲ್ಪ`, `ಅವಲಂಬನೆ`, `ವಿಶೇಷವಾಗಿ`, `ಯಥಾಶಕ್ತಿ`,
  `ಸಮರ್ಥ`, `ಪ್ರಯಾಸ`, `ಸಂಭ್ರಮ`, `ಅಭಿವೃದ್ಧಿ`. Say the everyday thing instead.
- No long compound word. If a word is over 13 letters, split the idea into two short words.
- Character names: short, simple letters, one or two syllables where possible (`ಕಾಗಿ`, `ಚಿಣ್ಣಿ`,
  `ಮೀನಾ`). Any name with `ಟ್ವ`, `ಕ್ಷ`, `ಜ್ಞ`, an aspirated consonant or a long vowel gets a
  `pronunciation.tts` entry.
- For every interactive beat, add the answer the way a child actually says it: the short form
  (`ದಾರಿ`), the baby word, the English word, and the romanized spelling.

**Why this matters:** the TTS model is single-speaker and reads unusual or long spellings in its
own way, and the speech recogniser mishears rare words more often than common ones. Simple,
repeated, everyday vocabulary fixes both halves of the problem at once.

## 4. `kn-IN.yaml`

```yaml
language: kn-IN
title: "ಕಾಗೆ ಮತ್ತು ನೀರಿನ ಮಡಕೆ"
subtitle: "ಒಂದು ಪುಟ್ಟ ಕಾಗೆಯ ಜಾಣತನದ ಕಥೆ"
theme: "ಜಾಣತನ ಮತ್ತು ಛಲ"

characters:
  crow: "ಪುಟ್ಟ ಕಾಗೆ ಕಾಗಿ"

pronunciation:
  tts:
    "ಕಾಗಿ": "ಕಾಗೀ"

rewards:
  clever_crow_badge:
    title: "ಜಾಣ ಗೆಳೆಯ"
    description: "ನೀನು ಕಾಗಿಗೆ ದಾರಿ ತೋರಿಸಿದಿ!"

feedback:
  retry: ["..."]
  success: ["..."]
  praise: ["ಭಲೇ! ಸರಿಯಾದ ಉತ್ತರ — {answer}!"]
  praiseAfterRetry: ["ಸೋಲದೆ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿದಿ! ಈಗ ಸರಿ — {answer}!"]
  praiseBilingual: ["ಭಲೇ! ಸರಿ! ಕನ್ನಡದಲ್ಲಿ {answer} ಅಂತ ಕರೀತಾರೆ!"]
  safetyPause: "ಒಂದು ಕ್ಷಣ ನಿಲ್ಲೋಣ. ದೊಡ್ಡವರನ್ನು ಕರೆಯೋಣ."

beats:
  gate_sound:
    prompt: "..."
    hint: "..."
    choices:
      click_click: "ಕ್ಲಿಕ್ ಕ್ಲಿಕ್!"
    acceptedPatterns: ["ಕ್ಲಿಕ್", "ಕ್ಲಿಕ್ ಕ್ಲಿಕ್", "ಟಕ್"]
    englishPatterns: ["click", "click click"]
    romanizedPatterns: ["klik", "klik klik"]
```

### The three pattern sets

This is the contract that makes the app usable by a child who mixes languages. The engine
merges all three per beat, so the same question accepts:

| Set | Written in | Example |
|---|---|---|
| `acceptedPatterns` | Kannada script | `ಹೊಳೆಯುವ ದಾರಿ` |
| `romanizedPatterns` | Latin, Kannada words | `holeyuva dari` |
| `englishPatterns` | Latin, English words | `sparkling path` |

For a `choice` beat each set is a map keyed by option id; every option must appear in all
three. For every other interactive beat each set is a flat list.

Guidance:

- 3–5 phrases per set. Include the shortest form a child actually says (`ದಾರಿ`, `path`,
  `dari`) as well as the full phrase.
- Matching tolerates aspiration and vowel-length differences and uses phonetic keys, so
  near-miss spellings still land — but add the obvious variants anyway.
- Romanized Kannada is not English: put `ಹಕ್ಕಿ` spellings in `romanizedPatterns`, `bird` in
  `englishPatterns`.
- The engine discounts any comparison that touches Latin text, so one English word cannot
  hijack a Kannada answer. Do not rely on that discount to cover a missing pattern.

### Pronunciation

`pronunciation.tts` maps the spelling a parent reads to the spelling the TTS model says
correctly. It is token-aware: a `ಟ್ವಿ` rule never rewrites `ಟ್ವಿಂಕಲ್`.

Add an entry only for a name the engine actually gets wrong — measure it, do not guess:

```bash
cd backend
uv run python scripts/pronunciation_qa.py --story <story_id>        # which lines sound wrong
uv run python scripts/pronunciation_qa.py --tune ಸಿಂಹ --story <story_id>   # which respelling works
uv run python scripts/pronunciation_qa.py --tune ಡಾಲಿ --candidates "ಡಾಲೀ,ಡ್ಡಾಲಿ"
```

The checker compares **consonant skeletons**, so a long/short vowel slip is not an error while
`ಡ` heard as `ದ` is. `ಸಿಂಹ` is said `ಸಿಮ್ಹ`: an anusvara becoming a nasal is correct, not a bug.

If no respelling fixes a name, change the name. `ಟ್ವಿಂಕಲ್` came out `ತ್ವಿನ್ಕರ್ನು` in every
variant, so the Muni firefly is now `ಚುಕ್ಕಿ`, which the engine says correctly; `ಟ್ವಿ` is kept in
`acceptedPatterns` so a child who says the old name still matches.

### Feedback and praise

`praise`, `praiseAfterRetry` and `praiseBilingual` are templates and must contain
`{answer}`; the engine fills it with the Kannada word the child matched. `praiseBilingual`
is used when the child answered in Latin script, and it teaches the Kannada word back.

All narrator and feedback text must be Kannada-only. English lives only in
`englishPatterns` and `romanizedPatterns`.

## 5. Illustrations

- Hand-written SVG, `viewBox="0 0 800 480"`, flat vector style, under 100 KB.
- One cover-quality opening scene plus four or five scenes; option cards may reuse scene art.
- Add `role="img"` and `aria-label` with a short description.
- If SMIL animation is used it still animates through `<img>`. Keep it to slow opacity or
  small transform moves; there is no per-file `prefers-reduced-motion` escape, so motion must
  stay gentle.

## 6. Audio

- `audioKey` is voice-agnostic: `audio/kn-IN/intro.wav`. The app derives
  `audio/kn-IN/female/intro.wav` and `audio/kn-IN/male/intro.wav` from it.
- Female clips are committed. Male clips are generated locally and gitignored.
- A missing clip is synthesized on demand, which is slower and hides whether a pronunciation
  fix landed. Pre-render before calling a story done.
- 24 kHz mono WAV, at least 1 s per clip.

## 7. Validate, then play

```bash
cd backend
uv run python scripts/validate_stories.py                          # everything playable
uv run python scripts/validate_stories.py --include-drafts         # plus _template
uv run python scripts/validate_stories.py --story crow_and_the_pot
uv run python scripts/pronunciation_qa.py --story crow_and_the_pot  # what a child actually hears
uv run pytest -q
```

`pronunciation_qa.py` renders each sampled line, transcribes it back with Whisper and prints the
consonant error per line; anything above 0.25 is worth an adult's ear. `--json` keeps the full
report, including the words that came out wrong.

Exit code 1 means errors; warnings never fail. Then load the app, open the story from the
library and answer one interactive beat three ways: Kannada, romanized and English.

## 8. Do-not-forget list

- [ ] Every interactive beat has all three pattern sets — a Kannada-only beat silently breaks
      the bilingual promise.
- [ ] Every interactive beat has `onSuccess`/`branches` and `onMaxAttempts`.
- [ ] Every character name is measured with `pronunciation_qa.py --tune`; an entry exists only
      when it measurably helps, and a name no respelling can fix is renamed.
- [ ] Every beat reads like a parent talking: short sentences, everyday words, no digits.
- [ ] Narration and praise stay Kannada-only.
- [ ] Both choice branches converge; no dead ends, nothing unreachable.
- [ ] Female audio rendered and committed; male audio generated, never committed.
- [ ] A parent listens to the whole story for tone before it is marked done.
