"""Find the Kannada words the local TTS mispronounces, and fix them with a respelling.

The narration model reads some words wrong: `ಸಿಂಹ` comes out as `ಸಿಮ್ಹ`, `ಮಳೆ` as `ಮಾಳೆ`,
`ಕಲ್ಲುಗಳ` as `ಕನ್ನುಗಳ`. A child cannot follow that. This script closes the loop:

  1. render a line with the real engine,
  2. transcribe it with Whisper,
  3. align the heard words to the intended words,
  4. list the words that came out wrong, worst first.

`--tune WORD` then tries the respellings the pronunciation lab suggests, measures which one the
engine actually says, and prints the `pronunciation.tts` entry worth pasting into the story.

Run from ``backend/``:

    uv run python scripts/pronunciation_qa.py --story muni_and_the_lost_star --limit 8
    uv run python scripts/pronunciation_qa.py --tune ಸಿಂಹ --story lion_and_the_little_mouse
    uv run python scripts/pronunciation_qa.py --story crow_and_the_pot --json report.json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np
from scipy.signal import resample_poly

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engine.kannada_pronunciation import prepare_kannada_for_tts, pronunciation_candidates
from app.services.speech_service import LocalKannadaSpeechService
from app.services.story_repository import StoryRepository

WORD = re.compile("[\u0C80-\u0CFF]+")
CONSONANT = re.compile("[\u0C95-\u0CB9]")
STT_MODEL = "mlx-community/whisper-large-v3-turbo"

# Compared on consonants only: a long/short vowel slip is still the same word to a child,
# while ಡ heard as ಟ or an extra ಮ is a different word.
# 0.8 keeps inflections together (ಹೋದ / ಹೋದರು) while a swapped consonant (ಡ / ದ) still fails.
WORD_MATCH_THRESHOLD = 0.8
# Skeleton CER above this means the line is worth an adult's ear before it ships.
LINE_NEEDS_LISTENING = 0.25


@dataclass(frozen=True)
class WordVerdict:
    intended: str
    heard: str
    similarity: float

    @property
    def wrong(self) -> bool:
        return self.similarity < WORD_MATCH_THRESHOLD


def kannada_words(text: str) -> list[str]:
    return WORD.findall(text)


ANUSVARA = "\u0C82"
VIRAMA = "\u0CCD"
NASALS = frozenset("\u0C99\u0C9E\u0CA3\u0CA8\u0CAE")


def skeleton(word: str) -> str:
    """The consonant sounds of a word, as heard rather than as spelled.

    Two spelling facts would otherwise read as mispronunciation:
      - vowel length is written, but a child hears the same word either way;
      - an anusvara before a consonant is that consonant's nasal (`ಸಿಂಹ` is said `ಸಿಮ್ಹ`).
    So vowels and anusvara are dropped, and a nasal written before a virama-consonant pair is
    treated as part of the cluster.
    """
    # Drop virama and anusvara first: both are marks on a cluster, not sounds of their own.
    letters = [char for char in word if CONSONANT.match(char)]
    kept: list[str] = []
    for index, char in enumerate(letters):
        follows_consonant = index + 1 < len(letters)
        if char in NASALS and follows_consonant:
            continue
        kept.append(char)
    return "".join(kept)


def similarity(a: str, b: str) -> float:
    """How alike two words sound, judged on their consonant skeletons."""
    left, right = skeleton(a), skeleton(b)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def skeleton_cer(intended: str, heard: str) -> float:
    """Line-level score: how much of the consonant stream came out wrong."""
    ref = skeleton(intended)
    hyp = skeleton(heard)
    if not ref:
        return 0.0
    return round(_edit_distance(ref, hyp) / len(ref), 3)


def align_words(intended: list[str], heard: list[str]) -> list[WordVerdict]:
    """Align heard words to intended words, cheapest edit path, so drift stays in one place."""
    rows, cols = len(intended) + 1, len(heard) + 1
    cost = [[0.0] * cols for _ in range(rows)]
    step: list[list[str]] = [[""] * cols for _ in range(rows)]
    for i in range(1, rows):
        cost[i][0] = float(i)
        step[i][0] = "skip"
    for j in range(1, cols):
        cost[0][j] = float(j)
        step[0][j] = "extra"

    for i in range(1, rows):
        for j in range(1, cols):
            match = cost[i - 1][j - 1] + (1.0 - similarity(intended[i - 1], heard[j - 1]))
            skip = cost[i - 1][j] + 1.0
            extra = cost[i][j - 1] + 1.0
            best = min(match, skip, extra)
            cost[i][j] = best
            step[i][j] = "match" if best == match else ("skip" if best == skip else "extra")

    verdicts: list[WordVerdict] = []
    i, j = len(intended), len(heard)
    while i > 0:
        action = step[i][j]
        if action == "match":
            verdicts.append(WordVerdict(intended[i - 1], heard[j - 1], round(similarity(intended[i - 1], heard[j - 1]), 3)))
            i, j = i - 1, j - 1
        elif action == "skip" or j == 0:
            verdicts.append(WordVerdict(intended[i - 1], "", 0.0))
            i -= 1
        else:
            j -= 1
    verdicts.reverse()
    return verdicts


def render_line(
    speech: LocalKannadaSpeechService,
    text: str,
    voice: str,
    engine: str,
    lexicon: dict[str, str] | None,
) -> np.ndarray:
    prepared = prepare_kannada_for_tts(text, story_lexicon=lexicon)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        target = Path(handle.name)
    try:
        speech.synthesize_kannada_wav(
            text=text,
            voice=voice,
            engine=engine,
            story_lexicon=lexicon,
            output_path=target,
        )
        with wave.open(str(target), "rb") as wav:
            sr = wav.getframerate() or 16000
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if sr != 16000:
            # Whisper features assume 16kHz; rendered clips are 24kHz. Feeding
            # them raw pitches speech down by a third and garbles unrelated lines.
            from math import gcd

            divisor = gcd(16000, sr)
            samples = resample_poly(samples, 16000 // divisor, sr // divisor).astype(np.float32)
        return samples
    finally:
        target.unlink(missing_ok=True)


def transcribe(audio: np.ndarray, model: str = STT_MODEL) -> str:
    import mlx_whisper

    result = mlx_whisper.transcribe(
        audio, path_or_hf_repo=model, language="kn", condition_on_previous_text=False
    )
    return str(result.get("text", "")).strip()


def check_line(
    speech: LocalKannadaSpeechService,
    text: str,
    voice: str,
    engine: str,
    lexicon: dict[str, str] | None,
    stt_model: str = STT_MODEL,
) -> tuple[str, list[WordVerdict]]:
    audio = render_line(speech, text, voice, engine, lexicon)
    heard = transcribe(audio, stt_model)
    return heard, align_words(kannada_words(text), kannada_words(heard))


def tune_word(
    speech: LocalKannadaSpeechService,
    sentence: str,
    word: str,
    voice: str,
    engine: str,
    candidates: list[str] | None = None,
    stt_model: str = STT_MODEL,
) -> list[tuple[str, float, str]]:
    """Try every respelling candidate in the sentence and say which one the engine actually says."""
    measured: list[tuple[str, float, str]] = []
    for candidate in [word, *(candidates if candidates is not None else pronunciation_candidates(word))]:
        prepared = prepare_kannada_for_tts(sentence, story_lexicon={word: candidate})
        audio = render_line(speech, sentence, voice, engine, {word: candidate})
        heard = transcribe(audio, stt_model)
        verdict = next(
            (v for v in align_words(kannada_words(prepared), kannada_words(heard)) if v.intended == candidate),
            None,
        )
        score = verdict.similarity if verdict else 0.0
        measured.append((candidate, round(score, 3), heard))
    return sorted(measured, key=lambda row: row[1], reverse=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure and fix Kannada TTS pronunciation per story.")
    parser.add_argument("--content-dir", type=Path, default=BACKEND_ROOT.parent / "content")
    parser.add_argument("--story", action="append", help="Story id (repeatable); default all stories")
    parser.add_argument("--voice", choices=("female", "male"), default="female")
    parser.add_argument("--engine", choices=("mms-tts-kan", "svara"), default="mms-tts-kan")
    parser.add_argument(
        "--stt-model",
        default=STT_MODEL,
        help="MLX Whisper checkpoint that listens back; compare recognizers on the same clips",
    )
    parser.add_argument("--limit", type=int, default=6, help="Lines to check per story")
    parser.add_argument("--tune", help="Word to respell and measure")
    parser.add_argument("--tune-sentence", help="Sentence carrying the word for --tune")
    parser.add_argument(
        "--candidates",
        help="Comma-separated respellings to test instead of the generated ones, e.g. ಡಾಲೀ,ಡಾ ಲೀ",
    )
    parser.add_argument("--json", type=Path, help="Write the full report here")
    args = parser.parse_args(argv)

    repo = StoryRepository(args.content_dir)
    available = [summary.storyId for summary in repo.list_summaries()]
    unknown = [story_id for story_id in (args.story or []) if story_id not in available]
    if unknown:
        raise SystemExit(f"Unknown story id(s): {', '.join(unknown)}. Available: {', '.join(available)}")
    selected = args.story or available

    speech = LocalKannadaSpeechService(cache_dir=Path(tempfile.gettempdir()) / "pronunciation_qa", content_dir=args.content_dir)

    if args.tune:
        story, locale = repo.get_story(selected[0], "kn-IN")
        sentence = args.tune_sentence
        if not sentence:
            sentence = next(
                (locale.resolve_key(beat.textKey) for beat in story.beats if args.tune in locale.resolve_key(beat.textKey)),
                f"ಇದು {args.tune}.",
            )
        print(f"tuning {args.tune!r} in: {sentence}")
        chosen = [part.strip() for part in args.candidates.split(",") if part.strip()] if args.candidates else None
        rows = tune_word(
            speech, sentence, args.tune, args.voice, args.engine, chosen, args.stt_model
        )
        for candidate, score, heard in rows:
            print(f"  {score:.3f}  {candidate}   (heard: {heard})")
        best, score, _ = rows[0]
        if best == args.tune or score < 0.9:
            print(f"\nNo respelling beat the original clearly; best was {best!r} at {score:.3f}.")
        else:
            print(f"\nBest respelling: {args.tune}: {best}   ({score:.3f})")
        return 0

    report: dict[str, list[dict]] = {}
    bad_words: dict[str, int] = {}
    for story_id in selected:
        story, locale = repo.get_story(story_id, "kn-IN")
        lines = []
        narrated = [beat for beat in story.beats if locale.resolve_key(beat.textKey).strip()]
        step = max(1, len(narrated) // args.limit) if args.limit < len(narrated) else 1
        sampled = narrated[::step][: args.limit]
        for beat in sampled:
            text = locale.resolve_key(beat.textKey)
            heard, verdicts = check_line(
                speech, text, args.voice, args.engine, locale.tts_lexicon(), args.stt_model
            )
            wrong = [v for v in verdicts if v.wrong]
            score = skeleton_cer(text, heard)
            for verdict in wrong:
                bad_words[verdict.intended] = bad_words.get(verdict.intended, 0) + 1
            lines.append(
                {
                    "beat": beat.id,
                    "text": text,
                    "heard": heard,
                    "skeletonCer": score,
                    "needsListening": score > LINE_NEEDS_LISTENING,
                    "wrong": [{"intended": v.intended, "heard": v.heard, "score": v.similarity} for v in wrong],
                }
            )
            flag = "LISTEN" if score > LINE_NEEDS_LISTENING else "ok"
            print(f"{story_id}/{beat.id}: consonant error {score:.2f} ({flag})")
            for verdict in wrong[:4]:
                print(f"    said {verdict.heard or '(nothing)'} for {verdict.intended} ({verdict.similarity:.2f})")
        report[story_id] = lines

    print("\nWords the engine gets wrong most often:")
    for word, count in sorted(bad_words.items(), key=lambda item: (-item[1], item[0]))[:12]:
        print(f"  {count}x  {word}")

    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"\nreport written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
