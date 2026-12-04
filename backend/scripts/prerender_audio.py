"""Render pre-recorded voice clips for every story beat.

Run from ``backend/``:

    uv run python scripts/prerender_audio.py --voice female
    uv run python scripts/prerender_audio.py --story muni_and_the_lost_star --voice both
    uv run python scripts/prerender_audio.py --voice male --force

``--engine svara`` (default) uses the Svara Kannada speakers; `--engine mms-tts-kan` falls back
to the old single-speaker model.

Female clips are committed to git; male clips are generated locally and stay gitignored.
Existing clips are skipped unless ``--force`` is given, so a re-run only fills the gaps.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import wave

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.models.story import BeatDefinition, LocaleBundle, StoryDefinition
from app.services.audio_paths import beat_audio_path
from app.services.speech_service import LocalKannadaSpeechService
from app.services.story_repository import StoryRepository

VOICES = ("female", "male")
DEFAULT_SPEED = 0.90
MIN_CLIP_BYTES = 1024


@dataclass(frozen=True)
class ClipPlan:
    story_id: str
    beat_id: str
    voice: str
    path: Path
    exists: bool


def plan_clips(
    stories: list[tuple[StoryDefinition, LocaleBundle, Path]],
    voices: tuple[str, ...],
    force: bool,
) -> list[ClipPlan]:
    """Every clip the run would render, so a dry run and the real run agree."""
    plans: list[ClipPlan] = []
    for story, _locale, story_dir in stories:
        for voice in voices:
            for beat in story.beats:
                relative = beat_audio_path(beat, voice)
                if not relative:
                    continue
                path = story_dir / relative
                exists = path.exists() and path.stat().st_size > MIN_CLIP_BYTES and not force
                plans.append(ClipPlan(story.storyId, beat.id, voice, path, exists))
    return plans


def _duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate() or 24000
    return frames / rate


def _load_stories(
    repo: StoryRepository,
    content_dir: Path,
    story_ids: list[str] | None,
) -> list[tuple[StoryDefinition, LocaleBundle, Path]]:
    available = [summary.storyId for summary in repo.list_summaries()]
    unknown = [story_id for story_id in (story_ids or []) if story_id not in available]
    if unknown:
        raise SystemExit(f"Unknown story id(s): {', '.join(unknown)}. Available: {', '.join(available)}")

    selected = story_ids or available
    loaded: list[tuple[StoryDefinition, LocaleBundle, Path]] = []
    for story_id in selected:
        story, locale = repo.get_story(story_id)
        loaded.append((story, locale, content_dir / "stories" / story.storyId))
    return loaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-render story narration for one or both voices.")
    parser.add_argument(
        "--content-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "content",
        help="Folder holding stories/ (default: repository content folder)",
    )
    parser.add_argument("--story", action="append", help="Only this story id (repeatable)")
    parser.add_argument("--voice", choices=("female", "male", "both"), default="female")
    parser.add_argument("--force", action="store_true", help="Re-render clips that already exist")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="Speaking speed before pitch")
    parser.add_argument(
        "--engine",
        choices=("svara", "mms-tts-kan"),
        default="svara",
        help="TTS engine to render with (default: svara, real Kannada speakers)",
    )
    parser.add_argument("--dry-run", action="store_true", help="List what would be rendered, write nothing")
    args = parser.parse_args(argv)

    voices = VOICES if args.voice == "both" else (args.voice,)
    repo = StoryRepository(args.content_dir)
    stories = _load_stories(repo, args.content_dir, args.story)
    plans = plan_clips(stories, voices, args.force)

    if args.dry_run:
        for plan in plans:
            state = "skip" if plan.exists else "render"
            print(f"{state:6} {plan.story_id}/{plan.beat_id} [{plan.voice}] -> {plan.path.name}")
        pending = [p for p in plans if not p.exists]
        print(f"\n{len(plans)} clip(s), {len(pending)} to render")
        return 0

    speech = LocalKannadaSpeechService(cache_dir=args.content_dir.parent / "data" / "tts_cache", content_dir=args.content_dir)
    beat_lookup: dict[tuple[str, str], tuple[BeatDefinition, LocaleBundle]] = {
        (story.storyId, beat.id): (beat, locale) for story, locale, _ in stories for beat in story.beats
    }

    rendered = 0
    skipped = 0
    failures: list[str] = []
    total_seconds = 0.0
    started = time.monotonic()

    for plan in plans:
        if plan.exists:
            skipped += 1
            print(f"- {plan.story_id}/{plan.beat_id} [{plan.voice}] kept")
            continue

        beat, locale = beat_lookup[(plan.story_id, plan.beat_id)]
        text = locale.resolve_key(beat.textKey)
        if args.force and plan.path.exists():
            # synthesize_kannada_wav keeps an existing output file, so --force has to clear it first.
            plan.path.unlink()
        try:
            speech.synthesize_kannada_wav(
                text=text,
                speed=args.speed,
                voice=plan.voice,
                story_lexicon=locale.tts_lexicon(),
                output_path=plan.path,
                engine=args.engine,
            )
        except Exception as exc:  # keep going: one bad clip must not stop the run
            failures.append(f"{plan.story_id}/{plan.beat_id} [{plan.voice}]: {exc}")
            print(f"! {plan.story_id}/{plan.beat_id} [{plan.voice}] failed: {exc}", file=sys.stderr)
            continue

        seconds = _duration_seconds(plan.path)
        total_seconds += seconds
        rendered += 1
        print(f"+ {plan.story_id}/{plan.beat_id} [{plan.voice}] {seconds:.1f}s")

    elapsed = time.monotonic() - started
    print(
        f"\n{rendered} rendered, {skipped} kept, {len(failures)} failed "
        f"in {elapsed:.0f}s; {total_seconds / 60:.1f} min of new audio"
    )
    if failures:
        print("\nFailures:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
