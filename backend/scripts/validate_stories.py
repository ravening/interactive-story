"""Static checks for story content, so a broken story fails before a child sees it.

Run from ``backend/``:

    uv run python scripts/validate_stories.py
    uv run python scripts/validate_stories.py --include-drafts
    uv run python scripts/validate_stories.py --story muni_and_the_lost_star

Exit code 1 when any error is found, 0 otherwise. Warnings never fail the run.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import yaml
from pydantic import ValidationError

from app.engine.kannada_guard import KannadaLanguageViolation, ensure_kannada_only
from app.models.story import (
    BeatDefinition,
    BeatType,
    LocaleBundle,
    StoryDefinition,
)
from app.services.audio_paths import beat_audio_path

MIN_DURATION_MINUTES = 1
MAX_DURATION_MINUTES = 30
# Plain spoken Kannada a 4-7 year old can follow, and a TTS model can read clearly.
MAX_SPOKEN_WORDS = 22
MAX_WORD_LENGTH = 13
LITERARY_WORDS = {
    "ಪರಿಶ್ರಮ",
    "ಸಂಕಲ್ಪ",
    "ಅವಲಂಬನೆ",
    "ವಿಶೇಷವಾಗಿ",
    "ಯಥಾಶಕ್ತಿ",
    "ಅನಿವಾರ್ಯ",
    "ಸಮರ್ಥ",
    "ಪ್ರಯಾಸ",
    "ಸಂಭ್ರಮ",
    "ಅಭಿವೃದ್ಧಿ",
}
MAX_ATTEMPTS_CEILING = 5
PATTERN_BLOCKS = ("acceptedPatterns", "englishPatterns", "romanizedPatterns")
VOICES = ("female", "male")
FEEDBACK_KEYS = ("retry", "success", "praise", "praiseAfterRetry", "praiseBilingual", "safetyPause")


@dataclass
class Issue:
    level: str
    story_id: str
    message: str
    beat_id: str | None = None

    def format(self) -> str:
        where = self.story_id if not self.beat_id else f"{self.story_id}/{self.beat_id}"
        return f"{self.level.upper():<7} {where}: {self.message}"


@dataclass
class StoryReport:
    story_id: str
    story_dir: Path
    issues: list[Issue] = field(default_factory=list)
    beat_count: int = 0
    interactive_beat_count: int = 0

    def error(self, message: str, beat_id: str | None = None) -> None:
        self.issues.append(Issue("error", self.story_id, message, beat_id))

    def warn(self, message: str, beat_id: str | None = None) -> None:
        self.issues.append(Issue("warning", self.story_id, message, beat_id))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors


_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")


def _kannada_only(report: StoryReport, text: object, label: str, beat_id: str | None = None) -> None:
    if not isinstance(text, str):
        report.error(f"{label} must be a string", beat_id)
        return
    # Feedback templates carry a Latin placeholder such as {answer}; the engine fills
    # it with Kannada before the text reaches the child.
    spoken = _PLACEHOLDER_RE.sub(" ", text)
    try:
        ensure_kannada_only(spoken)
    except KannadaLanguageViolation as exc:
        report.error(f"{label}: {exc}", beat_id)


def _resolve(report: StoryReport, locale: LocaleBundle, dotted_key: str, label: str, beat_id: str | None = None) -> str | None:
    try:
        return locale.resolve_key(dotted_key)
    except KeyError as exc:
        report.error(f"{label}: {exc.args[0] if exc.args else exc}", beat_id)
        return None


def _outgoing_targets(beat: BeatDefinition) -> list[str]:
    targets = [beat.transitions.next, beat.transitions.onSuccess, beat.transitions.onMaxAttempts]
    targets.extend(beat.transitions.branches.values())
    return [t for t in targets if t]


def _check_graph(report: StoryReport, story: StoryDefinition) -> None:
    beat_map = story.beat_map()
    if len(beat_map) != len(story.beats):
        seen: set[str] = set()
        for beat in story.beats:
            if beat.id in seen:
                report.error(f"duplicate beat id '{beat.id}'", beat.id)
            seen.add(beat.id)

    if story.startBeatId not in beat_map:
        report.error(f"startBeatId '{story.startBeatId}' is not a beat")
        return

    for beat in story.beats:
        for target in _outgoing_targets(beat):
            if target not in beat_map:
                report.error(f"transition points to unknown beat '{target}'", beat.id)
        if beat.type != BeatType.ENDING and not _outgoing_targets(beat):
            report.error("beat is a dead end: no next, onSuccess, onMaxAttempts or branch", beat.id)

    if not any(b.type == BeatType.ENDING for b in story.beats):
        report.error("story has no ending beat")

    reachable: set[str] = set()
    queue = [story.startBeatId]
    while queue:
        current = queue.pop()
        if current in reachable or current not in beat_map:
            continue
        reachable.add(current)
        queue.extend(_outgoing_targets(beat_map[current]))

    for beat in story.beats:
        if beat.id not in reachable:
            report.error("beat is unreachable from startBeatId", beat.id)


INTERACTIVE_TYPES = {
    BeatType.CHOICE,
    BeatType.SOUND_PROMPT,
    BeatType.MOVEMENT_PROMPT,
    BeatType.COUNTING,
    BeatType.SPEECH_QUESTION,
}


def _check_engagement(report: StoryReport, story: StoryDefinition) -> None:
    """Warnings for stories a child mostly watches instead of joining.

    These never fail validation (older titles predate the standard), but a new
    story that trips them is a sign the beats need more doing and less telling.
    """
    total = len(story.beats)
    if total < 15:
        return
    interactive = sum(1 for b in story.beats if b.type in INTERACTIVE_TYPES)
    if interactive / total < 0.30:
        report.warn(
            f"only {interactive} of {total} beats are interactive; aim for at least about a third"
        )
    run = longest = 0
    for beat in story.beats:
        run = run + 1 if beat.type == BeatType.NARRATION else 0
        longest = max(longest, run)
    if longest > 3:
        report.warn(f"{longest} narration beats in a row; break the run with something to do")
    from collections import Counter

    reused = Counter(b.illustration for b in story.beats)
    for illustration, count in reused.items():
        if count > max(6, total // 4):
            report.warn(
                f"illustration '{illustration}' carries {count} beats; give busy scenes their own art"
            )


def _check_patterns(
    report: StoryReport,
    beat: BeatDefinition,
    beat_locale: dict,
) -> None:
    for block_name in PATTERN_BLOCKS:
        block = beat_locale.get(block_name)
        if block is None:
            report.error(f"missing {block_name}: a child may answer in Kannada, romanized or English", beat.id)
        elif not block:
            report.error(f"{block_name} is empty", beat.id)

    if beat.type != BeatType.CHOICE or not beat.interaction:
        return

    option_ids = [opt.id for opt in beat.interaction.options]
    if not option_ids:
        report.error("choice beat has no options", beat.id)
        return

    for block_name in PATTERN_BLOCKS:
        block = beat_locale.get(block_name)
        if not isinstance(block, dict):
            continue
        for option_id in option_ids:
            phrases = block.get(option_id)
            if not isinstance(phrases, list) or not [p for p in phrases if str(p).strip()]:
                report.error(f"{block_name} has no phrases for option '{option_id}'", beat.id)
        for branch_name in block:
            if branch_name not in option_ids:
                report.error(f"{block_name} mentions unknown option '{branch_name}'", beat.id)

    branch_targets = set(beat.transitions.branches)
    for option_id in option_ids:
        if option_id not in branch_targets:
            report.error(f"option '{option_id}' has no branch in transitions.branches", beat.id)
    for branch_name in branch_targets:
        if branch_name not in option_ids:
            report.error(f"branches has no matching option for '{branch_name}'", beat.id)


def _check_interaction(report: StoryReport, beat: BeatDefinition) -> None:
    interaction = beat.interaction
    if interaction is None:
        report.error("interactive beat has no interaction block", beat.id)
        return

    if interaction.maxAttempts < 1:
        report.error(f"maxAttempts must be at least 1, found {interaction.maxAttempts}", beat.id)
    elif interaction.maxAttempts > MAX_ATTEMPTS_CEILING:
        report.warn(f"maxAttempts {interaction.maxAttempts} is a lot for a small child", beat.id)

    if not beat.transitions.onMaxAttempts:
        report.error("interactive beat needs transitions.onMaxAttempts so a stuck child still moves on", beat.id)
    if not beat.transitions.onSuccess and not beat.transitions.branches:
        report.error("interactive beat needs onSuccess or branch transitions", beat.id)

    if beat.type == BeatType.COUNTING and interaction.expectedNumber is None:
        report.error("counting beat needs interaction.expectedNumber", beat.id)
    if beat.type == BeatType.SOUND_PROMPT and not (
        interaction.expectedSoundEvent or interaction.quickChoices
    ):
        report.error("sound_prompt beat needs expectedSoundEvent or quickChoices", beat.id)
    if beat.type == BeatType.SPEECH_QUESTION and not interaction.quickChoices:
        report.warn("speech_question beat has no quickChoices fallback for the keyboard", beat.id)
    if beat.type == BeatType.MOVEMENT_PROMPT and not interaction.targetId:
        report.warn("movement_prompt beat has no targetId, touch input falls back to taps", beat.id)


_WORD_STRIP_RE = re.compile(r"[^\u0C80-\u0CFF]+")


def _plain_words(text: str) -> list[str]:
    return [word for word in _WORD_STRIP_RE.split(text) if word]


def _check_plain_language(report: StoryReport, text: str, label: str, beat_id: str | None = None) -> None:
    """Spoken text a child can follow: few words, short words, everyday vocabulary."""
    words = _plain_words(text)
    if len(words) > MAX_SPOKEN_WORDS:
        report.warn(
            f"{label} has {len(words)} words; keep a spoken beat under {MAX_SPOKEN_WORDS} so a small child can follow",
            beat_id,
        )
    for word in words:
        if len(word) > MAX_WORD_LENGTH:
            report.warn(f"{label} uses the long word '{word}'; say it with shorter, everyday words", beat_id)
    for word in words:
        if word in LITERARY_WORDS:
            report.warn(f"{label} uses the written word '{word}'; use how a parent says it at home", beat_id)


def _check_assets(report: StoryReport, story_dir: Path, beat: BeatDefinition) -> None:
    illustration = story_dir / beat.illustration
    if not illustration.exists():
        report.error(f"illustration '{beat.illustration}' is missing", beat.id)

    for option in beat.interaction.options if beat.interaction else []:
        if option.illustration and not (story_dir / option.illustration).exists():
            report.error(f"option '{option.id}' illustration '{option.illustration}' is missing", beat.id)

    if not beat.audioKey:
        return
    if (story_dir / beat.audioKey).exists():
        return
    # Female clips are the committed layout; male clips are generated locally. Either one
    # means the beat has real narration on disk.
    if any((story_dir / str(beat_audio_path(beat, voice))).exists() for voice in VOICES):
        return
    report.error(f"no audio clip for '{beat.audioKey}' in any voice folder", beat.id)


def _check_locale(report: StoryReport, story: StoryDefinition, story_dir: Path, language: str) -> LocaleBundle | None:
    locale_file = story_dir / f"{language}.yaml"
    if not locale_file.exists():
        report.error(f"missing locale file '{locale_file.name}'")
        return None
    try:
        locale = LocaleBundle.model_validate(yaml.safe_load(locale_file.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        report.error(f"{locale_file.name} does not load: {exc}")
        return None

    _kannada_only(report, locale.title, "title")
    _kannada_only(report, locale.subtitle, "subtitle")
    _kannada_only(report, locale.theme, "theme")

    for character in story.characters:
        _resolve(report, locale, character.nameKey, f"character '{character.id}' name")

    for reward_id, reward in locale.rewards.items():
        _kannada_only(report, reward.get("title"), f"reward '{reward_id}' title")
        _kannada_only(report, reward.get("description"), f"reward '{reward_id}' description")

    for key in FEEDBACK_KEYS:
        if key not in locale.feedback:
            report.warn(f"feedback.{key} is missing, the engine falls back to a generic line")
            continue
        values = locale.feedback[key] if isinstance(locale.feedback[key], list) else [locale.feedback[key]]
        for value in values:
            _kannada_only(report, value, f"feedback.{key}")

    pronunciation = locale.pronunciation.get("tts")
    if isinstance(pronunciation, dict):
        for spoken_as in pronunciation.values():
            _kannada_only(report, spoken_as, "pronunciation.tts replacement")

    return locale


def _check_beats(report: StoryReport, story: StoryDefinition, locale: LocaleBundle, story_dir: Path) -> None:
    for beat in story.beats:
        text = _resolve(report, locale, beat.textKey, "beat text", beat.id)
        if text is not None:
            _kannada_only(report, text, "beat text", beat.id)
            _check_plain_language(report, text, "beat text", beat.id)
        if beat.hintKey:
            hint = _resolve(report, locale, beat.hintKey, "beat hint", beat.id)
            if hint is not None:
                _kannada_only(report, hint, "beat hint", beat.id)
                _check_plain_language(report, hint, "beat hint", beat.id)

        if beat.interaction:
            for option in beat.interaction.options:
                label = _resolve(report, locale, option.labelKey, f"option '{option.id}' label", beat.id)
                if label is not None:
                    _kannada_only(report, label, f"option '{option.id}' label", beat.id)
            for quick in beat.interaction.quickChoices:
                label = _resolve(report, locale, quick.labelKey, f"quick choice '{quick.id}' label", beat.id)
                if label is not None:
                    _kannada_only(report, label, f"quick choice '{quick.id}' label", beat.id)

        if beat.reward:
            _resolve(report, locale, beat.reward.titleKey, f"reward '{beat.reward.id}' title", beat.id)
            _resolve(report, locale, beat.reward.descriptionKey, f"reward '{beat.reward.id}' description", beat.id)
            if beat.reward.id not in locale.rewards:
                report.error(f"reward '{beat.reward.id}' is not in locale rewards", beat.id)

        if beat.interaction:
            beat_locale = locale.beats.get(beat.id)
            if not isinstance(beat_locale, dict):
                report.error("beat has no locale entry, so no answer patterns exist", beat.id)
            else:
                _check_patterns(report, beat, beat_locale)
            _check_interaction(report, beat)

        _check_assets(report, story_dir, beat)


def validate_story_dir(story_dir: Path) -> StoryReport:
    """Validate one story folder and return every issue found."""
    report = StoryReport(story_id=story_dir.name, story_dir=story_dir)

    story_file = story_dir / "story.yaml"
    if not story_file.exists():
        report.error("story.yaml is missing")
        return report

    try:
        story = StoryDefinition.model_validate(yaml.safe_load(story_file.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        report.error(f"story.yaml does not load: {exc}")
        return report

    report.story_id = story.storyId
    report.beat_count = len(story.beats)
    report.interactive_beat_count = sum(1 for b in story.beats if b.interaction)

    if story.storyId != story_dir.name:
        report.warn(f"storyId '{story.storyId}' does not match folder name '{story_dir.name}'")

    if not MIN_DURATION_MINUTES <= story.estimatedDurationMinutes <= MAX_DURATION_MINUTES:
        report.error(
            f"estimatedDurationMinutes {story.estimatedDurationMinutes} is outside "
            f"{MIN_DURATION_MINUTES}-{MAX_DURATION_MINUTES}"
        )

    if story.defaultLanguage not in story.supportedLanguages:
        report.error(f"defaultLanguage '{story.defaultLanguage}' is not in supportedLanguages")

    _check_graph(report, story)
    _check_engagement(report, story)

    for language in story.supportedLanguages:
        locale = _check_locale(report, story, story_dir, language)
        if locale is not None:
            _check_beats(report, story, locale, story_dir)

    return report


def validate_content_dir(
    content_dir: Path,
    *,
    include_drafts: bool = False,
    story_ids: list[str] | None = None,
) -> list[StoryReport]:
    """Validate every story under ``content_dir/stories``."""
    stories_root = content_dir / "stories"
    if not stories_root.exists():
        raise FileNotFoundError(f"No stories folder at '{stories_root}'")

    reports: list[StoryReport] = []
    for story_dir in sorted(stories_root.iterdir()):
        if not story_dir.is_dir():
            continue
        if story_dir.name.startswith("_"):
            if not include_drafts:
                continue
            if not (story_dir / "story.yaml").exists():
                continue
        if not (story_dir / "story.yaml").exists():
            continue
        if story_ids and story_dir.name not in story_ids:
            continue
        reports.append(validate_story_dir(story_dir))
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate story content before it ships.")
    parser.add_argument(
        "--content-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "content",
        help="Folder holding stories/ (default: repository content folder)",
    )
    parser.add_argument("--story", action="append", help="Only validate this story folder (repeatable)")
    parser.add_argument("--include-drafts", action="store_true", help="Also validate folders starting with _")
    parser.add_argument("--quiet", action="store_true", help="Print errors only")
    args = parser.parse_args(argv)

    reports = validate_content_dir(
        args.content_dir,
        include_drafts=args.include_drafts,
        story_ids=args.story,
    )

    if not reports:
        print(f"No stories found under '{args.content_dir / 'stories'}'")
        return 1

    for report in reports:
        for issue in report.issues:
            if args.quiet and issue.level == "warning":
                continue
            print(issue.format())

    errors = sum(len(r.errors) for r in reports)
    warnings = sum(len(r.warnings) for r in reports)
    beats = sum(r.beat_count for r in reports)
    interactions = sum(r.interactive_beat_count for r in reports)
    print(
        f"\n{len(reports)} story folder(s), {beats} beat(s), {interactions} interactive: "
        f"{errors} error(s), {warnings} warning(s)"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
