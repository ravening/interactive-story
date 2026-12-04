"""Walk a story graph with canonical answers, so tests can prove every path ends.

The walker needs no microphone and no audio: it feeds the engine the exact strings a
child would say, one spelling at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.engine.kannada_guard import ENGLISH_NUMBER_WORDS, KANNADA_NUMBER_WORDS
from app.engine.story_engine import StoryEngine
from app.models.story import BeatDefinition, BeatType, LocaleBundle
from app.services.story_repository import StoryRepository

SPELLINGS = ("kannada", "romanized", "english")

_NUMBER_WORDS = {
    "kannada": {str(value): word for word, value in KANNADA_NUMBER_WORDS.items()},
    "english": {str(value): word for word, value in ENGLISH_NUMBER_WORDS.items()},
}

DEFAULT_MAX_STEPS = 400


class StoryWalkError(RuntimeError):
    """Raised when a story cannot be walked: a missing pattern or a broken transition."""


@dataclass
class WalkResult:
    story_id: str
    spelling: str
    visited: list[str] = field(default_factory=list)
    praise_lines: list[str] = field(default_factory=list)

    @property
    def ending_beat(self) -> str:
        return self.visited[-1]


def _block(bundle: dict, name: str) -> object:
    return bundle.get(name)


def _patterns_for(bundle: dict, block_name: str, branch: str | None) -> list[str]:
    block = _block(bundle, block_name)
    if isinstance(block, dict):
        if branch is None:
            return []
        values = block.get(branch) or []
    elif isinstance(block, list):
        values = block
    else:
        return []
    return [str(value) for value in values if str(value).strip()]


def canonical_answer(
    story_id: str,
    beat: BeatDefinition,
    locale: LocaleBundle,
    spelling: str,
    branch: str | None = None,
) -> str:
    """The first phrase a child would say for this beat in the chosen spelling."""
    bundle = locale.beats.get(beat.id) or {}
    where = f"{story_id}/{beat.id}"

    if beat.type == BeatType.COUNTING and beat.interaction and beat.interaction.expectedNumber is not None:
        number = str(beat.interaction.expectedNumber)
        if spelling == "romanized":
            return number
        word = _NUMBER_WORDS.get(spelling, {}).get(number)
        if word:
            return word
        raise StoryWalkError(f"{where}: no {spelling} word for number {number}")

    block_name = {
        "kannada": "acceptedPatterns",
        "romanized": "romanizedPatterns",
        "english": "englishPatterns",
    }[spelling]
    phrases = _patterns_for(bundle, block_name, branch)
    if phrases:
        return phrases[0]

    if beat.type == BeatType.CHOICE and beat.interaction and branch:
        option = next((opt for opt in beat.interaction.options if opt.id == branch), None)
        if option:
            return locale.resolve_key(option.labelKey)
    raise StoryWalkError(f"{where}: no {block_name} phrase to answer with")


def play_story(
    repo: StoryRepository,
    story_id: str,
    spelling: str = "kannada",
    picks: dict[str, int] | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> WalkResult:
    """Play one story start to finish, answering every interactive beat in one spelling.

    ``picks`` chooses which option to take at a named choice beat (0-based); every other
    choice beat takes its first option.
    """
    if spelling not in SPELLINGS:
        raise ValueError(f"Unknown spelling '{spelling}', expected one of {SPELLINGS}")

    story, locale = repo.get_story(story_id)
    engine = StoryEngine()
    session = engine.create_session(story)
    result = engine.start_session(story, locale, session)

    walk = WalkResult(story_id=story_id, spelling=spelling, visited=[result.currentBeat.id])
    if result.praiseText:
        walk.praise_lines.append(result.praiseText)

    for _ in range(max_steps):
        beat = story.beat_map()[session.currentBeatId]

        if beat.type == BeatType.ENDING:
            return walk

        if beat.type == BeatType.NARRATION:
            result = engine.advance_narration(story, locale, session)
        elif beat.type in (BeatType.SOUND_PROMPT, BeatType.MOVEMENT_PROMPT):
            count = 1
            if beat.interaction:
                count = max(count, beat.interaction.minSoundCount, beat.interaction.requiredTaps)
            result = engine.submit_sound(story, locale, session, "clap", confidence=0.9, count=count)
        elif beat.type == BeatType.CHOICE and beat.interaction:
            index = (picks or {}).get(beat.id, 0) % len(beat.interaction.options)
            branch = beat.interaction.options[index].id
            answer = canonical_answer(story_id, beat, locale, spelling, branch)
            result = engine.submit_speech(story, locale, session, answer)
        else:
            answer = canonical_answer(story_id, beat, locale, spelling)
            result = engine.submit_speech(story, locale, session, answer)

        walk.visited.append(result.currentBeat.id)
        if result.praiseText:
            walk.praise_lines.append(result.praiseText)

    raise StoryWalkError(f"{story_id}: did not reach an ending within {max_steps} beats")


def choice_beats(repo: StoryRepository, story_id: str) -> list[BeatDefinition]:
    story, _locale = repo.get_story(story_id)
    return [beat for beat in story.beats if beat.type == BeatType.CHOICE and beat.interaction]
