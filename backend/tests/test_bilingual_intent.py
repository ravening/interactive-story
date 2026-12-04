"""Answers are matched by beat *role*, never by beat id.

Each case names the kind of beat it belongs to — the clap gate, the counting beat, the
colour question — and the graph is searched for that beat, so inserted beats and new
titles cannot make these tests assert on a moved id.
"""

from pathlib import Path

import pytest

from app.engine.intent_engine import IntentType, KannadaIntentEngine
from app.models.story import BeatType
from app.services.story_repository import StoryRepository

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
STORY_ID = "muni_and_the_lost_star"

# (label of the option the child means, what the child says in that spelling)
CHOICE_CASES = [
    ("ಹೊಳೆಯುವ ದಾರಿ", "ಹೊಳೆಯುವ ದಾರಿ"),
    ("ಹೊಳೆಯುವ ದಾರಿ", "holeyuva dari"),
    ("ಹೊಳೆಯುವ ದಾರಿ", "sparkling path"),
    ("ದೊಡ್ಡ ಬಂಡೆ", "ದೊಡ್ಡ ಬಂಡೆ"),
    ("ದೊಡ್ಡ ಬಂಡೆ", "dodda bande"),
    ("ದೊಡ್ಡ ಬಂಡೆ", "big rock"),
    ("ಮಿಣುಕು ಹುಳು ಚುಕ್ಕಿ", "ಚುಕ್ಕಿ"),
    ("ಮಿಣುಕು ಹುಳು ಚುಕ್ಕಿ", "chukki"),
    ("ಮಿಣುಕು ಹುಳು ಚುಕ್ಕಿ", "firefly"),
    ("ಅಜ್ಜಿ ಗೂಬೆ", "ಅಜ್ಜಿ ಗೂಬೆ"),
    ("ಅಜ್ಜಿ ಗೂಬೆ", "ajji gube"),
    ("ಅಜ್ಜಿ ಗೂಬೆ", "owl"),
]

# A role is (kind of beat, a phrase that beat is guaranteed to accept).
CLAP_GATE = (BeatType.SOUND_PROMPT, "ಕ್ಲಿಕ್")
HOOT = (BeatType.SPEECH_QUESTION, "ಹೂ ಹೂ")
STOMP = (BeatType.MOVEMENT_PROMPT, "ಢಮ್ ಢಮ್")
COUNTING = (BeatType.COUNTING, "ಮೂರು")
COLOUR = (BeatType.SPEECH_QUESTION, "ಹಳದಿ")
FLY_STAR = (BeatType.SPEECH_QUESTION, "ಹಾರು ನಕ್ಷತ್ರ")

ANSWER_CASES = [
    (CLAP_GATE, "ಕ್ಲಿಕ್ ಕ್ಲಿಕ್"),
    (CLAP_GATE, "klik klik"),
    (CLAP_GATE, "click click"),
    (HOOT, "ಹೂ ಹೂ"),
    (HOOT, "hoo hoo"),
    (HOOT, "hoot hoot"),
    (STOMP, "ಢಮ್ ಢಮ್"),
    (STOMP, "dum dum"),
    (STOMP, "stomp"),
    (COUNTING, "ಮೂರು"),
    (COUNTING, "mooru"),
    (COUNTING, "three"),
    (COLOUR, "ಹಳದಿ"),
    (COLOUR, "haladi"),
    (COLOUR, "yellow"),
    (FLY_STAR, "ಹಾರು ನಕ್ಷತ್ರ"),
    (FLY_STAR, "haru nakshatra"),
    (FLY_STAR, "fly star"),
]


def accepted_phrases(locale, beat) -> set[str]:
    """Every spelling the locale says this beat accepts."""
    bundle = locale.beats.get(beat.id) or {}
    phrases: set[str] = set()
    for key in ("acceptedPatterns", "romanizedPatterns", "englishPatterns"):
        block = bundle.get(key)
        if isinstance(block, dict):
            for values in block.values():
                phrases.update(str(value) for value in values)
        elif isinstance(block, list):
            phrases.update(str(value) for value in block)
    return phrases


def beat_by_role(story, locale, role):
    """The one beat of `role`'s kind that accepts `role`'s phrase."""
    beat_type, marker = role
    matches = [
        beat
        for beat in story.beats
        if beat.type is beat_type and (marker is None or marker in accepted_phrases(locale, beat))
    ]
    assert len(matches) == 1, (
        f"expected exactly one {beat_type.value} beat accepting {marker!r}, "
        f"found {[beat.id for beat in matches]}"
    )
    return matches[0]


def choice_offering(story, locale, label):
    """The choice beat that offers `label`, and that option."""
    matches = [
        (beat, option)
        for beat in story.beats
        if beat.type is BeatType.CHOICE and beat.interaction
        for option in beat.interaction.options
        if locale.resolve_key(option.labelKey) == label
    ]
    assert len(matches) == 1, f"expected one choice offering {label!r}, found {[beat.id for beat, _ in matches]}"
    return matches[0]


@pytest.fixture(scope="module")
def context():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story(STORY_ID, "kn-IN")
    return story, locale, KannadaIntentEngine()


@pytest.mark.parametrize("branch_label,answer", CHOICE_CASES)
def test_choice_answers_land_on_the_option_with_that_label(context, branch_label, answer):
    story, locale, engine = context
    beat, option = choice_offering(story, locale, branch_label)

    result = engine.classify_and_evaluate(beat, locale, answer)

    assert result.intent == IntentType.BEAT_CHOICE
    assert result.matched is True
    assert result.matched_branch == option.id


@pytest.mark.parametrize("role,answer", ANSWER_CASES)
def test_answer_beats_match_in_all_three_spellings(context, role, answer):
    story, locale, engine = context
    beat = beat_by_role(story, locale, role)

    result = engine.classify_and_evaluate(beat, locale, answer)

    assert result.matched is True, f"{answer!r} did not match the {beat.type.value} beat {beat.id!r}"
    assert result.intent in (IntentType.BEAT_SPEECH_MATCH, IntentType.BEAT_SOUND_OR_ACTION, IntentType.BEAT_COUNT)


def test_transliterated_english_word_still_matches_the_colour_question(context):
    story, locale, engine = context
    beat = beat_by_role(story, locale, COLOUR)

    result = engine.classify_and_evaluate(beat, locale, "ಯೆಲ್ಲೋ")

    assert result.matched is True


@pytest.mark.parametrize("answer", ["banana", "ಮಳೆ ಬಂತು", "ಪುಸ್ತಕ"])
def test_non_answers_still_do_not_match(context, answer):
    story, locale, engine = context
    beat = beat_by_role(story, locale, COLOUR)

    result = engine.classify_and_evaluate(beat, locale, answer)

    assert result.matched is False
    assert result.intent == IntentType.UNKNOWN


def test_short_english_sound_word_is_not_mistaken_for_safety(context):
    story, locale, engine = context
    beat = beat_by_role(story, locale, HOOT)

    assert engine.classify_and_evaluate(beat, locale, "hoot").intent != IntentType.SAFETY_CONCERN
    assert engine.classify_and_evaluate(beat, locale, "hurt").intent == IntentType.SAFETY_CONCERN


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("help", IntentType.HELP_REQUEST),
        ("repeat that", IntentType.REPEAT_REQUEST),
        ("stop", IntentType.PAUSE_REQUEST),
        ("scared", IntentType.SAFETY_CONCERN),
        ("ಹೌದು", IntentType.AFFIRMATIVE),
        ("no", IntentType.NEGATIVE),
    ],
)
def test_meta_intents_work_in_english_and_kannada(context, answer, expected):
    story, locale, engine = context
    beat = beat_by_role(story, locale, COUNTING)

    assert engine.classify_and_evaluate(beat, locale, answer).intent == expected
