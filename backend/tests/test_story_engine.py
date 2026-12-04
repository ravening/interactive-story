"""Engine behaviour over Muni's graph, read from the content folder at test time.

No expected beat id is written down here except the guaranteed ``intro``/``ending``
pair: every hop is derived from the StoryDefinition that was loaded, so content can
grow by inserting beats into the graph without breaking these tests.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from app.engine.kannada_guard import KannadaLanguageViolation, ensure_kannada_only, normalize_kannada_numbers
from app.engine.story_engine import StoryEngine, StoryEngineError
from app.models.session import SessionStatus
from app.models.story import BeatDefinition, BeatType, TransitionConfig
from app.services.story_repository import StoryRepository
from scripts.story_walker import canonical_answer

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
STORY_ID = "muni_and_the_lost_star"

INTERACTIVE_TYPES = frozenset(
    {
        BeatType.CHOICE,
        BeatType.MOVEMENT_PROMPT,
        BeatType.SOUND_PROMPT,
        BeatType.COUNTING,
        BeatType.SPEECH_QUESTION,
    }
)


def load_story():
    """The story exactly as the app loads it: graph plus Kannada locale."""
    return StoryRepository(CONTENT_DIR).get_story(STORY_ID, "kn-IN")


def preferred_options(story, locale, labels: set[str]) -> dict[str, object]:
    """Map each choice beat to the option labelled with one of `labels`.

    The child's route is chosen by the words on the buttons, never by a beat id, so a
    beat may move in the graph without changing which branch this walk takes.
    """
    preferred = {}
    for beat in story.beats:
        if beat.type is not BeatType.CHOICE or not beat.interaction:
            continue
        for option in beat.interaction.options:
            if locale.resolve_key(option.labelKey) in labels:
                preferred[beat.id] = option
                break
    offered = {locale.resolve_key(option.labelKey) for option in preferred.values()}
    assert labels <= offered, f"no choice beat offers {sorted(labels - offered)}"
    return preferred


def expected_next(beat: BeatDefinition, option=None) -> str:
    """Where the graph says a correct answer on `beat` sends the child."""
    if option is not None:
        target = beat.transitions.branches.get(option.id) or beat.transitions.next
    elif beat.type is BeatType.NARRATION:
        target = beat.transitions.next
    else:
        target = beat.transitions.onSuccess or beat.transitions.next
    assert target, f"beat {beat.id!r} declares no way forward"
    return target


def take_turn(engine, story, locale, session, preferred):
    """Answer the current beat the way a child following the happy path would."""
    beat = story.beat_map()[session.currentBeatId]

    if beat.type is BeatType.NARRATION:
        return engine.advance_narration(story, locale, session), None

    if beat.type in (BeatType.SOUND_PROMPT, BeatType.MOVEMENT_PROMPT):
        interaction = beat.interaction
        event = (interaction.expectedSoundEvent if interaction else None) or "clap"
        count = max(
            1,
            interaction.minSoundCount if interaction else 1,
            interaction.requiredTaps if interaction else 1,
        )
        return engine.submit_sound(story, locale, session, event, confidence=0.95, count=count), None

    option = None
    if beat.type is BeatType.CHOICE and beat.interaction:
        option = preferred.get(beat.id) or beat.interaction.options[0]
    transcript = canonical_answer(story.storyId, beat, locale, "kannada", option.id if option else None)
    return engine.submit_speech(story, locale, session, transcript), option


@dataclass
class Walk:
    """What one happy-path playthrough did, without naming a single beat id."""

    session: object
    result: object
    visited: list[tuple[str, BeatType]] = field(default_factory=list)
    choices: dict[str, object] = field(default_factory=dict)

    @property
    def visited_ids(self) -> list[str]:
        return [beat_id for beat_id, _beat_type in self.visited]

    @property
    def interactive_ids(self) -> list[str]:
        return [beat_id for beat_id, beat_type in self.visited if beat_type in INTERACTIVE_TYPES]

    @property
    def exercised_types(self) -> set[BeatType]:
        return {beat_type for _, beat_type in self.visited}


def walk_to_ending(story, locale, labels: set[str] | None = None) -> Walk:
    """Play the happy path, asserting each hop lands where the loaded graph says."""
    preferred = preferred_options(story, locale, labels or set())
    beat_map = story.beat_map()
    engine = StoryEngine()
    session = engine.create_session(story)
    result = engine.start_session(story, locale, session)
    walk = Walk(session=session, result=result)
    walk.visited.append((result.currentBeat.id, beat_map[result.currentBeat.id].type))

    for _ in range(4 * len(story.beats) + 8):
        beat = beat_map[session.currentBeatId]
        if beat.type is BeatType.ENDING:
            walk.session, walk.result = session, result
            return walk

        result, option = take_turn(engine, story, locale, session, preferred)
        if option is not None:
            walk.choices[beat.id] = option
        assert result.currentBeat.id == expected_next(beat, option), (
            f"{beat.id!r} ({beat.type.value}) should have led where its transitions declare"
        )
        walk.visited.append((result.currentBeat.id, beat_map[result.currentBeat.id].type))

    raise AssertionError(f"{story.storyId} never reached an ending")


def with_extra_narration_beats(story, after: str = "intro", count: int = 2):
    """The graph shape a content edit produces: extra narration beats spliced into an edge.

    The inserted beats reuse a shipped locale line, so the story and its Kannada bundle
    stay in sync the same way the repository requires.
    """
    beats = [beat.model_copy(deep=True) for beat in story.beats]
    anchor = next(beat for beat in beats if beat.id == after)
    original_next = anchor.transitions.next
    assert original_next, f"{after!r} is expected to keep moving forward"

    inserted_ids = [f"inserted_scene_{index + 1}" for index in range(count)]
    for position, beat_id in enumerate(inserted_ids):
        beats.append(
            BeatDefinition(
                id=beat_id,
                type=BeatType.NARRATION,
                illustration=anchor.illustration,
                textKey=anchor.textKey,
                transitions=TransitionConfig(
                    next=inserted_ids[position + 1] if position + 1 < count else original_next
                ),
            )
        )
    anchor.transitions = TransitionConfig(next=inserted_ids[0])
    return story.model_copy(update={"beats": beats})


def test_kannada_guard_rejects_english_and_allows_kannada():
    assert ensure_kannada_only("ನಮಸ್ಕಾರ ಪುಟ್ಟಾ!") == "ನಮಸ್ಕಾರ ಪುಟ್ಟಾ!"
    with pytest.raises(KannadaLanguageViolation):
        ensure_kannada_only("Hello Muni!")
    with pytest.raises(KannadaLanguageViolation):
        ensure_kannada_only("ನಮಸ್ಕಾರ Muni")


def test_kannada_number_normalization():
    assert normalize_kannada_numbers("ಒಂದು, ಎರಡು, ಮೂರು!") == "1 2 3"
    assert normalize_kannada_numbers("೩") == "3"


def test_full_happy_path_reaches_the_ending_through_every_interaction_kind():
    story, locale = load_story()

    walk = walk_to_ending(story, locale, labels={"ದೊಡ್ಡ ಬಂಡೆ", "ಅಜ್ಜಿ ಗೂಬೆ"})

    assert walk.visited[0][0] == "intro"
    assert INTERACTIVE_TYPES <= walk.exercised_types, "the happy path must exercise every kind of interaction"

    # A chosen branch records the child's route in the session, whatever the values are called.
    route_choices = preferred_options(story, locale, {"ದೊಡ್ಡ ಬಂಡೆ", "ಅಜ್ಜಿ ಗೂಬೆ"})
    assert set(route_choices) <= set(walk.choices), "the walk must stop at the route and sharing choices"
    for beat_id, route_option in route_choices.items():
        assert walk.choices[beat_id].id == route_option.id
        assert route_option.setVariable, f"option {route_option.id!r} is expected to record the child's choice"
    for option in walk.choices.values():
        for name, value in option.setVariable.items():
            assert walk.session.variables[name] == value

    ending = story.beat_map()[walk.session.currentBeatId]
    assert walk.visited[-1][0] == "ending"
    assert ending.type is BeatType.ENDING
    assert walk.result.outcome == "completed"
    assert walk.session.status is SessionStatus.COMPLETED
    assert ending.reward is not None
    assert ending.reward.id in walk.session.unlockedRewards


def test_extra_narration_beats_do_not_change_the_interactive_route():
    story, locale = load_story()
    labels = {"ದೊಡ್ಡ ಬಂಡೆ", "ಅಜ್ಜಿ ಗೂಬೆ"}

    stock = walk_to_ending(story, locale, labels=labels)
    grown_story = with_extra_narration_beats(story, after="intro", count=2)
    grown = walk_to_ending(grown_story, locale, labels=labels)

    assert {"inserted_scene_1", "inserted_scene_2"} <= set(grown.visited_ids)
    assert grown.interactive_ids == stock.interactive_ids, "new narration must not reorder the interactive beats"
    assert grown.session.variables == stock.session.variables
    assert grown_story.beat_map()[grown.session.currentBeatId].type is BeatType.ENDING
    assert grown.result.outcome == "completed"


def test_wrong_answers_retry_then_take_the_declared_fallback_edge():
    story, locale = load_story()
    engine = StoryEngine()
    beat = next(
        beat
        for beat in story.beats
        if beat.type in INTERACTIVE_TYPES
        and beat.interaction
        and beat.interaction.maxAttempts >= 2
        and beat.transitions.onMaxAttempts
    )

    session = engine.create_session(story)
    session.status = SessionStatus.ACTIVE
    session.currentBeatId = beat.id

    max_attempts = beat.interaction.maxAttempts
    wrong_answers = ["ಮಳೆ ಬಂತು", "ಏನೋ", "ಹ್ಮ್ಮ್", "ಪುಸ್ತಕ"]
    for attempt in range(1, max_attempts):
        result = engine.submit_speech(story, locale, session, wrong_answers[attempt - 1])
        assert result.outcome == "retry"
        assert result.session.attempts == attempt
        assert result.currentBeat.id == beat.id, "a retry keeps the child on the same beat"
        session = result.session

    final = engine.submit_speech(story, locale, session, wrong_answers[max_attempts - 1])

    assert final.outcome == "fallback_advanced"
    assert final.currentBeat.id == beat.transitions.onMaxAttempts
    assert final.session.attempts == 0


def test_safety_escalation_blocks_further_turns_until_cleared():
    story, locale = load_story()
    engine = StoryEngine()

    session = engine.create_session(story)
    engine.start_session(story, locale, session)
    res = engine.escalate_safety_concern(story, locale, session)
    assert res.outcome == "safety_paused"
    assert res.session.status == SessionStatus.SAFETY_PAUSED

    with pytest.raises(StoryEngineError):
        engine.advance_narration(story, locale, res.session)

    resumed = engine.clear_safety_pause(story, locale, res.session)
    assert resumed.session.status == SessionStatus.ACTIVE
