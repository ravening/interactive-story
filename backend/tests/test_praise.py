"""Praise must name the right Kannada word — whichever beat carries the question.

Beats are picked by role (the choice offering a given label, the colour question, the
counting beat), so content can insert beats without moving the behaviour under test.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engine.story_engine import StoryEngine
from app.main import create_app
from app.models.session import SessionStatus
from app.models.story import BeatType
from app.services.story_repository import StoryRepository
from scripts.story_walker import canonical_answer

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
STORY_ID = "muni_and_the_lost_star"

COLOUR = (BeatType.SPEECH_QUESTION, "ಹಳದಿ")
COUNTING = (BeatType.COUNTING, "ಮೂರು")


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


def make_client(tmp_path: Path, content_dir: Path = CONTENT_DIR) -> TestClient:
    return TestClient(create_app(content_dir=content_dir, db_path=tmp_path / "praise.db"))


def stop_at_first_interactive(client: TestClient, session_id: str) -> dict:
    """Follow narration beats until the story waits for the child."""
    turn = client.get(f"/api/v1/sessions/{session_id}").json()
    for _ in range(100):
        if turn["currentBeat"]["type"] != BeatType.NARRATION.value:
            return turn
        turn = client.post(f"/api/v1/sessions/{session_id}/advance").json()
    raise AssertionError("the story never stopped for an answer")


def english_answer(story, locale, beat) -> str:
    """What a child would say in English on this beat, read from the content."""
    branch = beat.interaction.options[0].id if beat.type is BeatType.CHOICE and beat.interaction else None
    return canonical_answer(story.storyId, beat, locale, "english", branch)


@pytest.fixture()
def setup():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story(STORY_ID, "kn-IN")
    engine = StoryEngine()
    session = engine.create_session(story)
    session.status = SessionStatus.ACTIVE
    return story, locale, engine, session


def test_correct_answer_is_praised_with_the_kannada_word(setup):
    story, locale, engine, session = setup
    beat, option = choice_offering(story, locale, "ದೊಡ್ಡ ಬಂಡೆ")
    session.currentBeatId = beat.id

    result = engine.submit_speech(story, locale, session, "ದೊಡ್ಡ ಬಂಡೆ")

    assert result.outcome == "advanced"
    assert result.praiseText
    assert "ಬಂಡೆ" in result.praiseText
    assert locale.resolve_key(option.labelKey) in result.praiseText
    assert not any("a" <= ch.lower() <= "z" for ch in result.praiseText)


def test_english_answer_is_praised_by_naming_the_kannada_word(setup):
    story, locale, engine, session = setup
    session.currentBeatId = beat_by_role(story, locale, COLOUR).id

    result = engine.submit_speech(story, locale, session, "yellow")

    assert result.praiseText
    assert "ಹಳದಿ" in result.praiseText
    assert "ಕನ್ನಡದಲ್ಲಿ" in result.praiseText


def test_success_after_retry_uses_the_persistence_line(setup):
    story, locale, engine, session = setup
    session.currentBeatId = beat_by_role(story, locale, COLOUR).id

    miss = engine.submit_speech(story, locale, session, "banana")
    assert miss.outcome == "retry"
    assert miss.praiseText is None

    hit = engine.submit_speech(story, locale, miss.session, "haladi")
    assert hit.outcome == "advanced"
    assert hit.praiseText
    assert ("ಸೋಲದೆ" in hit.praiseText) or ("ಛಲದಿಂದ" in hit.praiseText)


def test_counting_answer_praises_with_the_kannada_number(setup):
    story, locale, engine, session = setup
    session.currentBeatId = beat_by_role(story, locale, COUNTING).id

    result = engine.submit_speech(story, locale, session, "three")

    assert result.praiseText
    assert "ಮೂರು" in result.praiseText


@pytest.mark.parametrize("outcome_call", ["hint", "pause", "retry", "safety"])
def test_non_correct_turns_are_not_praised(setup, outcome_call):
    story, locale, engine, session = setup
    session.currentBeatId = beat_by_role(story, locale, COLOUR).id

    if outcome_call == "hint":
        result = engine.request_hint(story, locale, session)
    elif outcome_call == "pause":
        result = engine.pause_session(story, locale, session)
    elif outcome_call == "safety":
        result = engine.escalate_safety_concern(story, locale, session)
    else:
        result = engine.submit_speech(story, locale, session, "banana")

    assert result.praiseText is None


def test_choice_touch_praise_uses_option_label(setup):
    story, locale, engine, session = setup
    beat, option = choice_offering(story, locale, "ಅಜ್ಜಿ ಗೂಬೆ")
    session.currentBeatId = beat.id

    result = engine.submit_choice(story, locale, session, option.id)

    assert result.outcome == "advanced"
    assert result.praiseText
    assert "ಗೂಬೆ" in result.praiseText
    assert locale.resolve_key(option.labelKey) in result.praiseText


def test_answer_endpoint_returns_praise_audio(tmp_path: Path):
    client = make_client(tmp_path)
    story, locale = client.app.state.story_repo.get_story(STORY_ID, "kn-IN")

    sid = client.post("/api/v1/sessions", json={"storyId": STORY_ID}).json()["session"]["sessionId"]
    turn = stop_at_first_interactive(client, sid)
    beat = story.beat_map()[turn["currentBeat"]["id"]]

    answer = client.post(f"/api/v1/sessions/{sid}/answer", json={"transcript": english_answer(story, locale, beat)}).json()

    assert answer["outcome"] == "advanced"
    assert answer["praiseText"]
    assert answer["praiseAudioUrl"]
    assert answer["praiseAudioUrl"].startswith("/api/v1/speech/cache/")
