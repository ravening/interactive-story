from pathlib import Path
import pytest

from app.engine.kannada_guard import KannadaLanguageViolation, ensure_kannada_only, normalize_kannada_numbers
from app.engine.story_engine import StoryEngine, StoryEngineError
from app.models.session import SessionStatus
from app.services.story_repository import StoryRepository

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"


def test_kannada_guard_rejects_english_and_allows_kannada():
    assert ensure_kannada_only("ನಮಸ್ಕಾರ ಪುಟ್ಟಾ!") == "ನಮಸ್ಕಾರ ಪುಟ್ಟಾ!"
    with pytest.raises(KannadaLanguageViolation):
        ensure_kannada_only("Hello Muni!")
    with pytest.raises(KannadaLanguageViolation):
        ensure_kannada_only("ನಮಸ್ಕಾರ Muni")


def test_kannada_number_normalization():
    assert normalize_kannada_numbers("ಒಂದು, ಎರಡು, ಮೂರು!") == "1 2 3"
    assert normalize_kannada_numbers("೩") == "3"


def test_full_happy_path_through_expanded_story_graph():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story("muni_and_the_lost_star", "kn-IN")
    engine = StoryEngine()

    session = engine.create_session(story)
    res = engine.start_session(story, locale, session)
    assert res.currentBeat.id == "intro"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "meet_twi"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "find_star_choice"

    res = engine.submit_speech(story, locale, res.session, "ದೊಡ್ಡ ಬಂಡೆ")
    assert res.currentBeat.id == "rock_scene"
    assert res.session.variables["route"] == "big_rock"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "gate_sound"

    res = engine.submit_sound(story, locale, res.session, "clap", confidence=0.85, count=1)
    assert res.currentBeat.id == "gate_opens"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "owl_greeting"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "owl_sound_question"

    res = engine.submit_speech(story, locale, res.session, "ಹೂ ಹೂ")
    assert res.currentBeat.id == "owl_happy"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "stomp_movement"

    res = engine.submit_speech(story, locale, res.session, "ಢಮ್ ಢಮ್")
    assert res.currentBeat.id == "cross_stream_narration"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "count_fruits"

    res = engine.submit_speech(story, locale, res.session, "ಒಂದು ಎರಡು ಮೂರು")
    assert res.currentBeat.id == "share_fruit_choice"

    res = engine.submit_speech(story, locale, res.session, "ಅಜ್ಜಿ ಗೂಬೆ")
    assert res.currentBeat.id == "share_owl_scene"
    assert res.session.variables["sharedWith"] == "owl"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "find_star_color_question"

    res = engine.submit_speech(story, locale, res.session, "ಹಳದಿ ಬಣ್ಣ")
    assert res.currentBeat.id == "star_warm_narration"

    res = engine.advance_narration(story, locale, res.session)
    assert res.currentBeat.id == "star_whisper"

    res = engine.submit_speech(story, locale, res.session, "ಹಾರು ನಕ್ಷತ್ರ")
    assert res.currentBeat.id == "star_flies_scene"

    res = engine.advance_narration(story, locale, res.session)
    assert res.outcome == "completed"
    assert res.currentBeat.id == "ending"
    assert res.session.status == SessionStatus.COMPLETED
    assert "star_friend_badge" in res.session.unlockedRewards


def test_retry_and_max_attempts_never_gets_stuck():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story("muni_and_the_lost_star", "kn-IN")
    engine = StoryEngine()

    session = engine.create_session(story)
    session.status = SessionStatus.ACTIVE
    session.currentBeatId = "gate_sound"

    r1 = engine.submit_speech(story, locale, session, "ಮಳೆ ಬಂತು")
    assert r1.outcome == "retry"
    assert r1.session.attempts == 1
    assert r1.currentBeat.id == "gate_sound"

    r2 = engine.submit_speech(story, locale, r1.session, "ಏನೋ")
    assert r2.outcome == "retry"
    assert r2.session.attempts == 2

    r3 = engine.submit_speech(story, locale, r2.session, "ಹ್ಮ್ಮ್")
    assert r3.outcome == "fallback_advanced"
    assert r3.currentBeat.id == "gate_help"


def test_safety_escalation_blocks_further_turns_until_cleared():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story("muni_and_the_lost_star", "kn-IN")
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
