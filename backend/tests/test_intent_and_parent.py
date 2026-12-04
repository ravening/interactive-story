"""Intent matching, parent permissions and attempt accounting.

Beats are located by role (the choice offering a given label, the clap gate, the
counting beat) so content growth cannot move an assertion onto the wrong beat.
"""

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.engine.intent_engine import IntentType, KannadaIntentEngine
from app.engine.kannada_pronunciation import prepare_kannada_for_tts
from app.main import create_app
from app.models.story import BeatType
from app.services.speech_service import LocalKannadaSpeechService
from app.services.story_repository import StoryRepository

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
STORY_ID = "muni_and_the_lost_star"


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


def advance_until_interactive(client: TestClient, session_id: str, max_steps: int = 200) -> dict:
    """Follow narration beats until the story waits for the child."""
    turn = client.get(f"/api/v1/sessions/{session_id}").json()
    for _ in range(max_steps):
        if turn["currentBeat"]["type"] != BeatType.NARRATION.value:
            return turn
        response = client.post(f"/api/v1/sessions/{session_id}/advance")
        assert response.status_code == 200, response.text
        turn = response.json()
    raise AssertionError("the story never stopped for the child")


def test_pronunciation_prep_converts_digits_and_overrides():
    prepared = prepare_kannada_for_tts(
        "3 ಹಣ್ಣುಗಳು — ಟ್ವಿ ನೋಡುತ್ತಿದ್ದಾನೆ!",
        pronunciation_overrides={"ಟ್ವಿ": "ಟ್ವಿ"},
    )
    assert "ಮೂರು" in prepared
    assert "3" not in prepared
    assert "—" not in prepared


def test_kannada_intent_engine_handles_sentences_phonetics_and_meta_intents():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story(STORY_ID, "kn-IN")
    engine = KannadaIntentEngine()

    # Full-sentence choice intent
    route_choice, sparkling = choice_offering(story, locale, "ಹೊಳೆಯುವ ದಾರಿ")
    choice_res = engine.classify_and_evaluate(route_choice, locale, "ನಾವು ಹೊಳೆಯುವ ದಾರಿಯಲ್ಲಿ ಹೋಗೋಣ")
    assert choice_res.matched is True
    assert choice_res.intent == IntentType.BEAT_CHOICE
    assert choice_res.matched_branch == sparkling.id

    # Phonetic variation on sound prompt ('ಕ್ಲಿಕ್ಕು' -> 'ಕ್ಲಿಕ್')
    gate = beat_by_role(story, locale, (BeatType.SOUND_PROMPT, "ಕ್ಲಿಕ್"))
    sound_res = engine.classify_and_evaluate(gate, locale, "ಬಾಗಿಲು ಕ್ಲಿಕ್ಕು ಶಬ್ದ ಮಾಡುತ್ತೆ")
    assert sound_res.matched is True
    assert sound_res.intent == IntentType.BEAT_SOUND_OR_ACTION

    # Full-sentence counting intent
    counting = beat_by_role(story, locale, (BeatType.COUNTING, "ಮೂರು"))
    count_res = engine.classify_and_evaluate(counting, locale, "ಅಲ್ಲಿ ಒಂದು ಎರಡು ಮೂರು ಹಣ್ಣುಗಳಿವೆ")
    assert count_res.matched is True
    assert count_res.intent == IntentType.BEAT_COUNT

    # Meta-intents: repeat, help, safety
    repeat_res = engine.classify_and_evaluate(counting, locale, "ಕೇಳಿಸಲಿಲ್ಲ ಮತ್ತೆ ಹೇಳು")
    assert repeat_res.intent == IntentType.REPEAT_REQUEST
    assert repeat_res.matched is False

    help_res = engine.classify_and_evaluate(counting, locale, "ನನಗೆ ಗೊತ್ತಾಗ್ತಿಲ್ಲ ಸಹಾಯ ಮಾಡಿ")
    assert help_res.intent == IntentType.HELP_REQUEST

    safety_res = engine.classify_and_evaluate(counting, locale, "ನನಗೆ ಭಯವಾಗ್ತಿದೆ ಅಮ್ಮ ಬೇಕು")
    assert safety_res.intent == IntentType.SAFETY_CONCERN


def test_parent_pin_permissions_and_story_filtering(tmp_path: Path):
    app = create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "test.db")
    client = TestClient(app)

    # Default PIN is 1234
    assert client.post("/api/v1/parent/verify-pin", json={"pin": "1234"}).json()["valid"] is True
    assert client.post("/api/v1/parent/verify-pin", json={"pin": "0000"}).json()["valid"] is False

    # Settings require valid X-Parent-Pin
    assert client.get("/api/v1/parent/settings").status_code == 403
    res = client.get("/api/v1/parent/settings", headers={"X-Parent-Pin": "1234"})
    assert res.status_code == 200
    settings = res.json()

    # Disable the story in Parent Settings -> Kid list becomes empty & session creation blocked
    settings["enabledStories"] = []
    settings["waitTimeoutSeconds"] = 20
    upd = client.put("/api/v1/parent/settings", json=settings, headers={"X-Parent-Pin": "1234"})
    assert upd.status_code == 200
    assert upd.json()["waitTimeoutSeconds"] == 20

    assert client.get("/api/v1/stories").json() == []
    disabled_listing = client.get("/api/v1/stories?includeDisabled=true").json()
    assert len(disabled_listing) == len(app.state.story_repo.list_summaries()), "includeDisabled sends the whole library"
    assert STORY_ID in [item["storyId"] for item in disabled_listing]
    assert client.post("/api/v1/sessions", json={"storyId": STORY_ID}).status_code == 403

    # Kid-readable preferences reflect updated waitTimeoutSeconds without exposing PIN
    prefs = client.get("/api/v1/kid/preferences").json()
    assert prefs["waitTimeoutSeconds"] == 20
    assert "pin" not in prefs


def test_meta_intents_do_not_consume_attempts(tmp_path: Path):
    app = create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "test.db")
    client = TestClient(app)
    sid = client.post("/api/v1/sessions", json={"storyId": STORY_ID}).json()["session"]["sessionId"]
    turn = advance_until_interactive(client, sid)
    assert turn["session"]["attempts"] == 0

    repeat_turn = client.post(f"/api/v1/sessions/{sid}/answer", json={"transcript": "ಮತ್ತೆ ಹೇಳಿ"}).json()
    assert repeat_turn["outcome"] == "repeat"
    assert repeat_turn["session"]["attempts"] == 0
    assert repeat_turn["currentBeat"]["id"] == turn["currentBeat"]["id"], "a repeat re-reads the same beat"

    help_turn = client.post(f"/api/v1/sessions/{sid}/answer", json={"transcript": "ಗೊತ್ತಾಗ್ತಿಲ್ಲ"}).json()
    assert help_turn["outcome"] == "hint"
    assert help_turn["session"]["attempts"] == 0
    assert help_turn["session"]["hintsUsed"] == 1
    assert help_turn["currentBeat"]["id"] == turn["currentBeat"]["id"]


def test_trim_active_speech_preserves_delayed_utterance(tmp_path: Path):
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    # 5 seconds of silence followed by 0.5 seconds of spoken energy
    silence = np.zeros(16000 * 5, dtype=np.float32)
    speech = np.full(16000 // 2, 0.15, dtype=np.float32)
    combined = np.concatenate([silence, speech])
    trimmed, peak_rms = svc._trim_active_speech(combined, 16000)
    assert peak_rms >= 0.14
    assert trimmed.size < combined.size
    assert trimmed.size >= 16000 // 2


def test_a_feeling_question_can_accept_a_safety_word_as_its_answer():
    """A beat that asks "how does she feel?" must not trip the safety pause."""
    from app.engine.intent_engine import IntentType, KannadaIntentEngine
    from app.models.story import (
        BeatDefinition,
        BeatType,
        InteractionConfig,
        LocaleBundle,
    )

    beat = BeatDefinition(
        id="how_feel",
        type=BeatType.SPEECH_QUESTION,
        illustration="illustrations/cover.svg",
        textKey="beats.how_feel.prompt",
        interaction=InteractionConfig(mode="speech", maxAttempts=3),
    )
    locale = LocaleBundle(
        language="kn-IN",
        title="ಪರೀಕ್ಷೆ",
        subtitle="ಪರೀಕ್ಷೆ",
        theme="ಪರೀಕ್ಷೆ",
        beats={
            "how_feel": {
                "prompt": "ಮಗು ಹೇಗಿದೆ?",
                "acceptedPatterns": ["ಭಯ", "ಹೆದರು"],
                "englishPatterns": ["scared", "afraid"],
                "romanizedPatterns": ["bhaya", "hedaru"],
            }
        },
    )

    engine = KannadaIntentEngine()
    assert engine.classify_and_evaluate(beat, locale, "ಭಯ").intent == IntentType.BEAT_SPEECH_MATCH
    assert engine.classify_and_evaluate(beat, locale, "scared").intent == IntentType.BEAT_SPEECH_MATCH

    narration = beat.model_copy(update={"id": "intro", "type": BeatType.NARRATION, "interaction": None})
    assert engine.classify_and_evaluate(narration, locale, "ನನಗೆ ಭಯ ಆಗುತ್ತಿದೆ").intent == IntentType.SAFETY_CONCERN
