from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from app.engine.intent_engine import IntentType, KannadaIntentEngine
from app.engine.kannada_pronunciation import prepare_kannada_for_tts
from app.main import create_app
from app.services.speech_service import LocalKannadaSpeechService
from app.services.story_repository import StoryRepository

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"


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
    story, locale = repo.get_story("muni_and_the_lost_star", "kn-IN")
    beats = story.beat_map()
    engine = KannadaIntentEngine()

    # Full-sentence choice intent
    choice_res = engine.classify_and_evaluate(beats["find_star_choice"], locale, "ನಾವು ಹೊಳೆಯುವ ದಾರಿಯಲ್ಲಿ ಹೋಗೋಣ")
    assert choice_res.matched is True
    assert choice_res.intent == IntentType.BEAT_CHOICE
    assert choice_res.matched_branch == "sparkling_path"

    # Phonetic variation on sound prompt ('ಕ್ಲಿಕ್ಕು' -> 'ಕ್ಲಿಕ್')
    sound_res = engine.classify_and_evaluate(beats["gate_sound"], locale, "ಬಾಗಿಲು ಕ್ಲಿಕ್ಕು ಶಬ್ದ ಮಾಡುತ್ತೆ")
    assert sound_res.matched is True
    assert sound_res.intent == IntentType.BEAT_SOUND_OR_ACTION

    # Full-sentence counting intent
    count_res = engine.classify_and_evaluate(beats["count_fruits"], locale, "ಅಲ್ಲಿ ಒಂದು ಎರಡು ಮೂರು ಹಣ್ಣುಗಳಿವೆ")
    assert count_res.matched is True
    assert count_res.intent == IntentType.BEAT_COUNT

    # Meta-intents: repeat, help, safety
    repeat_res = engine.classify_and_evaluate(beats["count_fruits"], locale, "ಕೇಳಿಸಲಿಲ್ಲ ಮತ್ತೆ ಹೇಳು")
    assert repeat_res.intent == IntentType.REPEAT_REQUEST
    assert repeat_res.matched is False

    help_res = engine.classify_and_evaluate(beats["count_fruits"], locale, "ನನಗೆ ಗೊತ್ತಾಗ್ತಿಲ್ಲ ಸಹಾಯ ಮಾಡಿ")
    assert help_res.intent == IntentType.HELP_REQUEST

    safety_res = engine.classify_and_evaluate(beats["count_fruits"], locale, "ನನಗೆ ಭಯವಾಗ್ತಿದೆ ಅಮ್ಮ ಬೇಕು")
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
    assert len(client.get("/api/v1/stories?includeDisabled=true").json()) == 1
    assert client.post("/api/v1/sessions", json={"storyId": "muni_and_the_lost_star"}).status_code == 403

    # Kid-readable preferences reflect updated waitTimeoutSeconds without exposing PIN
    prefs = client.get("/api/v1/kid/preferences").json()
    assert prefs["waitTimeoutSeconds"] == 20
    assert "pin" not in prefs


def test_meta_intents_do_not_consume_attempts(tmp_path: Path):
    app = create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "test.db")
    client = TestClient(app)
    sid = client.post("/api/v1/sessions", json={"storyId": "muni_and_the_lost_star"}).json()["session"]["sessionId"]
    client.post(f"/api/v1/sessions/{sid}/advance")  # -> meet_twi
    client.post(f"/api/v1/sessions/{sid}/advance")  # -> find_star_choice
    client.post(f"/api/v1/sessions/{sid}/choice", json={"optionId": "sparkling_path"})
    client.post(f"/api/v1/sessions/{sid}/advance")  # now at gate_sound

    repeat_turn = client.post(f"/api/v1/sessions/{sid}/answer", json={"transcript": "ಮತ್ತೆ ಹೇಳಿ"}).json()
    assert repeat_turn["outcome"] == "repeat"
    assert repeat_turn["session"]["attempts"] == 0

    help_turn = client.post(f"/api/v1/sessions/{sid}/answer", json={"transcript": "ಗೊತ್ತಾಗ್ತಿಲ್ಲ"}).json()
    assert help_turn["outcome"] == "hint"
    assert help_turn["session"]["attempts"] == 0
    assert help_turn["session"]["hintsUsed"] == 1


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
