from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import create_app
from app.models.settings import ParentSettings
from app.models.story import BeatDefinition
from app.services.audio_paths import beat_audio_path

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"


def make_client(tmp_path: Path) -> TestClient:
    app = create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "test.db")
    return TestClient(app)


def test_voice_gender_defaults_to_female_and_rejects_unknown_values():
    assert ParentSettings().voiceGender == "female"
    assert ParentSettings(voiceGender="male").voiceGender == "male"
    with pytest.raises(ValidationError):
        ParentSettings(voiceGender="child")


def test_beat_audio_path_inserts_voice_segment():
    beat = BeatDefinition(
        id="intro",
        type="narration",
        illustration="illustrations/intro_night_sky.svg",
        textKey="beats.intro.narration",
        audioKey="audio/kn-IN/intro.wav",
    )
    assert beat_audio_path(beat, "female") == "audio/kn-IN/female/intro.wav"
    assert beat_audio_path(beat, "male") == "audio/kn-IN/male/intro.wav"
    assert beat_audio_path(BeatDefinition(id="x", type="narration", illustration="a.svg", textKey="t"), "male") is None


def test_session_inherits_parent_voice_and_exposes_voice_audio_url(tmp_path: Path):
    client = make_client(tmp_path)
    settings = client.get("/api/v1/parent/settings", headers={"X-Parent-Pin": "1234"}).json()
    settings["voiceGender"] = "male"
    saved = client.put("/api/v1/parent/settings", json=settings, headers={"X-Parent-Pin": "1234"})
    assert saved.status_code == 200
    assert saved.json()["voiceGender"] == "male"

    turn = client.post("/api/v1/sessions", json={"storyId": "muni_and_the_lost_star"}).json()
    assert turn["session"]["voiceGender"] == "male"
    assert turn["currentBeat"]["audioUrl"] == (
        "/content/stories/muni_and_the_lost_star/audio/kn-IN/male/intro.wav"
    )

    fetched = client.get(f"/api/v1/sessions/{turn['session']['sessionId']}").json()
    assert fetched["session"]["voiceGender"] == "male"
    assert "/audio/kn-IN/male/" in fetched["currentBeat"]["audioUrl"]


def test_kid_preferences_expose_voice_gender_without_pin(tmp_path: Path):
    client = make_client(tmp_path)
    prefs = client.get("/api/v1/kid/preferences").json()
    assert prefs["voiceGender"] == "female"
    assert "pin" not in prefs
    assert "pronunciationOverrides" not in prefs
