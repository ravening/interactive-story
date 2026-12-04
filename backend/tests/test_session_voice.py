from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "voice.db"))


def _start(tmp_path: Path) -> tuple[TestClient, str]:
    client = _client(tmp_path)
    created = client.post("/api/v1/sessions", json={"storyId": "muni_and_the_lost_star", "language": "kn-IN"})
    assert created.status_code == 200
    return client, created.json()["session"]["sessionId"]


def test_switching_voice_changes_the_narration_url(tmp_path: Path):
    client, session_id = _start(tmp_path)
    before = client.get(f"/api/v1/sessions/{session_id}").json()
    assert before["currentBeat"]["audioUrl"].startswith("/content/stories/muni_and_the_lost_star/audio/kn-IN/female/")

    switched = client.post(f"/api/v1/sessions/{session_id}/voice", json={"voice": "male"})
    assert switched.status_code == 200
    body = switched.json()
    assert body["outcome"] == "voice_changed"
    assert body["session"]["voiceGender"] == "male"
    assert body["currentBeat"]["audioUrl"].startswith("/content/stories/muni_and_the_lost_star/audio/kn-IN/male/")

    again = client.get(f"/api/v1/sessions/{session_id}")
    assert again.json()["session"]["voiceGender"] == "male"


def test_voice_switch_does_not_touch_parent_settings(tmp_path: Path):
    client, session_id = _start(tmp_path)
    before = client.get("/api/v1/kid/preferences").json()["voiceGender"]
    client.post(f"/api/v1/sessions/{session_id}/voice", json={"voice": "male"})
    assert client.get("/api/v1/kid/preferences").json()["voiceGender"] == before == "female"


def test_unknown_voice_is_rejected(tmp_path: Path):
    client, session_id = _start(tmp_path)
    assert client.post(f"/api/v1/sessions/{session_id}/voice", json={"voice": "robot"}).status_code == 422


def test_voice_switch_is_blocked_while_a_grown_up_is_needed(tmp_path: Path):
    client, session_id = _start(tmp_path)
    assert client.post(f"/api/v1/sessions/{session_id}/safety-escalate", json={"reason": "child_safety_trigger"}).status_code == 200
    assert client.post(f"/api/v1/sessions/{session_id}/voice", json={"voice": "male"}).status_code == 400
