from pathlib import Path
from fastapi.testclient import TestClient

from app.main import create_app

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"


def make_client(tmp_path: Path) -> TestClient:
    app = create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "test.db")
    return TestClient(app)


def test_health_and_story_listing(tmp_path: Path):
    client = make_client(tmp_path)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["language"] == "kn-IN"

    stories = client.get("/api/v1/stories")
    assert stories.status_code == 200
    data = stories.json()
    assert len(data) == 1
    assert data[0]["storyId"] == "muni_and_the_lost_star"
    assert "ಮುನಿ" in data[0]["title"]


def test_session_lifecycle_and_sqlite_persistence(tmp_path: Path):
    client = make_client(tmp_path)
    created = client.post("/api/v1/sessions", json={"storyId": "muni_and_the_lost_star", "language": "kn-IN"})
    assert created.status_code == 200
    payload = created.json()
    session_id = payload["session"]["sessionId"]
    assert payload["currentBeat"]["id"] == "intro"

    adv = client.post(f"/api/v1/sessions/{session_id}/advance")
    assert adv.status_code == 200
    assert adv.json()["currentBeat"]["id"] == "meet_twi"

    adv2 = client.post(f"/api/v1/sessions/{session_id}/advance")
    assert adv2.status_code == 200
    assert adv2.json()["currentBeat"]["id"] == "find_star_choice"

    choice = client.post(f"/api/v1/sessions/{session_id}/choice", json={"optionId": "sparkling_path"})
    assert choice.status_code == 200
    assert choice.json()["currentBeat"]["id"] == "path_scene"

    # Re-fetch session from SQLite
    fetched = client.get(f"/api/v1/sessions/{session_id}")
    assert fetched.status_code == 200
    assert fetched.json()["session"]["variables"]["route"] == "sparkling_path"

    # Pause & resume
    paused = client.post(f"/api/v1/sessions/{session_id}/pause")
    assert paused.status_code == 200
    assert paused.json()["session"]["status"] == "paused"

    resumed = client.post(f"/api/v1/sessions/{session_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["session"]["status"] == "active"

    # Traverse to count_fruits via voice/sound answers
    client.post(f"/api/v1/sessions/{session_id}/advance")  # -> gate_sound
    client.post(f"/api/v1/sessions/{session_id}/sound", json={"eventType": "clap", "confidence": 0.9, "count": 1})  # -> gate_opens
    client.post(f"/api/v1/sessions/{session_id}/advance")  # -> owl_greeting
    client.post(f"/api/v1/sessions/{session_id}/advance")  # -> owl_sound_question
    client.post(f"/api/v1/sessions/{session_id}/answer", json={"transcript": "ಹೂ ಹೂ"})  # -> owl_happy
    client.post(f"/api/v1/sessions/{session_id}/advance")  # -> stomp_movement
    client.post(f"/api/v1/sessions/{session_id}/answer", json={"transcript": "ಢಮ್ ಢಮ್"})  # -> cross_stream_narration
    client.post(f"/api/v1/sessions/{session_id}/advance")  # -> count_fruits

    wrong_count = client.post(f"/api/v1/sessions/{session_id}/touch", json={"targetId": "count_2", "value": "2"})
    assert wrong_count.status_code == 200
    assert wrong_count.json()["outcome"] == "retry"
    assert wrong_count.json()["currentBeat"]["id"] == "count_fruits"

    right_count = client.post(f"/api/v1/sessions/{session_id}/touch", json={"targetId": "count_3", "value": "3"})
    assert right_count.status_code == 200
    assert right_count.json()["currentBeat"]["id"] == "share_fruit_choice"
