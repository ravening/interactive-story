from pathlib import Path

from fastapi.testclient import TestClient

from app.engine.kannada_pronunciation import prepare_kannada_for_tts, pronunciation_candidates
from app.main import create_app

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"


def test_candidates_offer_distinct_respellings():
    candidates = pronunciation_candidates("ಟ್ವಿ")
    assert candidates
    assert all(candidate != "ಟ್ವಿ" for candidate in candidates)
    assert len(candidates) == len(set(candidates))
    assert "ಟ್ವೀ" in candidates


def test_candidates_never_return_more_than_three():
    assert 1 <= len(pronunciation_candidates("ಮಿಣುಕು ಹುಳು")) <= 3


def test_candidates_for_empty_word_are_empty():
    assert pronunciation_candidates("   ") == []


def test_a_picked_candidate_is_what_the_voice_reads():
    chosen = pronunciation_candidates("ಟ್ವಿ")[0]
    assert prepare_kannada_for_tts("ಟ್ವಿ ಬಂತು", {"ಟ್ವಿ": chosen}) == f"{chosen} ಬಂತು"


def test_candidate_endpoint_returns_respellings(tmp_path: Path):
    client = TestClient(create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "lab.db"))
    response = client.post("/api/v1/speech/pronunciation-candidates", json={"word": "ಮಿಣುಕು"})
    assert response.status_code == 200
    body = response.json()
    assert body["word"] == "ಮಿಣುಕು"
    assert body["candidates"] and all(isinstance(item, str) for item in body["candidates"])


def test_candidate_endpoint_requires_a_word(tmp_path: Path):
    client = TestClient(create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "lab2.db"))
    assert client.post("/api/v1/speech/pronunciation-candidates", json={}).status_code == 422
