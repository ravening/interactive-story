"""API behaviour driven by the graph the app loaded, not by a fixed sequence of calls.

The walk reads beat types and transitions from the StoryDefinition the app is serving,
so extra beats spliced into an edge (exactly what content growth does) cannot break it.
"""

from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import yaml

from app.main import create_app
from app.models.story import BeatType
from scripts.story_walker import canonical_answer

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
STORY_ID = "muni_and_the_lost_star"


def make_client(tmp_path: Path, content_dir: Path = CONTENT_DIR) -> TestClient:
    app = create_app(content_dir=content_dir, db_path=tmp_path / "test.db")
    return TestClient(app)


def story_of(client: TestClient):
    """The story and Kannada bundle the app is actually serving."""
    return client.app.state.story_repo.get_story(STORY_ID, "kn-IN")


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


def branch_target(beat, option) -> str:
    """Where the graph sends the child once they pick `option`."""
    target = beat.transitions.branches.get(option.id) or beat.transitions.next
    assert target, f"beat {beat.id!r} declares no target for option {option.id!r}"
    return target


def answer_turn(client: TestClient, session_id: str, story, locale) -> dict:
    """Answer the session's current beat the way a child following the story would."""
    turn = client.get(f"/api/v1/sessions/{session_id}").json()
    beat = story.beat_map()[turn["currentBeat"]["id"]]

    if beat.type is BeatType.NARRATION:
        response = client.post(f"/api/v1/sessions/{session_id}/advance")
    elif beat.type in (BeatType.SOUND_PROMPT, BeatType.MOVEMENT_PROMPT):
        interaction = beat.interaction
        event = (interaction.expectedSoundEvent if interaction else None) or "clap"
        count = max(
            1,
            interaction.minSoundCount if interaction else 1,
            interaction.requiredTaps if interaction else 1,
        )
        response = client.post(
            f"/api/v1/sessions/{session_id}/sound",
            json={"eventType": event, "confidence": 0.95, "count": count},
        )
    elif beat.type is BeatType.CHOICE and beat.interaction:
        response = client.post(
            f"/api/v1/sessions/{session_id}/choice",
            json={"optionId": beat.interaction.options[0].id},
        )
    else:
        transcript = canonical_answer(story.storyId, beat, locale, "kannada")
        response = client.post(f"/api/v1/sessions/{session_id}/answer", json={"transcript": transcript})

    assert response.status_code == 200, response.text
    return response.json()


def walk_to(client: TestClient, session_id: str, story, locale, target_id: str, max_steps: int = 200) -> dict:
    """Play on until the session stands on `target_id`, whatever lies between."""
    turn = client.get(f"/api/v1/sessions/{session_id}").json()
    for _ in range(max_steps):
        if turn["currentBeat"]["id"] == target_id:
            return turn
        turn = answer_turn(client, session_id, story, locale)
    raise AssertionError(f"never reached {target_id!r} in {story.storyId}")


def counting_beat_with_taps(story):
    """The counting beat that offers both a wrong and the right tap."""
    for beat in story.beats:
        if beat.type is not BeatType.COUNTING or not beat.interaction:
            continue
        expected = str(beat.interaction.expectedNumber)
        taps = beat.interaction.quickChoices
        if any(tap.value != expected for tap in taps) and any(tap.value == expected for tap in taps):
            return beat
    raise AssertionError(f"{story.storyId} ships no counting beat with right and wrong taps")


def content_with_inserted_beats(tmp_path: Path) -> Path:
    """A copy of the content folder where two narration beats are spliced after the intro."""
    stories = tmp_path / "content" / "stories"
    target = stories / STORY_ID
    shutil.copytree(CONTENT_DIR / "stories" / STORY_ID, target)

    story_file = target / "story.yaml"
    data = yaml.safe_load(story_file.read_text(encoding="utf-8"))
    intro = next(beat for beat in data["beats"] if beat["id"] == data["startBeatId"])
    original_next = intro["transitions"]["next"]
    inserted_ids = ["inserted_scene_1", "inserted_scene_2"]
    for position, beat_id in enumerate(inserted_ids):
        data["beats"].append(
            {
                "id": beat_id,
                "type": "narration",
                "illustration": intro["illustration"],
                "textKey": intro["textKey"],
                "transitions": {"next": inserted_ids[position + 1] if position + 1 < len(inserted_ids) else original_next},
            }
        )
    intro["transitions"]["next"] = inserted_ids[0]
    story_file.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return tmp_path / "content"


def test_health_and_story_listing(tmp_path: Path):
    client = make_client(tmp_path)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["language"] == "kn-IN"

    stories = client.get("/api/v1/stories")
    assert stories.status_code == 200
    data = stories.json()
    story_ids = [item["storyId"] for item in data]
    assert STORY_ID in story_ids
    assert len(story_ids) == len(client.app.state.story_repo.list_summaries()), "all enabled stories should be listed"
    muni = next(item for item in data if item["storyId"] == STORY_ID)
    assert "ಮುನಿ" in muni["title"]


def test_session_lifecycle_and_sqlite_persistence(tmp_path: Path):
    client = make_client(tmp_path)
    story, locale = story_of(client)

    created = client.post("/api/v1/sessions", json={"storyId": STORY_ID, "language": "kn-IN"})
    assert created.status_code == 200
    payload = created.json()
    session_id = payload["session"]["sessionId"]
    assert payload["currentBeat"]["id"] == "intro"

    route_beat, sparkling_option = choice_offering(story, locale, "ಹೊಳೆಯುವ ದಾರಿ")
    arrived = walk_to(client, session_id, story, locale, route_beat.id)
    assert arrived["currentBeat"]["type"] == "choice"

    choice = client.post(f"/api/v1/sessions/{session_id}/choice", json={"optionId": sparkling_option.id})
    assert choice.status_code == 200
    assert choice.json()["outcome"] == "advanced"
    assert choice.json()["currentBeat"]["id"] == branch_target(route_beat, sparkling_option)

    # Re-fetch session from SQLite
    fetched = client.get(f"/api/v1/sessions/{session_id}")
    assert fetched.status_code == 200
    assert sparkling_option.setVariable, "the sparkling path is expected to record the child's route"
    for name, value in sparkling_option.setVariable.items():
        assert fetched.json()["session"]["variables"][name] == value

    # Pause & resume
    paused = client.post(f"/api/v1/sessions/{session_id}/pause")
    assert paused.status_code == 200
    assert paused.json()["session"]["status"] == "paused"

    resumed = client.post(f"/api/v1/sessions/{session_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["session"]["status"] == "active"

    # Traverse to the counting beat via voice/sound answers, then prove touch retries and moves on
    counting = counting_beat_with_taps(story)
    arrived = walk_to(client, session_id, story, locale, counting.id)
    assert arrived["currentBeat"]["type"] == "counting"

    expected = str(counting.interaction.expectedNumber)
    wrong = next(tap for tap in counting.interaction.quickChoices if tap.value != expected)
    right = next(tap for tap in counting.interaction.quickChoices if tap.value == expected)

    wrong_count = client.post(f"/api/v1/sessions/{session_id}/touch", json={"targetId": wrong.id, "value": wrong.value})
    assert wrong_count.status_code == 200
    assert wrong_count.json()["outcome"] == "retry"
    assert wrong_count.json()["currentBeat"]["id"] == counting.id

    right_count = client.post(f"/api/v1/sessions/{session_id}/touch", json={"targetId": right.id, "value": right.value})
    assert right_count.status_code == 200
    assert right_count.json()["outcome"] == "advanced"
    assert right_count.json()["currentBeat"]["id"] == (counting.transitions.onSuccess or counting.transitions.next)


def test_inserted_narration_beats_are_walked_through_before_the_choice(tmp_path: Path):
    """The same journey over a graph whose edge gained two narration beats."""
    client = make_client(tmp_path, content_with_inserted_beats(tmp_path))
    story, locale = story_of(client)
    inserted = {"inserted_scene_1", "inserted_scene_2"}
    assert inserted <= set(story.beat_map()), "the scratch story must carry the inserted beats"

    created = client.post("/api/v1/sessions", json={"storyId": STORY_ID, "language": "kn-IN"})
    assert created.status_code == 200
    session_id = created.json()["session"]["sessionId"]
    assert created.json()["currentBeat"]["id"] == "intro"

    route_beat, sparkling_option = choice_offering(story, locale, "ಹೊಳೆಯುವ ದಾರಿ")
    arrived = walk_to(client, session_id, story, locale, route_beat.id)

    assert arrived["currentBeat"]["id"] == route_beat.id
    assert inserted <= set(arrived["session"]["completedBeats"]), "the extra beats must have been played"

    choice = client.post(f"/api/v1/sessions/{session_id}/choice", json={"optionId": sparkling_option.id})
    assert choice.status_code == 200
    assert choice.json()["currentBeat"]["id"] == branch_target(route_beat, sparkling_option)
    for name, value in sparkling_option.setVariable.items():
        assert choice.json()["session"]["variables"][name] == value
