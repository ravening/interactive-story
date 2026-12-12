import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.models.settings import ParentSettings
from app.services.settings_store import SettingsStore
from app.services.story_repository import StoryRepository
from app.services.story_enablement import reconcile_known_stories

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTENT_DIR = REPO_ROOT / "content"
ALL_TITLES = [summary.storyId for summary in StoryRepository(CONTENT_DIR).list_summaries()]


def _store(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / "settings.db")


def test_library_ships_nine_titles(tmp_path: Path):
    assert len(ALL_TITLES) == 9, f"expected nine approved titles, found {ALL_TITLES}"


def test_fresh_install_gets_every_story(tmp_path: Path):
    store = _store(tmp_path)
    settings = reconcile_known_stories(store, ALL_TITLES)

    assert set(settings.enabledStories) == set(ALL_TITLES)
    assert set(settings.knownStoryIds) == set(ALL_TITLES)
    assert len(settings.enabledStories) == len(ALL_TITLES)
    assert set(store.get_settings().enabledStories) == set(ALL_TITLES)


def test_disabled_story_stays_disabled_when_a_new_one_ships(tmp_path: Path):
    store = _store(tmp_path)
    store.save_settings(
        ParentSettings(
            enabledStories=["muni_and_the_lost_star"],
            knownStoryIds=["muni_and_the_lost_star", "crow_and_the_pot"],
        )
    )

    settings = reconcile_known_stories(store, ["muni_and_the_lost_star", "crow_and_the_pot", "lion_and_the_little_mouse"])

    assert set(settings.enabledStories) == {"muni_and_the_lost_star", "lion_and_the_little_mouse"}
    assert "crow_and_the_pot" in settings.knownStoryIds
    assert "crow_and_the_pot" not in settings.enabledStories


def test_reconcile_is_idempotent_across_restarts(tmp_path: Path):
    store = _store(tmp_path)
    first = reconcile_known_stories(store, ALL_TITLES)
    second = reconcile_known_stories(SettingsStore(tmp_path / "settings.db"), ALL_TITLES)

    assert second.enabledStories == first.enabledStories
    assert second.knownStoryIds == first.knownStoryIds


def test_upgraded_database_gains_new_titles_without_losing_decisions(tmp_path: Path):
    db_path = tmp_path / "settings.db"
    store = _store(tmp_path)
    # An install from before knownStoryIds existed: the JSON simply has no such key.
    legacy = ParentSettings(enabledStories=["muni_and_the_lost_star"]).model_dump()
    legacy.pop("knownStoryIds")
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE parent_config SET settings_json = ? WHERE id = 1", (json.dumps(legacy),))

    settings = reconcile_known_stories(store, ALL_TITLES)

    assert set(settings.enabledStories) == set(ALL_TITLES)
    assert set(settings.knownStoryIds) == set(ALL_TITLES)


def test_kid_surface_exposes_enabled_stories_only(tmp_path: Path):
    app = create_app(content_dir=CONTENT_DIR, db_path=tmp_path / "api.db")
    store: SettingsStore = app.state.settings_store
    current = store.get_settings()
    known = [summary.storyId for summary in app.state.story_repo.list_summaries()]
    store.save_settings(current.model_copy(update={"enabledStories": [], "knownStoryIds": known}))

    client = TestClient(app)
    assert client.get("/api/v1/stories").json() == []
    assert "knownStoryIds" not in client.get("/api/v1/kid/preferences").json()
