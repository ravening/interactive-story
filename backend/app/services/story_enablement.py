"""Startup reconciliation so a newly shipped story reaches a family that already runs the app.

`enabledStories` is the parent's decision. `knownStoryIds` is what the family has ever been
offered. A story that is on disk but unknown is enabled once; a story the parent disabled
stays disabled because it is already known.
"""

from collections.abc import Iterable

from app.models.settings import ParentSettings
from app.services.settings_store import SettingsStore


def reconcile_known_stories(settings_store: SettingsStore, available_story_ids: Iterable[str]) -> ParentSettings:
    """Enable stories seen for the first time, and leave every earlier decision alone."""
    available = list(available_story_ids)
    settings = settings_store.get_settings()

    known = list(settings.knownStoryIds)
    enabled = list(settings.enabledStories)

    # An install from before this field existed has nothing to compare against: treat the
    # stories it already has as known, so its library does not change behind the parent's back.
    if not known:
        known = [story_id for story_id in available if story_id in enabled]

    new_ids = [story_id for story_id in available if story_id not in known]
    if not new_ids:
        return settings

    enabled.extend(story_id for story_id in new_ids if story_id not in enabled)
    known.extend(new_ids)

    updated = settings.model_copy(update={"knownStoryIds": known, "enabledStories": enabled})
    return settings_store.save_settings(updated)
