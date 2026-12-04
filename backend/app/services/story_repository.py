from pathlib import Path
import yaml

from app.engine.kannada_guard import ensure_kannada_only
from app.models.story import BeatType, LocaleBundle, StoryDefinition, StorySummary


class StoryValidationError(ValueError):
    """Raised when a story definition or locale file fails integrity checks."""


class StoryRepository:
    """Loads and validates YAML stories and Kannada locale bundles from disk."""

    def __init__(self, content_dir: Path) -> None:
        self.content_dir = content_dir
        self._stories: dict[str, StoryDefinition] = {}
        self._locales: dict[tuple[str, str], LocaleBundle] = {}
        self.reload()

    def reload(self) -> None:
        self._stories.clear()
        self._locales.clear()
        stories_root = self.content_dir / "stories"
        if not stories_root.exists():
            return

        for story_dir in sorted(stories_root.iterdir()):
            if not story_dir.is_dir():
                continue
            # Folders prefixed with "_" hold templates and drafts, never playable stories
            if story_dir.name.startswith("_"):
                continue
            story_file = story_dir / "story.yaml"
            if not story_file.exists():
                continue
            raw_story = yaml.safe_load(story_file.read_text(encoding="utf-8"))
            story = StoryDefinition.model_validate(raw_story)

            for lang in story.supportedLanguages:
                locale_file = story_dir / f"{lang}.yaml"
                if not locale_file.exists():
                    raise StoryValidationError(f"Missing locale file '{locale_file}'")
                raw_locale = yaml.safe_load(locale_file.read_text(encoding="utf-8"))
                locale = LocaleBundle.model_validate(raw_locale)
                self._validate_story_with_locale(story, locale)
                self._locales[(story.storyId, lang)] = locale

            self._stories[story.storyId] = story

    def list_summaries(self, language: str = "kn-IN") -> list[StorySummary]:
        summaries: list[StorySummary] = []
        for story in self._stories.values():
            locale = self._locales.get((story.storyId, language))
            if not locale:
                continue
            start_beat = story.beat_map()[story.startBeatId]
            summaries.append(
                StorySummary(
                    storyId=story.storyId,
                    language=language,
                    title=locale.title,
                    subtitle=locale.subtitle,
                    theme=locale.theme,
                    ageRange=story.ageRange,
                    estimatedDurationMinutes=story.estimatedDurationMinutes,
                    totalBeats=len(story.beats),
                    coverIllustration=f"/content/stories/{story.storyId}/{start_beat.illustration}",
                )
            )
        return summaries

    def get_story(self, story_id: str, language: str = "kn-IN") -> tuple[StoryDefinition, LocaleBundle]:
        story = self._stories.get(story_id)
        locale = self._locales.get((story_id, language))
        if not story or not locale:
            raise KeyError(f"Story '{story_id}' ({language}) not found")
        return story, locale

    def _validate_story_with_locale(self, story: StoryDefinition, locale: LocaleBundle) -> None:
        beat_map = story.beat_map()
        if story.startBeatId not in beat_map:
            raise StoryValidationError(f"startBeatId '{story.startBeatId}' not found in '{story.storyId}'")
        if not any(b.type == BeatType.ENDING for b in story.beats):
            raise StoryValidationError(f"Story '{story.storyId}' must have at least one ending beat")

        ensure_kannada_only(locale.title)
        ensure_kannada_only(locale.subtitle)

        for beat in story.beats:
            ensure_kannada_only(locale.resolve_key(beat.textKey))
            if beat.hintKey:
                ensure_kannada_only(locale.resolve_key(beat.hintKey))

            for target_id in [beat.transitions.next, beat.transitions.onSuccess, beat.transitions.onMaxAttempts]:
                if target_id and target_id not in beat_map:
                    raise StoryValidationError(f"Beat '{beat.id}' points to unknown beat '{target_id}'")
            for branch_target in beat.transitions.branches.values():
                if branch_target not in beat_map:
                    raise StoryValidationError(f"Beat '{beat.id}' branch points to unknown beat '{branch_target}'")

            if beat.interaction:
                for opt in beat.interaction.options:
                    ensure_kannada_only(locale.resolve_key(opt.labelKey))
                for qc in beat.interaction.quickChoices:
                    ensure_kannada_only(locale.resolve_key(qc.labelKey))

            if beat.reward:
                ensure_kannada_only(locale.resolve_key(beat.reward.titleKey))
                ensure_kannada_only(locale.resolve_key(beat.reward.descriptionKey))
