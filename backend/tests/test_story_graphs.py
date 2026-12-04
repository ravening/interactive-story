"""Every story on disk must play start to finish in Kannada, romanized and English.

These tests are graph-driven: they read the content folder, so a newly added story is
covered without touching this file.
"""

from pathlib import Path

import pytest

from app.models.story import BeatType
from app.services.story_repository import StoryRepository
from scripts.story_walker import SPELLINGS, choice_beats, play_story
from scripts.validate_stories import validate_content_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTENT_DIR = REPO_ROOT / "content"

REPO = StoryRepository(CONTENT_DIR)
STORY_IDS = [summary.storyId for summary in REPO.list_summaries()]

SPELLING_CASES = [(story_id, spelling) for story_id in STORY_IDS for spelling in SPELLINGS]
def test_content_folder_has_stories():
    assert STORY_IDS, "no playable stories found under content/stories"


@pytest.mark.parametrize("story_id, spelling", SPELLING_CASES)
def test_story_reaches_an_ending_in_every_spelling(story_id: str, spelling: str):
    walk = play_story(REPO, story_id, spelling=spelling)
    story, _locale = REPO.get_story(story_id)

    assert story.beat_map()[walk.ending_beat].type == BeatType.ENDING
    assert walk.visited[0] == story.startBeatId
    assert walk.praise_lines, f"{story_id}/{spelling}: a correct answer produced no praise"


@pytest.mark.parametrize("story_id", STORY_IDS)
def test_all_choice_branches_converge(story_id: str):
    endings = set()
    for beat in choice_beats(REPO, story_id):
        for index in range(len(beat.interaction.options)):
            walk = play_story(REPO, story_id, spelling="kannada", picks={beat.id: index})
            assert walk.ending_beat == walk.visited[-1]
            endings.add(walk.ending_beat)
    assert len(endings) == 1, f"{story_id}: branches end in different beats: {endings}"


@pytest.mark.parametrize("story_id", STORY_IDS)
def test_story_only_relies_on_intro_and_ending_ids(story_id: str):
    walk = play_story(REPO, story_id)
    assert walk.visited[0] == "intro"
    assert walk.visited[-1] == "ending"


def test_validator_passes_on_every_story():
    reports = validate_content_dir(CONTENT_DIR)
    problems = "\n".join(issue.format() for report in reports for issue in report.errors)
    assert not problems, problems


def test_validator_failure_names_story_and_beat(tmp_path: Path):
    import shutil

    import yaml

    stories = tmp_path / "content" / "stories"
    stories.mkdir(parents=True)
    target = stories / "broken_story"
    shutil.copytree(CONTENT_DIR / "stories" / "_template", target)
    story_file = target / "story.yaml"
    story_file.write_text(story_file.read_text(encoding="utf-8").replace("storyId: _template", "storyId: broken_story"))
    locale_file = target / "kn-IN.yaml"
    data = yaml.safe_load(locale_file.read_text(encoding="utf-8"))
    data["beats"]["ask_bird"].pop("romanizedPatterns")
    locale_file.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    issues = [issue.format() for report in validate_content_dir(tmp_path / "content") for issue in report.errors]
    assert any("broken_story" in issue and "ask_bird" in issue for issue in issues), issues
