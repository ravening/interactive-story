from pathlib import Path
import shutil

import pytest

from app.services.story_repository import StoryRepository
from scripts.prerender_audio import main, plan_clips

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTENT_DIR = REPO_ROOT / "content"


def _muni_story():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story("muni_and_the_lost_star")
    return repo, [(story, locale, CONTENT_DIR / "stories" / story.storyId)]


def test_every_audio_beat_is_planned_for_both_voices():
    _, stories = _muni_story()
    story = stories[0][0]
    plans = plan_clips(stories, ("female", "male"), force=False)

    beats_with_audio = [beat for beat in story.beats if beat.audioKey]
    assert len(plans) == len(beats_with_audio) * 2
    assert {plan.voice for plan in plans} == {"female", "male"}
    for plan in plans:
        assert plan.path.parent.name == plan.voice
        assert plan.path.parent.parent.name == "kn-IN"


def test_female_clips_exist_after_the_render():
    _, stories = _muni_story()
    plans = [p for p in plan_clips(stories, ("female",), force=False) if p.voice == "female"]
    missing = [plan.path for plan in plans if not plan.path.exists()]
    assert not missing, f"render the female voice first: {missing[:3]}"


def test_force_ignores_existing_clips():
    _, stories = _muni_story()
    plans = plan_clips(stories, ("female",), force=True)
    assert plans and not any(plan.exists for plan in plans)


def test_dry_run_writes_nothing(tmp_path: Path, capsys):
    # YAML only: planning needs the beat graph, never the rendered clips
    story_dir = tmp_path / "content" / "stories" / "muni_and_the_lost_star"
    story_dir.mkdir(parents=True)
    for name in ("story.yaml", "kn-IN.yaml"):
        shutil.copy(CONTENT_DIR / "stories" / "muni_and_the_lost_star" / name, story_dir / name)

    exit_code = main(["--content-dir", str(tmp_path / "content"), "--voice", "male", "--dry-run"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "to render" in output
    assert "render muni_and_the_lost_star" in output
    assert not (story_dir / "audio").exists()


def test_unknown_story_id_is_rejected():
    with pytest.raises(SystemExit) as excinfo:
        main(["--story", "not_a_story", "--dry-run"])
    assert "Unknown story id" in str(excinfo.value)
