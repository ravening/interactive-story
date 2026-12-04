from pathlib import Path
import shutil

import pytest
import yaml

from app.engine.story_engine import StoryEngine
from app.services.story_repository import StoryRepository
from scripts.validate_stories import (
    main,
    validate_content_dir,
    validate_story_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTENT_DIR = REPO_ROOT / "content"
TEMPLATE_DIR = CONTENT_DIR / "stories" / "_template"
MUNI_DIR = CONTENT_DIR / "stories" / "muni_and_the_lost_star"


def _copy_template(tmp_path: Path, name: str = "copied_story") -> Path:
    """Copy the template into a scratch content dir under a playable folder name."""
    stories = tmp_path / "content" / "stories"
    stories.mkdir(parents=True)
    target = stories / name
    shutil.copytree(TEMPLATE_DIR, target)
    story_file = target / "story.yaml"
    story_file.write_text(story_file.read_text(encoding="utf-8").replace("storyId: _template", f"storyId: {name}"))
    return target


def _edit_yaml(path: Path, mutate) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _messages(report) -> str:
    return "\n".join(issue.format() for issue in report.issues)


def test_muni_passes_with_no_errors():
    report = validate_story_dir(MUNI_DIR)
    assert report.ok, _messages(report)
    assert report.beat_count >= 25


def test_template_passes_only_as_a_draft():
    report = validate_story_dir(TEMPLATE_DIR)
    assert report.ok, _messages(report)


def test_content_dir_skips_underscore_folders_unless_asked():
    playable = [report.story_dir.name for report in validate_content_dir(CONTENT_DIR)]
    assert "muni_and_the_lost_star" in playable
    assert not [name for name in playable if name.startswith("_")]

    with_drafts = [report.story_dir.name for report in validate_content_dir(CONTENT_DIR, include_drafts=True)]
    assert {"muni_and_the_lost_star", "_template"} <= set(with_drafts)


def test_story_repository_ignores_the_template_folder():
    repo = StoryRepository(CONTENT_DIR)
    ids = [summary.storyId for summary in repo.list_summaries()]
    assert "muni_and_the_lost_star" in ids
    assert not [story_id for story_id in ids if story_id.startswith("_")]


def test_template_copy_loads_and_plays_end_to_end(tmp_path: Path):
    story_dir = _copy_template(tmp_path, "copied_story")
    repo = StoryRepository(tmp_path / "content")
    story, locale = repo.get_story("copied_story", "kn-IN")

    engine = StoryEngine()
    session = engine.create_session(story)
    result = engine.start_session(story, locale, session)
    assert result.currentBeat.id == "intro"

    result = engine.advance_narration(story, locale, result.session)
    assert result.currentBeat.id == "ask_bird"
    assert result.currentBeat.options  # the keyboard fallback is visible to the child

    result = engine.submit_speech(story, locale, result.session, "ಹಕ್ಕಿ")
    assert result.currentBeat.id == "ending"
    assert result.praiseText


def test_missing_english_patterns_names_story_and_beat(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "kn-IN.yaml",
        lambda data: data["beats"]["ask_bird"].pop("englishPatterns"),
    )

    report = validate_story_dir(story_dir)
    assert not report.ok
    text = _messages(report)
    assert "copied_story" in text
    assert "ask_bird" in text
    assert "englishPatterns" in text


def test_choice_option_missing_from_one_pattern_set_is_an_error(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "story.yaml",
        lambda data: data["beats"].insert(
            1,
            {
                "id": "pick_thing",
                "type": "choice",
                "illustration": "illustrations/cover.svg",
                "textKey": "beats.pick_thing.prompt",
                "interaction": {
                    "mode": "speech",
                    "maxAttempts": 3,
                    "options": [
                        {"id": "bird", "labelKey": "beats.pick_thing.options.bird"},
                        {"id": "tree", "labelKey": "beats.pick_thing.options.tree"},
                    ],
                },
                "transitions": {"branches": {"bird": "ending", "tree": "ending"}, "onMaxAttempts": "ending"},
            },
        ),
    )
    _edit_yaml(
        story_dir / "kn-IN.yaml",
        lambda data: data["beats"].update(
            {
                "pick_thing": {
                    "prompt": "ಯಾರು ಮೇಲೆ ಇದ್ದಾರೆ?",
                    "options": {"bird": "ಹಕ್ಕಿ", "tree": "ಮರ"},
                    "acceptedPatterns": {"bird": ["ಹಕ್ಕಿ"], "tree": ["ಮರ"]},
                    "englishPatterns": {"bird": ["bird"]},
                    "romanizedPatterns": {"bird": ["hakki"], "tree": ["mara"]},
                }
            }
        ),
    )

    report = validate_story_dir(story_dir)
    text = _messages(report)
    assert not report.ok
    assert "englishPatterns has no phrases for option 'tree'" in text


def test_dead_end_and_unreachable_beat_are_reported(tmp_path: Path):
    story_dir = _copy_template(tmp_path)

    def add_broken_beats(data):
        data["beats"].append(
            {
                "id": "floating",
                "type": "narration",
                "illustration": "illustrations/cover.svg",
                "textKey": "beats.intro.narration",
            }
        )
        data["beats"].append(
            {
                "id": "island",
                "type": "narration",
                "illustration": "illustrations/cover.svg",
                "textKey": "beats.intro.narration",
                "transitions": {"next": "ending"},
            }
        )

    _edit_yaml(story_dir / "story.yaml", add_broken_beats)

    report = validate_story_dir(story_dir)
    text = _messages(report)
    assert not report.ok
    assert "copied_story/floating: beat is a dead end" in text
    assert "copied_story/island: beat is unreachable" in text


def test_unknown_transition_target_is_reported(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "story.yaml",
        lambda data: data["beats"][0]["transitions"].update({"next": "nowhere"}),
    )

    report = validate_story_dir(story_dir)
    assert not report.ok
    assert "unknown beat 'nowhere'" in _messages(report)


def test_non_kannada_narration_is_rejected(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "kn-IN.yaml",
        lambda data: data["beats"]["intro"].update({"narration": "Once upon a time"}),
    )

    report = validate_story_dir(story_dir)
    assert not report.ok
    assert "Non-Kannada script" in _messages(report)


def test_interactive_beat_without_fallback_is_reported(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "story.yaml",
        lambda data: data["beats"][1]["transitions"].pop("onMaxAttempts"),
    )

    report = validate_story_dir(story_dir)
    assert not report.ok
    assert "onMaxAttempts" in _messages(report)


def test_missing_illustration_is_reported(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    (story_dir / "illustrations" / "ending.svg").unlink()

    report = validate_story_dir(story_dir)
    assert not report.ok
    assert "illustrations/ending.svg" in _messages(report)


def test_cli_exit_codes_and_story_filter(tmp_path: Path, capsys):
    assert main(["--content-dir", str(CONTENT_DIR)]) == 0
    assert main(["--content-dir", str(CONTENT_DIR), "--story", "not_a_story"]) == 1

    story_dir = _copy_template(tmp_path)
    (story_dir / "illustrations" / "cover.svg").unlink()
    assert main(["--content-dir", str(tmp_path / "content")]) == 1
    assert "cover.svg" in capsys.readouterr().out


def test_long_spoken_text_is_a_plain_language_warning(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    long_text = " ".join(["ಪುಟ್ಟ ಮಗು ಕಾಡಿನಲ್ಲಿ ನಡೆದುಕೊಂಡು ಹೋಯಿತು"] * 6)
    _edit_yaml(story_dir / "kn-IN.yaml", lambda data: data["beats"]["intro"].update({"narration": long_text}))

    report = validate_story_dir(story_dir)
    assert report.ok, "a long beat is a warning, not an error"
    messages = _messages(report)
    assert "keep a spoken beat under" in messages


def test_long_compound_word_is_a_plain_language_warning(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "kn-IN.yaml",
        lambda data: data["beats"]["intro"].update({"narration": "ಮಗು ಆರಾಮವಾಗಿದ್ದಾಳೆ ಎಂದು ಅಮ್ಮ ಹೇಳಿದಳು."}),
    )

    report = validate_story_dir(story_dir)
    messages = _messages(report)
    assert "long word 'ಆರಾಮವಾಗಿದ್ದಾಳೆ'" in messages


def test_written_kannada_word_is_a_plain_language_warning(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "kn-IN.yaml",
        lambda data: data["beats"]["intro"].update({"narration": "ಮಗು ಪರಿಶ್ರಮ ಮಾಡಿತು."}),
    )

    report = validate_story_dir(story_dir)
    assert "written word 'ಪರಿಶ್ರಮ'" in _messages(report)


def test_short_casual_kannada_produces_no_plain_language_warning(tmp_path: Path):
    story_dir = _copy_template(tmp_path)
    _edit_yaml(
        story_dir / "kn-IN.yaml",
        lambda data: data["beats"]["intro"].update({"narration": "ಮಗು ನಗುತ್ತಾ ಹೋಯಿತು. ಅಮ್ಮ ಕೈ ಬೀಸಿದಳು."}),
    )

    report = validate_story_dir(story_dir)
    assert "long word" not in _messages(report)
    assert "written word" not in _messages(report)
