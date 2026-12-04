import shutil
from pathlib import Path
import wave

import pytest
import yaml

from app.engine.story_engine import StoryEngine
from app.models.story import BeatDefinition, BeatType, RewardDef, StoryDefinition, TransitionConfig
from app.services.story_repository import StoryRepository
from scripts.prerender_audio import main

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
TEMPLATE_DIR = CONTENT_DIR / "stories" / "_template"


def _two_beat_story(reward_on_intro: bool) -> tuple[StoryDefinition, list[str]]:
    reward = RewardDef(
        id="star_friend_badge",
        titleKey="rewards.star_friend_badge.title",
        descriptionKey="rewards.star_friend_badge.description",
    )
    intro = BeatDefinition(
        id="intro",
        type=BeatType.NARRATION,
        illustration="illustrations/cover.svg",
        textKey="beats.intro.narration",
        transitions=TransitionConfig(next="ending"),
        reward=reward if reward_on_intro else None,
    )
    ending = BeatDefinition(
        id="ending",
        type=BeatType.ENDING,
        illustration="illustrations/ending.svg",
        textKey="beats.ending.narration",
        reward=reward if not reward_on_intro else None,
    )
    story = StoryDefinition(storyId="reward_probe", startBeatId="intro", beats=[intro, ending])
    return story, []


def test_a_reward_on_a_middle_beat_unlocks_when_that_scene_ends():
    story, _ = _two_beat_story(reward_on_intro=True)
    repo = StoryRepository(CONTENT_DIR)
    _template_story, locale = repo.get_story("muni_and_the_lost_star")

    engine = StoryEngine()
    session = engine.create_session(story)
    engine.start_session(story, locale, session)
    assert session.unlockedRewards == []

    result = engine.advance_narration(story, locale, session)
    assert "star_friend_badge" in session.unlockedRewards
    assert "star_friend_badge" in result.session.unlockedRewards


def test_an_ending_reward_still_unlocks_once():
    story, _ = _two_beat_story(reward_on_intro=False)
    repo = StoryRepository(CONTENT_DIR)
    _template_story, locale = repo.get_story("muni_and_the_lost_star")

    engine = StoryEngine()
    session = engine.create_session(story)
    engine.start_session(story, locale, session)
    engine.advance_narration(story, locale, session)

    assert session.unlockedRewards.count("star_friend_badge") == 1


def test_force_deletes_the_existing_clip_before_rendering(tmp_path: Path, monkeypatch):
    """synthesize_kannada_wav keeps an existing output file, so --force must clear it first."""
    stories = tmp_path / "content" / "stories"
    stories.mkdir(parents=True)
    story_dir = stories / "probe_story"
    shutil.copytree(TEMPLATE_DIR, story_dir)
    story_file = story_dir / "story.yaml"
    story_file.write_text(
        story_file.read_text(encoding="utf-8")
        .replace("storyId: _template", "storyId: probe_story")
        .replace("    textKey: beats.intro.narration\n", "    textKey: beats.intro.narration\n    audioKey: audio/kn-IN/intro.wav\n", 1)
    )

    clip = story_dir / "audio" / "kn-IN" / "female" / "intro.wav"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"stale clip bytes" * 100)

    rendered: list[Path] = []

    class FakeSpeech:
        def __init__(self, **kwargs) -> None:
            pass

        def synthesize_kannada_wav(self, text, speed, voice, story_lexicon, output_path, engine=None):
            rendered.append(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(output_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"\x00\x00" * 24000)
            return output_path

    monkeypatch.setattr("scripts.prerender_audio.LocalKannadaSpeechService", FakeSpeech)

    assert main(["--content-dir", str(tmp_path / "content"), "--story", "probe_story", "--voice", "female", "--force"]) == 0
    assert rendered == [clip]
    with wave.open(str(clip)) as handle:
        assert handle.getnframes() == 24000
