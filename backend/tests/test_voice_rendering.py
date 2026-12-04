from pathlib import Path
import subprocess
import wave

import numpy as np
import pytest

from app.services.story_repository import StoryRepository
from app.services.speech_service import (
    VOICE_PROFILES,
    LocalKannadaSpeechService,
    get_voice_profile,
)

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
SAMPLE_RATE = 16000


def write_tone(path: Path, seconds: float = 1.0, freq: float = 220.0) -> None:
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    samples = (0.5 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


def wav_info(path: Path) -> tuple[int, int, float]:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        duration = wf.getnframes() / float(rate)
    return rate, channels, duration


def test_unknown_voice_falls_back_to_female_profile():
    assert get_voice_profile("male").pitch_ratio < 1.0
    assert get_voice_profile("robot").name == "female"


def test_male_profile_preserves_duration_and_output_format(tmp_path: Path):
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    raw = tmp_path / "raw.wav"
    out = tmp_path / "male.wav"
    write_tone(raw, seconds=1.0)

    svc.render_voice_clip(raw, out, VOICE_PROFILES["male"], speed=0.90, sample_rate=SAMPLE_RATE)

    rate, channels, duration = wav_info(out)
    assert rate == 24000
    assert channels == 1
    # asetrate + inverse atempo keeps the clip length, then 0.90x speech slows it
    assert duration == pytest.approx(1.0 / 0.90, rel=0.05)


def test_female_neutral_leaves_clip_untouched(tmp_path: Path):
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    raw = tmp_path / "raw.wav"
    out = tmp_path / "female.wav"
    write_tone(raw, seconds=0.5)

    svc.render_voice_clip(raw, out, VOICE_PROFILES["female"], speed=1.0, sample_rate=SAMPLE_RATE)

    assert out.exists()
    assert not raw.exists()
    assert wav_info(out)[2] == pytest.approx(0.5, rel=0.02)


def test_ffmpeg_failure_degrades_to_unprocessed_clip(tmp_path: Path, monkeypatch):
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    raw = tmp_path / "raw.wav"
    out = tmp_path / "degraded.wav"
    write_tone(raw, seconds=0.4)

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("ffmpeg missing")

    monkeypatch.setattr(subprocess, "run", boom)
    svc.render_voice_clip(raw, out, VOICE_PROFILES["male"], speed=0.90, sample_rate=SAMPLE_RATE)

    assert out.exists()
    assert wav_info(out)[2] == pytest.approx(0.4, rel=0.02)


def test_profile_filters_match_voice():
    assert VOICE_PROFILES["female"].pitch_filters(SAMPLE_RATE) == []
    male_filters = VOICE_PROFILES["male"].pitch_filters(SAMPLE_RATE)
    assert male_filters[0] == "asetrate=13760"
    assert male_filters[1] == "aresample=16000"
    assert male_filters[2].startswith("atempo=1.16")


def test_pre_render_writes_voice_specific_directories(tmp_path: Path, monkeypatch):
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story("muni_and_the_lost_star", "kn-IN")
    svc = LocalKannadaSpeechService(tmp_path / "cache", tmp_path)

    calls: list[tuple[str, Path]] = []

    def fake_synth(text, speed=0.90, voice="female", pronunciation_overrides=None, story_lexicon=None, output_path=None, engine=None):
        calls.append((voice, output_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"0" * 2048)
        return output_path

    monkeypatch.setattr(svc, "synthesize_kannada_wav", fake_synth)
    files = svc.pre_render_story_audio(story, locale, voice="male")

    expected = sum(1 for beat in story.beats if beat.audioKey)
    assert len(files) == expected == len(calls)
    assert all(path.startswith("audio/kn-IN/male/") for path in files)
    assert all(voice == "male" for voice, _ in calls)
    assert all("audio/kn-IN/male/" in str(path) for _, path in calls)
