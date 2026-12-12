from pathlib import Path
import subprocess
import threading
import wave

import numpy as np
import pytest

import app.services.speech_service as speech_service
from app.services.story_repository import StoryRepository
from app.services.speech_service import (
    VOICE_PROFILES,
    LocalKannadaSpeechService,
    RenderedClip,
    VoiceRenderError,
    get_voice_profile,
)

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
SAMPLE_RATE = 16000
KANNADA_LINE = "ಮುನಿ ಮತ್ತು ಟ್ವಿಂಕಲ್ ಒಳ್ಳೆಯ ಗೆಳೆಯರು"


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


def staging_files(directory: Path) -> list[Path]:
    return [path for path in directory.iterdir() if path.name.startswith(".")]


def test_multi_sentence_render_inserts_a_fixed_pause_between_sentences(tmp_path: Path, monkeypatch):
    """The renderer must not trust VITS to pause at '.': it joins sentences itself."""
    from types import SimpleNamespace

    svc = LocalKannadaSpeechService(cache_dir=tmp_path / "cache", content_dir=CONTENT_DIR)
    svc._tts_model = SimpleNamespace(config=SimpleNamespace(sampling_rate=SAMPLE_RATE))
    svc._tts_tokenizer = object()
    calls: list[str] = []

    def fake_segment(text: str) -> np.ndarray:
        calls.append(text)
        return np.full(SAMPLE_RATE, 0.5, dtype=np.float32)  # 1s of tone per sentence

    monkeypatch.setattr(svc, "_render_mms_segment", fake_segment)
    out = svc.synthesize_kannada_wav(
        text="ಸಂಜೆ ಆಯ್ತು. ಮುನಿ ಆಕಾಶ ನೋಡ್ತಾ ಇತ್ತು.",
        speed=1.0,
        voice="female",
        force=True,
    )
    assert calls == ["ಸಂಜೆ ಆಯ್ತು.", "ಮುನಿ ಆಕಾಶ ನೋಡ್ತಾ ಇತ್ತು."]
    _rate, _channels, duration = wav_info(out)
    # 1s tone + 0.45s inserted pause + 1s tone (speed 1.0: no ffmpeg stage)
    assert duration == pytest.approx(2.45, abs=0.05)
    with wave.open(str(out), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    silent = np.where(samples == 0)[0]
    assert silent.size > SAMPLE_RATE * 0.35  # a real silent gap, not a model artefact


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


def test_ffmpeg_failure_never_publishes_a_clip(tmp_path: Path, monkeypatch):
    """An unprocessed clip under a cache key that promises a male, slowed voice is permanent."""
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    raw = tmp_path / "raw.wav"
    out = tmp_path / "degraded.wav"
    write_tone(raw, seconds=0.4)

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("ffmpeg missing")

    monkeypatch.setattr(subprocess, "run", boom)

    with pytest.raises(VoiceRenderError):
        svc.render_voice_clip(raw, out, VOICE_PROFILES["male"], speed=0.90, sample_rate=SAMPLE_RATE)

    assert not out.exists(), "a failed render must not occupy the cache key"
    assert raw.exists(), "the raw clip is left for the caller"
    assert staging_files(tmp_path) == [], "no ffmpeg staging file is left behind"


def test_a_failed_render_keeps_the_previous_clip(tmp_path: Path, monkeypatch):
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    raw = tmp_path / "raw.wav"
    out = tmp_path / "existing.wav"
    write_tone(raw, seconds=0.4)
    out.write_bytes(b"old-but-complete")

    def boom(*_args, **_kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr="Invalid argument")

    monkeypatch.setattr(subprocess, "run", boom)

    with pytest.raises(VoiceRenderError):
        svc.render_voice_clip(raw, out, VOICE_PROFILES["male"], speed=0.90, sample_rate=SAMPLE_RATE)

    assert out.read_bytes() == b"old-but-complete", "publishing is atomic, so the old clip survives"


def test_ffmpeg_writes_beside_the_target_not_in_the_temp_dir(tmp_path: Path, monkeypatch):
    """A rename out of the OS temp dir fails with EXDEV when the target is another volume."""
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    raw = tmp_path / "raw.wav"
    out_dir = tmp_path / "content" / "audio"
    out_dir.mkdir(parents=True)
    out = out_dir / "line.wav"
    write_tone(raw, seconds=0.4)

    seen: list[list[str]] = []

    def capture(argv, **_kwargs):
        seen.append([str(part) for part in argv])
        Path(argv[-1]).write_bytes(b"ffmpeg output")

    monkeypatch.setattr(subprocess, "run", capture)
    svc.render_voice_clip(raw, out, VOICE_PROFILES["male"], speed=0.90, sample_rate=SAMPLE_RATE)

    ffmpeg_output = Path(seen[0][-1])
    assert ffmpeg_output.parent == out.parent, "same directory, so the publish is a same-volume rename"
    assert out.read_bytes() == b"ffmpeg output"


def test_a_render_that_fails_leaves_no_cache_entry(tmp_path: Path, monkeypatch):
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)

    def failing_mms(prepared: str, speed: float, profile, target_path: Path) -> None:
        target_path.write_bytes(b"0" * 4096)
        raise VoiceRenderError("ffmpeg could not apply the male pitch filter")

    monkeypatch.setattr(svc, "_render_mms", failing_mms)

    with pytest.raises(VoiceRenderError):
        svc.synthesize_kannada_wav(text=KANNADA_LINE, voice="male")

    assert list(svc.cache_dir.glob("*.wav")) == []
    assert staging_files(svc.cache_dir) == [], "the staging file is cleaned up"


def test_concurrent_renders_publish_one_complete_clip(tmp_path: Path, monkeypatch):
    """Two requests for the same uncached line must never serve a half-written WAV."""
    svc = LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)
    payload = b"RIFF" + b"0" * 8192
    barrier = threading.Barrier(4)

    def slow_mms(prepared: str, speed: float, profile, target_path: Path) -> None:
        barrier.wait(timeout=5)
        target_path.write_bytes(payload)

    monkeypatch.setattr(svc, "_render_mms", slow_mms)
    paths: list[Path] = []
    lock = threading.Lock()

    def render() -> None:
        path = svc.synthesize_kannada_wav(text=KANNADA_LINE)
        with lock:
            paths.append(path)

    threads = [threading.Thread(target=render) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert len(paths) == 4
    assert len(set(paths)) == 1, "one cache entry for one line"
    assert paths[0].read_bytes() == payload
    assert staging_files(svc.cache_dir) == []


def test_profile_filters_match_voice():
    assert VOICE_PROFILES["female"].pitch_filters(SAMPLE_RATE) == []
    male_filters = VOICE_PROFILES["male"].pitch_filters(SAMPLE_RATE)
    assert male_filters[0] == "asetrate=13760"
    assert male_filters[1] == "aresample=16000"
    assert male_filters[2].startswith("atempo=1.16")


def _muni_story():
    repo = StoryRepository(CONTENT_DIR)
    return repo.get_story("muni_and_the_lost_star", "kn-IN")


def _pre_render_service(tmp_path: Path, monkeypatch, calls: list[tuple[str, Path]]):
    """A service whose renderer writes a stand-in file and records what pre-render asked for."""
    svc = LocalKannadaSpeechService(cache_dir=tmp_path / "cache", content_dir=tmp_path)

    def fake_synthesize(**kwargs):
        output_path = kwargs["output_path"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"0" * 2048)
        calls.append((kwargs["voice"], output_path))
        fingerprint = svc.render_fingerprint(
            kwargs["text"],
            kwargs["speed"],
            kwargs["voice"],
            kwargs["engine"],
            kwargs["pronunciation_overrides"],
            kwargs["story_lexicon"],
        )
        return RenderedClip(output_path, "mms-tts-kan", fingerprint)

    monkeypatch.setattr(svc, "_synthesize_line", fake_synthesize)
    return svc


def test_pre_render_writes_voice_specific_directories(tmp_path: Path, monkeypatch):
    story, locale = _muni_story()
    calls: list[tuple[str, Path]] = []
    svc = _pre_render_service(tmp_path, monkeypatch, calls)

    files = svc.pre_render_story_audio(story, locale, voice="male")

    expected = sum(1 for beat in story.beats if beat.audioKey)
    assert len(files) == expected == len(calls)
    assert all(path.startswith("audio/kn-IN/male/") for path in files)
    assert all(voice == "male" for voice, _ in calls)
    assert all("audio/kn-IN/male/" in str(path) for _, path in calls)


def test_pre_render_skips_clips_whose_fingerprint_still_matches(tmp_path: Path, monkeypatch):
    story, locale = _muni_story()
    calls: list[tuple[str, Path]] = []
    svc = _pre_render_service(tmp_path, monkeypatch, calls)

    first = svc.pre_render_story_audio(story, locale, voice="male")
    calls.clear()
    second = svc.pre_render_story_audio(story, locale, voice="male")

    assert calls == [], "unchanged text, engine, voice and speed must not re-render"
    assert first == second


def test_pre_render_re_renders_when_the_engine_changes(tmp_path: Path, monkeypatch):
    story, locale = _muni_story()
    calls: list[tuple[str, Path]] = []
    svc = _pre_render_service(tmp_path, monkeypatch, calls)
    monkeypatch.setattr(speech_service, "svara_available", lambda: True)

    svc.pre_render_story_audio(story, locale, voice="male", engine="mms-tts-kan")
    calls.clear()
    svc.pre_render_story_audio(story, locale, voice="male", engine="svara")

    expected = sum(1 for beat in story.beats if beat.audioKey)
    assert len(calls) == expected, "switching engines must not serve mms audio as svara"


def test_pre_render_re_renders_when_the_speed_changes(tmp_path: Path, monkeypatch):
    story, locale = _muni_story()
    calls: list[tuple[str, Path]] = []
    svc = _pre_render_service(tmp_path, monkeypatch, calls)

    svc.pre_render_story_audio(story, locale, voice="male", speed=0.90)
    calls.clear()
    svc.pre_render_story_audio(story, locale, voice="male", speed=0.80)

    assert calls, "a different speaking speed is a different clip"


def test_force_counts_every_clip_even_when_the_fingerprint_matches(tmp_path: Path, monkeypatch):
    story, locale = _muni_story()
    calls: list[tuple[str, Path]] = []
    svc = _pre_render_service(tmp_path, monkeypatch, calls)

    svc.pre_render_story_audio(story, locale, voice="male")
    calls.clear()
    svc.pre_render_story_audio(story, locale, voice="male", force=True)

    assert len(calls) == sum(1 for beat in story.beats if beat.audioKey)


def test_restoring_svara_after_a_fallback_re_renders(tmp_path: Path, monkeypatch):
    """The mms fallback clip must not be recorded as if Svara had rendered it."""
    story, locale = _muni_story()
    calls: list[tuple[str, Path]] = []
    svc = _pre_render_service(tmp_path, monkeypatch, calls)
    monkeypatch.setattr(speech_service, "svara_available", lambda: False)

    svc.pre_render_story_audio(story, locale, voice="male", engine="svara")
    calls.clear()
    monkeypatch.setattr(speech_service, "svara_available", lambda: True)
    svc.pre_render_story_audio(story, locale, voice="male", engine="svara")

    assert calls, "Svara is back, so its own clips have to be rendered"


def test_a_failed_pre_render_keeps_the_committed_clip(tmp_path: Path, monkeypatch):
    story, locale = _muni_story()
    svc = LocalKannadaSpeechService(cache_dir=tmp_path / "cache", content_dir=tmp_path)
    beat = next(beat for beat in story.beats if beat.audioKey)
    committed = tmp_path / "stories" / story.storyId / beat.audioKey
    committed.parent.mkdir(parents=True)
    committed.write_bytes(b"the clip that already shipped")

    def failing_synthesize(**_kwargs):
        raise VoiceRenderError("ffmpeg is not installed")

    monkeypatch.setattr(svc, "_synthesize_line", failing_synthesize)

    with pytest.raises(VoiceRenderError):
        svc.pre_render_story_audio(story, locale, voice="male", force=True)

    assert committed.read_bytes() == b"the clip that already shipped"
