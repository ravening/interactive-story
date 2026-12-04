"""Engine dispatch for Kannada TTS: Svara by default, mms when Svara cannot run."""

from pathlib import Path

import pytest

import app.services.speech_service as speech_service
from app.services.speech_service import DEFAULT_TTS_ENGINE, LocalKannadaSpeechService
from app.services.svara_tts import SvaraUnavailable

KANNADA_LINE = "ಮುನಿ ಮತ್ತು ಟ್ವಿಂಕಲ್ ಒಳ್ಳೆಯ ಗೆಳೆಯರು"


@pytest.fixture()
def service(tmp_path: Path) -> LocalKannadaSpeechService:
    return LocalKannadaSpeechService(cache_dir=tmp_path / "cache", content_dir=tmp_path)


@pytest.fixture()
def recorder(monkeypatch: pytest.MonkeyPatch):
    """Record which engine rendered, without loading a real model."""

    class Recorder:
        def __init__(self) -> None:
            self.engines: list[str] = []
            self.paths: list[Path] = []

        def install(self, service: LocalKannadaSpeechService, fail_svara: bool = False) -> None:
            def fake_svara(prepared: str, voice: str, speed: float, target_path: Path) -> None:
                self.engines.append("svara")
                self.paths.append(target_path)
                if fail_svara:
                    raise SvaraUnavailable("model not loaded in this test")
                target_path.write_bytes(b"\x00" * 4096)

            def fake_mms(prepared: str, speed: float, profile, target_path: Path) -> None:
                self.engines.append("mms")
                self.paths.append(target_path)
                target_path.write_bytes(b"\x00" * 4096)

            monkeypatch.setattr(service, "_render_svara", fake_svara)
            monkeypatch.setattr(service, "_render_mms", fake_mms)

    return Recorder()


def test_mms_is_the_shipped_default(service, recorder):
    """mms measured clearer than svara on real lines and renders ~15x faster."""
    recorder.install(service)
    assert DEFAULT_TTS_ENGINE == "mms-tts-kan"

    service.synthesize_kannada_wav(text=KANNADA_LINE)

    assert recorder.engines == ["mms"]


def test_a_parent_can_choose_svara(service, recorder):
    recorder.install(service)

    service.synthesize_kannada_wav(text=KANNADA_LINE, engine="svara")

    assert recorder.engines == ["svara"]


def test_svara_failure_falls_back_instead_of_breaking_the_turn(service, recorder):
    recorder.install(service, fail_svara=True)

    path = service.synthesize_kannada_wav(text=KANNADA_LINE, engine="svara")

    assert recorder.engines == ["svara", "mms"]
    assert path.exists() and path.stat().st_size > 1024


def test_missing_mlx_stack_degrades_to_mms(service, recorder, monkeypatch):
    recorder.install(service)
    monkeypatch.setattr(speech_service, "svara_available", lambda: False)

    service.synthesize_kannada_wav(text=KANNADA_LINE, engine="svara")

    assert recorder.engines == ["mms"]


def test_engine_is_part_of_the_cache_key(service, recorder):
    recorder.install(service)

    svara_path = service.synthesize_kannada_wav(text=KANNADA_LINE, engine="svara")
    mms_path = service.synthesize_kannada_wav(text=KANNADA_LINE, engine="mms-tts-kan")
    cached_path = service.synthesize_kannada_wav(text=KANNADA_LINE, engine="svara")

    assert svara_path != mms_path, "an mms clip must never be served as a svara clip"
    assert cached_path == svara_path
    assert recorder.engines == ["svara", "mms"], "the second svara render must come from cache"


def test_a_svara_fallback_is_not_stored_under_the_svara_cache_key(service, recorder):
    """Restoring Svara later must render again instead of serving the fallback clip."""
    recorder.install(service, fail_svara=True)

    path = service.synthesize_kannada_wav(text=KANNADA_LINE, engine="svara")

    prepared = service._prepared(KANNADA_LINE)
    assert path.stem == service._fingerprint(prepared, 0.90, "female", "mms-tts-kan")
    assert path.stem != service._fingerprint(prepared, 0.90, "female", "svara")
