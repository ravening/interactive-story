"""Vaani Kannada Whisper is the configured recognizer, and MLX Whisper is the safety net."""

from pathlib import Path
import sys
import types

import numpy as np
import pytest

import app.services.speech_service as speech_service
from app.models.settings import ParentSettings
from app.services.speech_service import DEFAULT_STT_ENGINE, LocalKannadaSpeechService
from app.services.vaani_stt import VaaniUnavailable, vaani_available


@pytest.fixture()
def service(tmp_path: Path) -> LocalKannadaSpeechService:
    svc = LocalKannadaSpeechService(cache_dir=tmp_path / "cache", content_dir=tmp_path)
    # Bypass ffmpeg: a second of quiet speech is enough for the dispatch assertions.
    svc._decode_audio = lambda audio_bytes, filename_hint: (
        np.full(16000, 0.05, dtype=np.float32), 16000, 1.0, 0.2
    )
    return svc


@pytest.fixture()
def calls(monkeypatch: pytest.MonkeyPatch):
    class Recorder:
        def __init__(self) -> None:
            self.used: list[str] = []
            self.fail_vaani = False

        def install(self, svc: LocalKannadaSpeechService, available: bool = True) -> None:
            monkeypatch.setattr(speech_service, "vaani_available", lambda model_path=None: available)

            def fake_vaani(samples, language, initial_prompt, model_path):
                self.used.append("vaani")
                if self.fail_vaani:
                    raise VaaniUnavailable("weights went away mid-turn")
                return "ಚುಕ್ಕಿ", language or "kn"

            def fake_whisper(samples, model_name, language, initial_prompt):
                self.used.append("mlx")
                return "ಚುಕ್ಕಿ", language or "kn"

            monkeypatch.setattr(svc, "_run_vaani", fake_vaani)
            monkeypatch.setattr(svc, "_run_whisper", fake_whisper)

    return Recorder()


def test_vaani_is_the_shipped_recognizer():
    assert DEFAULT_STT_ENGINE == "vaani-whisper"
    assert ParentSettings().sttEngine == "vaani-whisper"


def test_vaani_runs_routes_are_wired(tmp_path):
    """Default settings must carry a place to look for the weights."""
    settings = ParentSettings()
    assert settings.sttModelPath == ""
    assert hasattr(settings, "sttEngine")


def test_warmup_loads_the_configured_checkpoint(service, monkeypatch):
    """A parent who points at checkpoint B must not warm up the default checkpoint A."""
    warmed: list[str | None] = []

    def fake_transcribe(samples, language=None, initial_prompt=None):
        warmed.append(service._vaani.model_path)
        raise VaaniUnavailable("not in this test")

    def fake_mlx_transcribe(_samples, **_kwargs):
        return {"text": "", "language": "kn"}

    monkeypatch.setattr(service, "_ensure_tts_loaded", lambda: None)
    monkeypatch.setattr(service._vaani, "transcribe", fake_transcribe)
    monkeypatch.setitem(
        sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=fake_mlx_transcribe)
    )

    service.warmup_models(stt_model_path="/weights/checkpoint-b")

    assert warmed == ["/weights/checkpoint-b"]


def test_vaani_is_used_when_the_checkpoint_is_present(service, calls):
    calls.install(service, available=True)

    result = service.transcribe_bilingual(audio_bytes=b"x", evaluate=None)

    assert calls.used == ["vaani"]
    assert result.transcript == "ಚುಕ್ಕಿ"


def test_a_missing_checkpoint_falls_back_to_mlx(service, calls):
    calls.install(service, available=False)

    result = service.transcribe_bilingual(audio_bytes=b"x", evaluate=None)

    assert calls.used == ["mlx"]
    assert result.transcript == "ಚುಕ್ಕಿ"


def test_a_failure_mid_turn_still_answers(service, calls):
    calls.install(service, available=True)
    calls.fail_vaani = True

    result = service.transcribe_bilingual(audio_bytes=b"x", evaluate=None)

    assert calls.used == ["vaani", "mlx"], "the turn must not die when the drive is unplugged"
    assert result.transcript == "ಚುಕ್ಕಿ"


def test_the_english_retry_uses_stock_whisper(service, calls):
    """Vaani is a Kannada fine-tune: forcing an English pass through it only burns a pass."""
    calls.install(service, available=True)

    service.transcribe_bilingual(audio_bytes=b"x", evaluate=lambda text: (False, 0.0))

    assert calls.used == ["vaani", "vaani", "mlx"], "auto, forced-Kannada, then MLX for English"


def test_a_forced_kannada_first_pass_is_not_run_twice(service, calls):
    calls.install(service, available=True)

    service.transcribe_bilingual(
        audio_bytes=b"x", language_mode="kn", evaluate=lambda text: (False, 0.0)
    )

    assert calls.used == ["vaani", "mlx"], "the first pass already forced Kannada"


def test_an_explicit_mlx_choice_never_touches_vaani(service, calls):
    calls.install(service, available=True)

    service.transcribe_bilingual(audio_bytes=b"x", evaluate=None, engine="mlx-whisper")

    assert calls.used == ["mlx"]


def test_availability_needs_a_real_checkpoint(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert vaani_available(str(empty)) is False

    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "config.json").write_text("{}")
    assert vaani_available(str(partial)) is False, "config alone is not a model"

    (partial / "model.safetensors").write_bytes(b"0" * 16)
    assert vaani_available(str(partial)) is True


def test_upstream_transformers_notice_is_filtered_and_nothing_else():
    """transformers logs an unavoidable deprecation notice from inside Whisper's generate."""
    import logging

    from app.services import vaani_stt

    vaani_stt.quiet_upstream_generation_warning()
    filter_ = vaani_stt._DropUpstreamGenerationWarning()
    notice = logging.LogRecord(
        "transformers.generation.utils", logging.WARNING, __file__, 1,
        vaani_stt.UPSTREAM_WARNING + " arguments=({'suppress_tokens'})", None, None,
    )
    other = logging.LogRecord(
        "transformers.generation.utils", logging.WARNING, __file__, 1, "a real problem", None, None
    )

    assert filter_.filter(notice) is False, "the known upstream notice is dropped"
    assert filter_.filter(other) is True, "every other warning still reaches the log"
    # idempotent: loading the model twice must not stack filters
    vaani_stt.quiet_upstream_generation_warning()
    logger = logging.getLogger("transformers.generation.utils")
    assert sum(isinstance(f, vaani_stt._DropUpstreamGenerationWarning) for f in logger.filters) == 1


def test_the_english_tail_of_the_beat_prompt_is_stripped():
    """The English tail pushes a Kannada-tuned Whisper into Latin script."""
    from app.services.vaani_stt import kannada_only_prompt

    prompt = "ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆ. ಉತ್ತರಗಳು: ನಾಲ್ಕು, ಮೂರು. English answers: four, three, yellow"
    assert kannada_only_prompt(prompt) == "ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆ. ಉತ್ತರಗಳು: ನಾಲ್ಕು, ಮೂರು"
    assert kannada_only_prompt("English answers: four, three") is None
    assert kannada_only_prompt(None) is None
    assert kannada_only_prompt("") is None
