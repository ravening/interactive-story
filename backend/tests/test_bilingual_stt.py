import io
from pathlib import Path
import sys
import types
import wave

import numpy as np
import pytest

from app.services.speech_service import LocalKannadaSpeechService

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"


def wav_bytes(seconds: float = 1.0, amplitude: float = 0.3, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    samples = (amplitude * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buffer.getvalue()


def install_fake_whisper(monkeypatch, replies: list[tuple[str, str]]):
    """Fake mlx_whisper that answers in order and records the requested language."""
    calls: list[str | None] = []
    pending = list(replies)

    module = types.SimpleNamespace()

    def transcribe(samples, **_kwargs):
        calls.append(_kwargs.get("language"))
        text, language = pending.pop(0) if pending else ("", "kn")
        return {"text": text, "language": language}

    module.transcribe = transcribe
    monkeypatch.setitem(sys.modules, "mlx_whisper", module)
    return calls


def multiplier_service(tmp_path: Path) -> LocalKannadaSpeechService:
    return LocalKannadaSpeechService(tmp_path / "cache", CONTENT_DIR)


def test_auto_detect_returns_latin_transcript_on_first_pass(tmp_path: Path, monkeypatch):
    calls = install_fake_whisper(monkeypatch, [("yellow", "en")])
    svc = multiplier_service(tmp_path)

    def evaluate(text: str) -> tuple[bool, float]:
        return ("yellow" in text.lower(), 0.9 if "yellow" in text.lower() else 0.0)

    result = svc.transcribe_bilingual(
        audio_bytes=wav_bytes(),
        filename_hint="utterance.wav",
        language_mode="auto",
        evaluate=evaluate,
    )

    assert result.transcript == "yellow"
    assert result.detected_language == "en"
    assert result.is_silence is False
    assert result.has_latin is True
    assert result.has_kannada is False
    assert calls == [None], "a matched first pass must not spend extra transcriptions"


def test_second_chance_tries_kannada_then_english_and_keeps_the_match(tmp_path: Path, monkeypatch):
    calls = install_fake_whisper(
        monkeypatch,
        [("ಮಳೆ ಬಂತು", "kn"), ("ಮಳೆ", "kn"), ("yellow", "en")],
    )
    svc = multiplier_service(tmp_path)

    def evaluate(text: str) -> tuple[bool, float]:
        return ("yellow" in text.lower(), 0.85 if "yellow" in text.lower() else 0.1)

    result = svc.transcribe_bilingual(
        audio_bytes=wav_bytes(),
        filename_hint="utterance.wav",
        language_mode="auto",
        evaluate=evaluate,
    )

    assert calls == [None, "kn", "en"]
    assert result.transcript == "yellow"
    assert result.detected_language == "en"


def test_forced_kannada_mode_never_auto_detects(tmp_path: Path, monkeypatch):
    calls = install_fake_whisper(monkeypatch, [("ಮೂರು", "kn")])
    svc = multiplier_service(tmp_path)

    result = svc.transcribe_bilingual(
        audio_bytes=wav_bytes(),
        filename_hint="utterance.wav",
        language_mode="kn",
        evaluate=lambda text: (True, 0.9),
    )

    assert calls == ["kn"]
    assert result.has_kannada is True
    assert result.has_latin is False


def test_silence_short_circuits_before_whisper(tmp_path: Path, monkeypatch):
    calls = install_fake_whisper(monkeypatch, [("", "kn")])
    svc = multiplier_service(tmp_path)

    result = svc.transcribe_kannada_audio(
        audio_bytes=wav_bytes(seconds=0.5, amplitude=0.0005),
        filename_hint="utterance.wav",
        language_mode="auto",
    )

    assert result.is_silence is True
    assert result.transcript == ""
    assert calls == []


def test_unknown_answers_are_replaced_only_by_a_better_score(tmp_path: Path, monkeypatch):
    calls = install_fake_whisper(
        monkeypatch,
        [("ಏನೋ", "kn"), ("ಏನೋ", "kn"), ("banana", "en")],
    )
    svc = multiplier_service(tmp_path)

    def evaluate(text: str) -> tuple[bool, float]:
        return (False, 0.0)

    result = svc.transcribe_bilingual(
        audio_bytes=wav_bytes(),
        filename_hint="utterance.wav",
        language_mode="auto",
        evaluate=evaluate,
    )

    assert calls == [None, "kn", "en"]
    assert result.transcript == "ಏನೋ", "an unmatched pass should not lose to an equal-scoring one"
