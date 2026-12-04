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
    assert result.language_probability == 0.0
    assert calls == []


def test_language_probability_is_not_fabricated(tmp_path: Path, monkeypatch):
    """Neither recognizer reports one, and 1.0 would read as certainty in the parent lab."""
    install_fake_whisper(monkeypatch, [("yellow", "en")])
    svc = multiplier_service(tmp_path)

    result = svc.transcribe_kannada_audio(
        audio_bytes=wav_bytes(), filename_hint="utterance.wav"
    )

    assert result.language_probability is None


def test_a_word_that_ends_in_the_last_partial_window_is_kept(tmp_path: Path):
    """The final window is usually partial; trimming must not drop speech that lives only there."""
    svc = multiplier_service(tmp_path)
    speech = np.full(400, 0.25, dtype=np.float32)
    samples = np.concatenate([np.zeros(16400, dtype=np.float32), speech])

    trimmed, peak_rms = svc._trim_active_speech(samples, 16000)

    assert peak_rms > 0.10
    assert trimmed.size >= speech.size
    assert np.allclose(trimmed[-speech.size :], speech)


def test_a_prompt_echo_is_not_taken_as_an_answer(tmp_path: Path, monkeypatch):
    prompt = "ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆ. ಉತ್ತರಗಳು: ನಾಲ್ಕು, ಮೂರು."
    install_fake_whisper(monkeypatch, [(prompt, "kn")])
    svc = multiplier_service(tmp_path)

    result = svc.transcribe_bilingual(
        audio_bytes=wav_bytes(),
        filename_hint="utterance.wav",
        initial_prompt=prompt,
        evaluate=lambda text: (True, 1.0),
    )

    assert result.transcript == ""
    assert result.is_silence is True


def test_a_looping_phrase_is_not_taken_as_an_answer(tmp_path: Path, monkeypatch):
    calls = install_fake_whisper(monkeypatch, [("ಹೌದು ಹೌದು ಹೌದು ಹೌದು", "kn")])
    svc = multiplier_service(tmp_path)

    result = svc.transcribe_kannada_audio(
        audio_bytes=wav_bytes(), filename_hint="utterance.wav"
    )

    assert calls == [None], "the first pass is enough to recognise a loop"
    assert result.transcript == ""
    assert result.is_silence is True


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
