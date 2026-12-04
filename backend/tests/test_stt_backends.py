"""One recognizer interface, several implementations, chosen by what the machine can run."""

import sys
import types

import numpy as np

import app.services.stt as stt
from app.services.stt.faster_whisper_backend import FasterWhisperBackend
from app.services.stt.mlx_backend import MlxWhisperBackend
from app.services.stt.transformers_backend import TransformersWhisperBackend

MLX_REPO = "mlx-community/whisper-large-v3-turbo"


def test_a_size_name_means_something_different_to_each_backend():
    """The parent picks a model; each runtime translates it into an id it can actually load."""
    assert MlxWhisperBackend().resolve_model("large-v3") == "mlx-community/whisper-large-v3-mlx"
    assert FasterWhisperBackend().resolve_model("large-v3") == "large-v3"
    assert TransformersWhisperBackend().resolve_model("large-v3") == "openai/whisper-large-v3"


def test_a_repo_id_copied_from_another_machine_still_works():
    """A SQLite file moved from a Mac must not leave the Windows laptop without a recognizer."""
    assert FasterWhisperBackend().resolve_model(MLX_REPO) == "large-v3-turbo"
    assert TransformersWhisperBackend().resolve_model(MLX_REPO) == "openai/whisper-large-v3-turbo"
    assert MlxWhisperBackend().resolve_model(MLX_REPO) == MLX_REPO


def test_an_empty_setting_uses_the_backend_default():
    assert FasterWhisperBackend().resolve_model("") == FasterWhisperBackend.default_model
    assert MlxWhisperBackend().resolve_model(None) == MlxWhisperBackend.default_model


def test_a_missing_wheel_falls_through_to_the_next_backend(monkeypatch):
    monkeypatch.setattr(FasterWhisperBackend, "available", lambda self: False)

    picked = stt.resolve(["faster-whisper", "transformers-whisper"])

    assert picked is not None and picked.name == "transformers-whisper"


def test_no_backend_at_all_is_reported_rather_than_crashing(monkeypatch):
    monkeypatch.setattr(FasterWhisperBackend, "available", lambda self: False)
    monkeypatch.setattr(TransformersWhisperBackend, "available", lambda self: False)

    assert stt.resolve(["faster-whisper", "transformers-whisper"]) is None


def test_a_backend_installed_into_sys_modules_counts_as_available(monkeypatch):
    """find_spec raises on a module without __spec__, which is what a test double looks like."""
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace())

    assert FasterWhisperBackend().available() is True


def test_faster_whisper_joins_its_segments_and_reports_the_language(monkeypatch):
    seen: dict[str, object] = {}

    class FakeWhisperModel:
        def __init__(self, model, device, compute_type, local_files_only):
            seen["init"] = (model, device, compute_type, local_files_only)

        def transcribe(self, samples, **kwargs):
            seen["kwargs"] = kwargs
            segments = [types.SimpleNamespace(text=" ಚುಕ್ಕಿ "), types.SimpleNamespace(text="ಬಂದಳು")]
            return iter(segments), types.SimpleNamespace(language="kn")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    backend = FasterWhisperBackend()
    samples = np.zeros(16000, dtype=np.float32)

    text, detected = backend.transcribe(
        samples, model="large-v3", language="kn", initial_prompt="ಚುಕ್ಕಿ"
    )

    assert (text, detected) == ("ಚುಕ್ಕಿ ಬಂದಳು", "kn")
    assert seen["init"][0] == "large-v3"
    assert seen["kwargs"]["language"] == "kn", "the forced-language retry must reach the model"
    assert seen["kwargs"]["vad_filter"] is False, "the service already trimmed dead air"
