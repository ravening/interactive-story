"""Vaani Whisper: the dtype each device runs, checkpoint reloads, and the hallucination guard."""

import contextlib
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from app.services.vaani_stt import (
    VaaniUnavailable,
    VaaniWhisperEngine,
    default_vaani_dir,
    is_degenerate_repetition,
    is_prompt_echo,
    looks_hallucinated,
)

PROMPT = (
    "ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆ. ಮುನಿ ಒಬ್ಬ ಹುಡುಗಿ. ಉತ್ತರಗಳು: ನಾಲ್ಕು, ಮೂರು. "
    "English answers: four, three"
)


class FakeTensor:
    def __init__(self) -> None:
        self.dtype = None
        self.device = None

    def to(self, device=None, dtype=None):
        self.device = device
        self.dtype = dtype
        return self

    def reshape(self, *_shape):
        return self


@pytest.fixture()
def fake_stack(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Stand-ins for torch and transformers that record what the engine asks for."""
    state: dict = {
        "mps": True,
        "device": None,
        "loads": [],
        "generate_dtype": None,
        "generate_device": None,
    }

    class FakeProcessor:
        def __init__(self) -> None:
            self.features = FakeTensor()

        def __call__(self, _samples, sampling_rate=None, return_tensors=None):
            assert sampling_rate == 16000 and return_tensors == "pt"
            return types.SimpleNamespace(input_features=self.features)

        def get_prompt_ids(self, _hint, return_tensors=None):
            assert return_tensors == "pt"
            return FakeTensor()

        def batch_decode(self, *_args, **_kwargs):
            return ["ಮೂರು"]

    class FakeModel:
        def to(self, device):
            state["device"] = device
            return self

        def eval(self):
            return self

        def generate(self, features, **_kwargs):
            state["generate_device"] = features.device
            state["generate_dtype"] = features.dtype
            return [[1, 2, 3]]

    class FakeWhisperForConditionalGeneration:
        @staticmethod
        def from_pretrained(path, torch_dtype=None):
            state["loads"].append((Path(path), torch_dtype))
            return FakeModel()

    class FakeWhisperProcessor:
        @staticmethod
        def from_pretrained(_path):
            return FakeProcessor()

    fake_torch = types.SimpleNamespace(
        float16="float16",
        float32="float32",
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: state["mps"])),
        no_grad=contextlib.nullcontext,
    )
    fake_transformers = types.SimpleNamespace(
        WhisperForConditionalGeneration=FakeWhisperForConditionalGeneration,
        WhisperProcessor=FakeWhisperProcessor,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return state


def checkpoint(root: Path, name: str) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"0")
    return directory


def test_cpu_runs_float32(fake_stack, tmp_path: Path):
    """Half precision has no CPU kernel for half of Whisper, so CPU must ask for float32."""
    fake_stack["mps"] = False
    engine = VaaniWhisperEngine(model_path=str(checkpoint(tmp_path, "vaani")))

    text, language = engine.transcribe(np.zeros(1600, dtype=np.float32), language="kn")

    assert (text, language) == ("ಮೂರು", "kn")
    assert fake_stack["device"] == "cpu"
    assert [dtype for _, dtype in fake_stack["loads"]] == ["float32"]
    assert fake_stack["generate_dtype"] == "float32"


def test_mps_runs_float16(fake_stack, tmp_path: Path):
    engine = VaaniWhisperEngine(model_path=str(checkpoint(tmp_path, "vaani")))

    engine.transcribe(np.zeros(1600, dtype=np.float32), language="kn")

    assert fake_stack["device"] == "mps"
    assert [dtype for _, dtype in fake_stack["loads"]] == ["float16"]
    assert fake_stack["generate_dtype"] == "float16"


def test_the_checkpoint_is_loaded_once(fake_stack, tmp_path: Path):
    engine = VaaniWhisperEngine(model_path=str(checkpoint(tmp_path, "vaani")))

    engine.transcribe(np.zeros(1600, dtype=np.float32), language="kn")
    engine.transcribe(np.zeros(1600, dtype=np.float32), language="kn")

    assert len(fake_stack["loads"]) == 1


def test_a_changed_checkpoint_path_is_reloaded(fake_stack, tmp_path: Path):
    first = checkpoint(tmp_path, "checkpoint-a")
    second = checkpoint(tmp_path, "checkpoint-b")
    engine = VaaniWhisperEngine(model_path=str(first))
    engine.transcribe(np.zeros(1600, dtype=np.float32), language="kn")

    engine.model_path = str(second)
    engine.transcribe(np.zeros(1600, dtype=np.float32), language="kn")

    assert [path for path, _ in fake_stack["loads"]] == [first, second]
    assert engine._loaded_dir == second, "a parent switching checkpoints must not keep the old model"


def test_a_missing_checkpoint_is_unavailable(tmp_path: Path):
    engine = VaaniWhisperEngine(model_path=str(tmp_path / "absent"))

    with pytest.raises(VaaniUnavailable):
        engine.transcribe(np.zeros(1600, dtype=np.float32), language="kn")


def test_the_default_checkpoint_dir_is_portable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KATHE_VAANI_DIR", raising=False)
    assert default_vaani_dir() == Path(
        "~/.cache/story-sprout/models/vaani-whisper-kannada"
    ).expanduser()

    monkeypatch.setenv("KATHE_VAANI_DIR", "~/elsewhere/vaani")
    assert default_vaani_dir() == Path("~/elsewhere/vaani").expanduser()


def test_an_expected_answer_inside_the_prompt_is_not_an_echo():
    assert is_prompt_echo("ನಾಲ್ಕು", PROMPT) is False
    assert is_prompt_echo("three", PROMPT) is False


def test_the_prompt_read_back_is_an_echo():
    assert is_prompt_echo("ಮುನಿ ಒಬ್ಬ ಹುಡುಗಿ", PROMPT) is True
    assert is_prompt_echo("ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆ. ಮುನಿ ಒಬ್ಬ ಹುಡುಗಿ. ಉತ್ತರಗಳು: ನಾಲ್ಕು, ಮೂರು", PROMPT) is True


def test_a_looping_phrase_is_rejected():
    assert is_degenerate_repetition("ಹೌದು ಹೌದು ಹೌದು ಹೌದು") is True
    assert is_degenerate_repetition("ನಾಲ್ಕು ಹೌದು ಮೂರು ಹೌದು") is False
    assert is_degenerate_repetition("ನಾಲ್ಕು") is False


def test_looks_hallucinated_names_the_reason():
    assert looks_hallucinated("ಮುನಿ ಒಬ್ಬ ಹುಡುಗಿ", PROMPT) == "prompt echo"
    assert looks_hallucinated("ಹೌದು ಹೌದು ಹೌದು ಹೌದು", None) == "repeated phrase"
    assert looks_hallucinated("ಎರಡು", PROMPT) is None
