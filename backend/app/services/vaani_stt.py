"""Vaani Kannada Whisper: a Whisper-medium fine-tune that hears Kannada far better than stock Whisper.

Measured on this project's own audio (24 narration clips, 15 answer clips):

    whisper-large-v3-turbo   narration CER 0.119   correct branch 9/15
    this model               narration CER 0.059   correct branch 12/15

It is PyTorch, not MLX, so it runs wherever torch runs. The weights live outside the repo (2.9 GB)
and their location is a setting, not a constant: ``KATHE_VAANI_DIR`` in ``.env``. Every failure
raises ``VaaniUnavailable`` so the caller falls back to the platform's stock Whisper instead of
breaking a story turn.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.services.torch_whisper import TorchWhisperError, TorchWhisperRunner

logger = logging.getLogger(__name__)

# Whisper's generate wrapper hands transformers a generation_config *and* suppress-token kwargs,
# so transformers logs a deprecation notice that no caller can avoid. Measured: it prints once per
# process whatever arguments we pass, including `language` alone. Drop exactly that message and let
# every other transformers warning through.
UPSTREAM_WARNING = "Passing `generation_config` together with generation-related"


class _DropUpstreamGenerationWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return UPSTREAM_WARNING not in record.getMessage()


def quiet_upstream_generation_warning() -> None:
    """Attach the filter once, to the transformers logger, its handlers and the emitting module."""
    drop = _DropUpstreamGenerationWarning()
    for target in (
        logging.getLogger("transformers"),
        logging.getLogger("transformers.generation.utils"),
    ):
        if not any(isinstance(f, _DropUpstreamGenerationWarning) for f in target.filters):
            target.addFilter(drop)
        for handler in target.handlers:
            if not any(isinstance(f, _DropUpstreamGenerationWarning) for f in handler.filters):
                handler.addFilter(drop)

SAMPLE_RATE = 16000

# Read from .env at import; empty means "look under KATHE_MODEL_DIR".
DEFAULT_VAANI_DIR = Path(settings.vaani_dir)

REQUIRED_FILES = ("config.json",)


class VaaniUnavailable(RuntimeError):
    """The Vaani weights are not where we expect, or the model could not run."""


def kannada_only_prompt(prompt: str | None) -> str | None:
    """Strip the English half of the beat prompt.

    `build_stt_prompt_for_beat` ends with "English answers: one, two, three...". That tail is fine
    as an initial_prompt for stock Whisper, but measured here: it makes this Kannada-tuned model
    answer in Latin script ("nalaalku" instead of "ನಾಲಕ್ಕು"), which then triggers the wrong praise.
    """
    if not prompt:
        return None
    head = prompt.split("English answers:")[0].strip().rstrip(".")
    return head if head and any("\u0C80" <= c <= "\u0CFF" for c in head) else None


def resolve_model_dir(model_path: str | None = None) -> Path:
    return Path(model_path).expanduser() if model_path else DEFAULT_VAANI_DIR


def vaani_available(model_path: str | None = None) -> bool:
    """True when a local checkpoint is present. Cheap enough to call on every turn."""
    directory = resolve_model_dir(model_path)
    if not directory.is_dir():
        return False
    if any(not (directory / name).exists() for name in REQUIRED_FILES):
        return False
    return any(directory.glob("*.safetensors")) or (directory / "pytorch_model.bin").exists()


class VaaniWhisperEngine:
    """Lazy Vaani Whisper, one instance per service."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path
        self._runner = TorchWhisperRunner()
        self._loaded_path: str | None = None
        self._lock = threading.Lock()

    def _checkpoint(self) -> str:
        directory = resolve_model_dir(self.model_path)
        if not vaani_available(str(directory)):
            raise VaaniUnavailable(f"no checkpoint at {directory}")
        quiet_upstream_generation_warning()
        return str(directory)

    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> tuple[str, str]:
        """Return (text, detected language) for 16 kHz mono float samples."""
        directory = self._checkpoint()
        if self._loaded_path != directory:
            with self._lock:
                self._loaded_path = directory
                logger.info("Vaani Whisper will load from %s", directory)
        try:
            return self._runner.transcribe(
                samples,
                directory,
                language=language,
                initial_prompt=kannada_only_prompt(initial_prompt),
                local_only=True,
            )
        except TorchWhisperError as exc:
            raise VaaniUnavailable(str(exc)) from exc


def warmup_target(model_path: str | None = None) -> dict[str, Any]:
    """What the runtime endpoint reports about this recognizer, without loading it."""
    directory = resolve_model_dir(model_path)
    return {"checkpoint": str(directory), "present": vaani_available(str(directory))}
