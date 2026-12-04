"""Svara-TTS v1 on MLX: 19 Indian languages, with real Kannada female and male speakers.

`facebook/mms-tts-kan` is a single-speaker VITS model whose male voice is the same speaker
pitched down. Svara is a modern autoregressive TTS (Orpheus/SNAC family) with real speakers, so
`Kannada (Male)` is a man at ~110 Hz, not a slowed-down woman.

It is not the default. Measured on twelve real story beats, its consonant accuracy was slightly
worse than mms (skeleton CER 0.169 vs 0.152) and it renders ~20x slower, so it ships as an option
for a family that prefers its voice. `scripts/pronunciation_qa.py` is how that was measured.

Everything here is lazy: the model is only loaded on first use, and every failure raises
`SvaraUnavailable` so the caller can fall back to mms instead of breaking a story turn.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SVARA_MODEL_ID = "mlx-community/svara-tts-v1-4bit"

# Svara takes a speaker identity as "Language (Gender)".
SVARA_VOICES: dict[str, str] = {
    "female": "Kannada (Female)",
    "male": "Kannada (Male)",
}

# The model card's own sampling, which is also what mlx-audio defaults to: a 1.3 repetition
# penalty is what stops an Orpheus-family model from looping a phrase forever, and top_k must
# stay off or Kannada words come out slurred. max_tokens is deliberately left unset: the
# library scales it per text segment, and a fixed cap either truncates a long line or lets a
# stuck one ramble.
GENERATION_SETTINGS: dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.8,
    "repetition_penalty": 1.3,
}


class SvaraUnavailable(RuntimeError):
    """Svara cannot run here: mlx-audio missing, model not downloaded, or generation failed."""


def svara_available() -> bool:
    """True when the MLX TTS stack is installed. The weights are checked on load."""
    return importlib.util.find_spec("mlx_audio") is not None


class SvaraTtsEngine:
    """Lazily loaded Svara model, one instance per process."""

    def __init__(self, model_id: str = SVARA_MODEL_ID) -> None:
        self.model_id = model_id
        self._model: Any | None = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if not svara_available():
                raise SvaraUnavailable("mlx-audio is not installed")
            try:
                from mlx_audio.tts.utils import load_model

                self._model = load_model(self.model_id)
            except Exception as exc:  # download, dtype or memory problems all land here
                raise SvaraUnavailable(f"could not load {self.model_id}: {exc}") from exc
            return self._model

    def synthesize(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        """Return mono float audio and its sample rate for one Kannada line."""
        speaker = SVARA_VOICES.get(voice)
        if not speaker:
            raise SvaraUnavailable(f"unknown voice '{voice}'")
        model = self._load()
        try:
            # One generation at a time: the model is autoregressive on the Metal backend, and two
            # overlapping calls (a parent preview during a kid session) spike unified memory.
            with self._lock:
                chunks = [
                    np.asarray(result.audio, dtype=np.float32)
                    for result in model.generate(text=text, voice=speaker, **GENERATION_SETTINGS)
                ]
        except Exception as exc:
            raise SvaraUnavailable(f"generation failed: {exc}") from exc

        if not chunks:
            raise SvaraUnavailable("generation returned no audio")
        audio = np.concatenate([chunk.reshape(-1) for chunk in chunks])
        if audio.size < 2400:  # under 0.1 s at 24 kHz means the model produced nothing usable
            raise SvaraUnavailable("generated audio is too short")
        return audio, int(model.sample_rate)
