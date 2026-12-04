"""Vaani Kannada Whisper: a Whisper-medium fine-tune that hears Kannada far better than stock Whisper.

Measured on this project's own audio (24 narration clips, 15 answer clips):

    whisper-large-v3-turbo   narration CER 0.119   correct branch 9/15
    this model               narration CER 0.059   correct branch 12/15

It is PyTorch, not MLX, so it needs its own small backend. The weights live outside the repo
(they are 2.9 GB) and are usually on an external drive, so every failure raises `VaaniUnavailable`
and the caller falls back to MLX Whisper rather than breaking a story turn.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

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

# Override with KATHE_VAANI_DIR when the weights live somewhere else.
DEFAULT_VAANI_DIR = Path(
    os.environ.get("KATHE_VAANI_DIR", "/Volumes/T7 1/story-sprout/models/vaani-whisper-kannada")
)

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
        self._processor: Any | None = None
        self._model: Any | None = None
        self._device = "cpu"
        self._lock = threading.Lock()

    def _load(self) -> tuple[Any, Any, str]:
        if self._model is not None and self._processor is not None:
            return self._processor, self._model, self._device
        with self._lock:
            if self._model is not None and self._processor is not None:
                return self._processor, self._model, self._device
            directory = resolve_model_dir(self.model_path)
            if not vaani_available(str(directory)):
                raise VaaniUnavailable(f"no checkpoint at {directory}")
            quiet_upstream_generation_warning()
            try:
                import torch
                from transformers import WhisperForConditionalGeneration, WhisperProcessor

                processor = WhisperProcessor.from_pretrained(str(directory))
                model = WhisperForConditionalGeneration.from_pretrained(
                    str(directory), torch_dtype=torch.float16
                )
                device = "mps" if torch.backends.mps.is_available() else "cpu"
                self._model = model.to(device).eval()
                self._processor = processor
                self._device = device
                logger.info("Vaani Whisper loaded on %s from %s", device, directory)
            except VaaniUnavailable:
                raise
            except Exception as exc:  # missing torch, bad weights, out of memory
                raise VaaniUnavailable(f"could not load {directory}: {exc}") from exc
        return self._processor, self._model, self._device

    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> tuple[str, str]:
        """Return (text, detected language) for 16 kHz mono float samples."""
        processor, model, device = self._load()
        import torch

        features = processor(
            samples.astype(np.float32), sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features
        # transformers 5 takes the language directly. Two traps, both measured:
        #   - passing forced_decoder_ids mixes with the model's generation_config and deprecates;
        #   - passing language *and* task together makes Whisper inject suppress tokens and log the
        #     same deprecation on every single turn. task defaults to "transcribe", so pass neither.
        # max_new_tokens is left alone too: it fights the configured max_length.
        generate_args: dict[str, Any] = {}
        if language:
            generate_args["language"] = language
        hint = kannada_only_prompt(initial_prompt)
        if hint:
            # Whisper conditions on a previous-token prompt; the beat vocabulary goes here.
            # Prompt ids must live on the same device as the features (MPS here).
            prompt_ids = processor.get_prompt_ids(hint, return_tensors="pt")
            generate_args["prompt_ids"] = prompt_ids.reshape(-1).to(device)
        try:
            with torch.no_grad():
                output = model.generate(
                    features.to(device, dtype=torch.float16), **generate_args
                )
        except Exception as exc:
            raise VaaniUnavailable(f"generation failed: {exc}") from exc
        # Whisper's tokenizer is BPE; the cleanup step is meant for WordPiece and strips spaces.
        text = processor.batch_decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return text, (language or "kn")
