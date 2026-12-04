"""Run a Whisper checkpoint through transformers, on whatever hardware this machine offers.

Both the Kannada fine-tune (``vaani_stt``) and the stock-model fallback backend share this, so the
device and precision choice exists once. Nothing here names a platform: the device comes from
``app.runtime.devices``, which probes torch capabilities and takes ``KATHE_DEVICE`` as an override.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from app.runtime.devices import torch_placement

SAMPLE_RATE = 16000


class TorchWhisperError(RuntimeError):
    """A transformers Whisper checkpoint could not be loaded or run."""


class TorchWhisperRunner:
    """Lazily loaded Whisper checkpoints, one per model id and placement."""

    def __init__(self) -> None:
        self._models: dict[str, tuple[Any, Any, str, Any]] = {}
        self._load_lock = threading.Lock()
        # transformers' generate() keeps per-call state on the model, so one generation at a time.
        self._generate_lock = threading.Lock()

    def _load(self, model_id: str, local_only: bool) -> tuple[Any, Any, str, Any]:
        placement = torch_placement()
        key = f"{model_id}|{placement.device}|{placement.dtype}"
        cached = self._models.get(key)
        if cached is not None:
            return cached
        with self._load_lock:
            cached = self._models.get(key)
            if cached is not None:
                return cached
            try:
                from transformers import WhisperForConditionalGeneration, WhisperProcessor

                processor = WhisperProcessor.from_pretrained(model_id, local_files_only=local_only)
                model = WhisperForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=placement.torch_dtype(), local_files_only=local_only
                )
                model = model.to(placement.device).eval()
            except Exception as exc:  # missing torch, bad weights, out of memory
                raise TorchWhisperError(f"could not load {model_id} on {placement.device}: {exc}") from exc
            entry = (processor, model, placement.device, placement.torch_dtype())
            self._models[key] = entry
            return entry

    def transcribe(
        self,
        samples: np.ndarray,
        model_id: str,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        local_only: bool = True,
    ) -> tuple[str, str]:
        """Return ``(text, detected language)`` for 16 kHz mono float samples."""
        processor, model, device, dtype = self._load(model_id, local_only)
        import torch

        features = processor(
            samples.astype(np.float32), sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features
        # transformers takes the language directly. Two traps, both measured on this project:
        #   - passing forced_decoder_ids mixes with the model's generation_config and deprecates;
        #   - passing language *and* task together makes Whisper inject suppress tokens and log a
        #     deprecation notice on every single turn. task defaults to "transcribe", so pass neither.
        # max_new_tokens is left alone too: it fights the configured max_length.
        generate_args: dict[str, Any] = {}
        if language:
            generate_args["language"] = language
        if initial_prompt:
            # Whisper conditions on a previous-token prompt; the beat vocabulary goes here.
            # Prompt ids must live on the same device as the features.
            prompt_ids = processor.get_prompt_ids(initial_prompt, return_tensors="pt")
            generate_args["prompt_ids"] = prompt_ids.reshape(-1).to(device)
        try:
            with self._generate_lock, torch.no_grad():
                output = model.generate(features.to(device, dtype=dtype), **generate_args)
        except Exception as exc:
            raise TorchWhisperError(f"generation failed for {model_id}: {exc}") from exc
        # Whisper's tokenizer is BPE; the cleanup step is meant for WordPiece and strips spaces.
        text = processor.batch_decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return text, (language or "kn")
