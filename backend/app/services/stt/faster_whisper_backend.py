"""CTranslate2 Whisper via ``faster-whisper``: the portable local stack.

Runs on CPU everywhere (a child's one-sentence answer transcribes well under a second at int8) and
uses CUDA when the machine has it. No Metal, which is why the Apple profile ranks MLX above it.
"""

from __future__ import annotations

import threading
from typing import Any

from app.config import settings
from app.runtime.devices import ctranslate_device, torch_placement
from app.services.availability import module_importable
from app.services.stt import WHISPER_SIZES, SttBackend, SttUnavailable, is_local_dir, whisper_family

DEFAULT_MODEL = "large-v3"


class FasterWhisperBackend(SttBackend):
    name = "faster-whisper"
    default_model = DEFAULT_MODEL

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}

    def available(self) -> bool:
        return module_importable("faster_whisper")

    def resolve_model(self, requested: str | None) -> str:
        """CT2 loads a size name (``large-v3``) or a local converted folder, not a HF repo id.

        A repo id left in settings by another machine maps onto the equivalent size here, so a
        copied SQLite file never leaves the app without a recognizer.
        """
        if not requested:
            return self.default_model
        if is_local_dir(requested):
            return requested
        family = whisper_family(requested)
        return family if family in WHISPER_SIZES else self.default_model

    def _load(self, model: str):
        device, compute_type = ctranslate_device(torch_placement())
        key = f"{model}|{device}|{compute_type}"
        cached = self._models.get(key)
        if cached is not None:
            return cached
        try:
            from faster_whisper import WhisperModel

            whisper = WhisperModel(
                model,
                device=device,
                compute_type=compute_type,
                local_files_only=settings.offline_only,
            )
        except Exception as exc:  # missing wheel, no weights offline, unusable device
            raise SttUnavailable(f"could not load {model} on {device}: {exc}") from exc
        self._models[key] = whisper
        return whisper

    def transcribe(self, samples, *, model, language, initial_prompt):
        if not self.available():
            raise SttUnavailable("faster-whisper is not importable")
        with self._lock:
            whisper = self._load(model)
            try:
                segments, info = whisper.transcribe(
                    samples,
                    language=language,
                    initial_prompt=initial_prompt,
                    condition_on_previous_text=False,
                    # The service already trims dead air, so a second VAD would only add latency.
                    vad_filter=False,
                    beam_size=1,
                )
                text = " ".join(segment.text.strip() for segment in segments).strip()
            except Exception as exc:
                raise SttUnavailable(f"faster-whisper failed on {model}: {exc}") from exc
            detected = getattr(info, "language", None) or language or "kn"
        return text, detected


BACKEND = FasterWhisperBackend()
