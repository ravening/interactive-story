"""Stock Whisper through transformers: the safety net that installs on every architecture.

Slower than CTranslate2 and much slower than MLX, but pure PyTorch, so it runs on any machine where
torch builds. Listed last by the profiles, and only reached when nothing faster is importable.
"""

from __future__ import annotations

from app.config import settings
from app.services.availability import module_importable
from app.services.stt import WHISPER_SIZES, SttBackend, SttUnavailable, is_local_dir, whisper_family
from app.services.torch_whisper import TorchWhisperError, TorchWhisperRunner

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"


class TransformersWhisperBackend(SttBackend):
    name = "transformers-whisper"
    default_model = DEFAULT_MODEL

    def __init__(self) -> None:
        self._runner = TorchWhisperRunner()

    def available(self) -> bool:
        return module_importable("transformers") and module_importable("torch")

    def resolve_model(self, requested: str | None) -> str:
        """transformers loads a HF repo id or a local folder, so a bare size name is expanded."""
        if not requested:
            return self.default_model
        if is_local_dir(requested):
            return requested
        family = whisper_family(requested)
        return f"openai/whisper-{family}" if family in WHISPER_SIZES else self.default_model

    def transcribe(self, samples, *, model, language, initial_prompt):
        try:
            return self._runner.transcribe(
                samples,
                model,
                language=language,
                initial_prompt=initial_prompt,
                local_only=settings.offline_only,
            )
        except TorchWhisperError as exc:
            raise SttUnavailable(str(exc)) from exc


BACKEND = TransformersWhisperBackend()
