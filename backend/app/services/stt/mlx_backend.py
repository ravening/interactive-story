"""Apple's MLX Whisper. Fastest local Whisper on Apple Silicon; useless elsewhere.

Listed first only by the profiles that claim Metal-capable hosts, and skipped automatically when
``mlx_whisper`` is not importable.
"""

from __future__ import annotations

import threading

from app.services.availability import module_importable
from app.services.stt import WHISPER_SIZES, SttBackend, SttUnavailable, is_local_dir

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


class MlxWhisperBackend(SttBackend):
    name = "mlx-whisper"
    default_model = DEFAULT_MODEL

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def available(self) -> bool:
        return module_importable("mlx_whisper")

    def resolve_model(self, requested: str | None) -> str:
        """MLX loads HF repos (``mlx-community/...``) or a local converted folder."""
        if not requested:
            return self.default_model
        if is_local_dir(requested) or "/" in requested:
            return requested
        if requested in WHISPER_SIZES:
            return f"mlx-community/whisper-{requested}-mlx"
        return self.default_model

    def transcribe(self, samples, *, model, language, initial_prompt):
        try:
            import mlx_whisper
        except Exception as exc:
            raise SttUnavailable(f"mlx-whisper is not importable: {exc}") from exc
        with self._lock:
            try:
                result = mlx_whisper.transcribe(
                    samples,
                    path_or_hf_repo=model,
                    language=language,
                    condition_on_previous_text=False,
                    initial_prompt=initial_prompt,
                )
            except Exception as exc:
                raise SttUnavailable(f"mlx-whisper failed on {model}: {exc}") from exc
        text = str(result.get("text", "")).strip()
        return text, str(result.get("language") or language or "kn")


BACKEND = MlxWhisperBackend()
