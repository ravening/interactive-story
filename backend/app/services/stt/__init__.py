"""Stock-Whisper backends, discovered at boot.

A backend is a small file in this package that exposes ``BACKEND`` and knows three things: whether
its wheels are importable, which model ids it can load, and how to transcribe. The runtime profile
lists backend names in preference order; this package turns that list into "the first one that
actually works here".

Adding a backend (say a Linux GPU server, or an ONNX build) is a new file. No caller changes:
``speech_service`` asks for the active profile's order and walks it.

Nothing at module level imports a heavy speech library. A backend that cannot run is skipped
cheaply, so a machine missing one wheel still answers through the next entry.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
import importlib
import pkgutil
import sys

# Size names every Whisper family understands. A caller may store one in settings, or a full
# repo id, or a path to a local conversion.
WHISPER_SIZES = ("tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo")


class SttUnavailable(RuntimeError):
    """This backend cannot run here: wheel missing, weights missing, or generation failed."""


class SttBackend:
    """One way to turn Kannada speech into text."""

    name: str = ""
    default_model: str = ""

    def available(self) -> bool:
        """Cheap check, called on every turn: can this backend run at all?"""
        raise NotImplementedError

    def resolve_model(self, requested: str | None) -> str:
        """Translate whatever the parent settings hold into an id this backend can load."""
        raise NotImplementedError

    def transcribe(
        self,
        samples,
        *,
        model: str,
        language: str | None,
        initial_prompt: str | None,
    ) -> tuple[str, str]:
        """Return ``(text, detected_language)`` for 16 kHz mono float samples."""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"<{type(self).__name__} {self.name}>"


def is_local_dir(candidate: str) -> bool:
    try:
        return Path(candidate).expanduser().is_dir()
    except OSError:
        return False


def whisper_family(model_id: str) -> str:
    """``mlx-community/whisper-large-v3-turbo`` and ``openai/whisper-large-v3-turbo`` both give
    ``large-v3-turbo``. Used to hand a model choice to a backend that names things differently."""
    tail = model_id.rstrip("/").rsplit("/", 1)[-1]
    stem = tail[8:] if tail.startswith("whisper-") else tail
    return stem[:-4] if stem.endswith("-mlx") else stem


def discover() -> tuple[SttBackend, ...]:
    """Import every backend module in this package and collect its ``BACKEND``."""
    return _discovered()


@lru_cache(maxsize=1)
def _discovered() -> tuple[SttBackend, ...]:
    package = sys.modules[__name__]
    found: list[SttBackend] = []
    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        backend = getattr(module, "BACKEND", None)
        if isinstance(backend, SttBackend) and backend.name:
            found.append(backend)
    return tuple(found)


def backend_named(name: str) -> SttBackend | None:
    for backend in discover():
        if backend.name == name:
            return backend
    return None


def resolve(preferences: Sequence[str]) -> SttBackend | None:
    """First backend in ``preferences`` whose dependencies are importable here."""
    for name in preferences:
        backend = backend_named(name)
        if backend is not None and backend.available():
            return backend
    return None


def describe(preferences: Iterable[str]) -> list[dict[str, str | bool]]:
    """What every preferred backend would do here, for the runtime endpoint and the logs."""
    rows: list[dict[str, str | bool]] = []
    for name in preferences:
        backend = backend_named(name)
        if backend is None:
            rows.append({"name": name, "available": False, "detail": "not installed in this build"})
            continue
        rows.append(
            {
                "name": backend.name,
                "available": backend.available(),
                "detail": backend.default_model,
            }
        )
    return rows
