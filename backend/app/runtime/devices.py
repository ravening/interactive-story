"""Pick an inference device by asking torch what it can actually do.

These are capability probes, never platform names. A Linux workstation with a GPU gets CUDA
without anyone writing a linux profile, and a laptop that reports Metal gets it because Metal is
available, not because the host is called darwin. ``KATHE_DEVICE`` overrides the probe.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from app.config import settings

_FORCED_FAMILIES = ("cpu", "cuda", "mps")


@dataclass(frozen=True)
class TorchPlacement:
    """Where a torch model should live, and at what precision."""

    device: str
    dtype: str
    reason: str

    def torch_dtype(self) -> Any:
        """Resolve the dtype lazily so importing this module never imports torch."""
        import torch

        return getattr(torch, self.dtype)

    def describe(self) -> str:
        return f"{self.device}/{self.dtype} ({self.reason})"


def _bfloat16_supported(torch: Any) -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _probe() -> TorchPlacement:
    try:
        import torch
    except Exception as exc:  # a CPU-only install without torch still gets a usable answer
        return TorchPlacement("cpu", "float32", f"torch unavailable ({exc.__class__.__name__})")

    if torch.cuda.is_available():
        dtype = "bfloat16" if _bfloat16_supported(torch) else "float16"
        return TorchPlacement("cuda", dtype, "CUDA device present")

    metal = getattr(torch.backends, "mps", None)
    if metal is not None and metal.is_available():
        return TorchPlacement("mps", "float16", "Metal device present")

    return TorchPlacement("cpu", "float32", "no accelerator, using CPU")


def _forced(wanted: str) -> TorchPlacement:
    family = wanted.split(":")[0]
    if family not in _FORCED_FAMILIES:
        raise ValueError(
            f"KATHE_DEVICE={wanted!r} is not a device; use auto, cpu, cuda, cuda:<n> or mps"
        )
    if family == "cpu":
        return TorchPlacement("cpu", "float32", "forced by KATHE_DEVICE")
    try:
        import torch
    except Exception as exc:
        raise ValueError(f"KATHE_DEVICE={wanted!r} needs torch, which is not importable") from exc

    if family == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"KATHE_DEVICE={wanted!r} but CUDA is not available on this machine")
        dtype = "bfloat16" if _bfloat16_supported(torch) else "float16"
        return TorchPlacement(wanted, dtype, "forced by KATHE_DEVICE")

    metal = getattr(torch.backends, "mps", None)
    if metal is None or not metal.is_available():
        raise ValueError(f"KATHE_DEVICE={wanted!r} but Metal is not available on this machine")
    return TorchPlacement(wanted, "float16", "forced by KATHE_DEVICE")


@lru_cache(maxsize=4)
def torch_placement(preference: str | None = None) -> TorchPlacement:
    """Resolve once per process: probing CUDA is cheap, but the answer cannot change mid-run."""
    wanted = (preference or settings.device or "auto").strip().lower()
    return _probe() if wanted in {"", "auto"} else _forced(wanted)


def ctranslate_device(placement: TorchPlacement) -> tuple[str, str]:
    """Map a torch placement onto CTranslate2's device/compute_type pair.

    CTranslate2 has no Metal backend, so a machine that offers Metal runs on CPU there. int8 is
    the fast quantization: it keeps a one-answer transcription well under a second on a laptop.
    """
    if placement.device.split(":")[0] == "cuda":
        return "cuda", "float16"
    return "cpu", "int8"
