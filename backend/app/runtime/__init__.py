"""Runtime detection: what this machine is, and which speech backends it should use.

Nothing else in the app compares platform strings. Callers ask for ``active_profile()`` and walk
``profile.stt_backends``; a new platform is a new file under ``profiles/``.
"""

from __future__ import annotations

from app.runtime.devices import TorchPlacement, torch_placement
from app.runtime.host import HostInfo, host
from app.runtime.profiles import RuntimeProfile, discover
from app.runtime.registry import NoProfileAvailable, active_profile, profile_for

__all__ = [
    "HostInfo",
    "NoProfileAvailable",
    "RuntimeProfile",
    "TorchPlacement",
    "active_profile",
    "discover",
    "host",
    "profile_for",
    "torch_placement",
]
