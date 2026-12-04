"""Per-platform profiles, discovered at boot.

A profile is a small declarative file in this folder that says three things:

1. which hosts it claims (``SYSTEMS`` / ``MACHINES``, matched against ``HostInfo``),
2. which speech backends it prefers, in order,
3. nothing else. No behaviour lives here.

Supporting a new platform is therefore additive: drop in ``profiles/<name>.py`` with a ``PROFILE``
object and it is picked up. Nothing in this module, in ``registry.py`` or in the speech service
needs to change, and no existing file learns a new platform name.

The order a profile lists backends in is a *preference*, not a promise: the speech service walks
that list and uses the first backend whose dependencies are actually importable, so a machine that
matches a profile but is missing a wheel still speaks.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import pkgutil
import sys

from app.runtime.host import HostInfo


@dataclass(frozen=True)
class RuntimeProfile:
    """A claim about a class of machines plus the backends it prefers on them."""

    name: str
    systems: tuple[str, ...]
    machines: tuple[str, ...]
    stt_backends: tuple[str, ...]
    tts_backends: tuple[str, ...]

    def matches(self, machine: HostInfo) -> bool:
        """Empty ``systems`` or ``machines`` means "any", which is how the fallback claims hosts."""
        if self.systems and machine.system not in self.systems:
            return False
        if self.machines and machine.machine not in self.machines:
            return False
        return True

    @property
    def specificity(self) -> int:
        """How much this profile claims, so the narrowest match can win."""
        return (1 if self.systems else 0) + (1 if self.machines else 0)

    def describe(self) -> str:
        backends = ", ".join(self.stt_backends) or "none"
        return f"{self.name} [stt: {backends}]"


def discover() -> tuple[RuntimeProfile, ...]:
    """Import every profile module in this package and collect its ``PROFILE``.

    Filesystem scan rather than an import list, which is what makes a new platform a new file.
    """
    package = sys.modules[__name__]
    profiles: list[RuntimeProfile] = []
    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        profile = getattr(module, "PROFILE", None)
        if isinstance(profile, RuntimeProfile):
            profiles.append(profile)
    return tuple(profiles)
