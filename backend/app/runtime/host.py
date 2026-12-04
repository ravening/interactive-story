"""The one place that asks the operating system what it is.

Everything downstream consumes a ``HostInfo`` instead of calling ``sys.platform`` or
``platform.machine()`` itself, so adding a platform never means editing a business rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import platform
import sys


@dataclass(frozen=True)
class HostInfo:
    """What this machine is. ``system`` is ``sys.platform``; ``machine`` is lowercased."""

    system: str
    machine: str
    python: str = field(default_factory=platform.python_version)

    @classmethod
    def current(cls) -> "HostInfo":
        return cls(system=sys.platform, machine=platform.machine().lower())

    def describe(self) -> str:
        return f"{self.system}/{self.machine} (python {self.python})"


host = HostInfo.current()
