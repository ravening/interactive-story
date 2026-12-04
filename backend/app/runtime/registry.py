"""Picks the profile for this machine by asking each discovered profile whether it claims the host.

The narrowest claim wins, so adding a more specific profile for a platform that already has a
broader one takes effect without touching the broader file.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from app.runtime.host import HostInfo, host
from app.runtime.profiles import RuntimeProfile, discover


class NoProfileAvailable(RuntimeError):
    """No profile claimed this host and no catch-all profile was found."""


def profile_for(machine: HostInfo, profiles: Sequence[RuntimeProfile] | None = None) -> RuntimeProfile:
    """Return the most specific profile that claims ``machine``."""
    candidates = [p for p in (discover() if profiles is None else profiles) if p.matches(machine)]
    if not candidates:
        raise NoProfileAvailable(
            f"no runtime profile claims {machine.describe()}; add app/runtime/profiles/<name>.py"
        )
    return sorted(candidates, key=lambda p: (-p.specificity, p.name))[0]


@lru_cache(maxsize=1)
def active_profile() -> RuntimeProfile:
    """The profile for the machine we are running on. Resolved once per process."""
    return profile_for(host)
