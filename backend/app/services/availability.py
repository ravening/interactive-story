"""One cheap check for "can this optional wheel be imported", used by every optional backend."""

from __future__ import annotations

import importlib.util
import sys


def module_importable(module: str) -> bool:
    """True when ``module`` can be imported.

    ``find_spec`` raises ``ValueError`` for a module that is already in ``sys.modules`` without a
    ``__spec__`` — which is exactly what a test double or a frozen build looks like. Treat that as
    importable rather than crashing a story turn.
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return module in sys.modules
