"""Shared test setup.

The Vaani Kannada Whisper checkpoint is 2.9 GB and lives on an external drive, so tests must never
depend on it being present. Point the default lookup at nothing; MLX Whisper is then the recognizer,
which is what every test already fakes. A test that wants the Vaani path patches
`speech_service.vaani_available` or `vaani_stt.DEFAULT_VAANI_DIR` itself.
"""

from pathlib import Path

import pytest

from app.services import vaani_stt


@pytest.fixture(autouse=True)
def _vaani_weights_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        vaani_stt, "DEFAULT_VAANI_DIR", Path("/nonexistent/vaani-whisper-kannada")
    )
