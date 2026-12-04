"""Catch-all profile: claims any host that no narrower profile claimed.

This is what makes Linux work without a linux profile file, and what keeps a machine running when
its narrow profile is missing a wheel. It only lists backends that install everywhere.
"""

from __future__ import annotations

from app.runtime.profiles import RuntimeProfile

PROFILE = RuntimeProfile(
    name="generic",
    systems=(),
    machines=(),
    stt_backends=("faster-whisper", "transformers-whisper"),
    tts_backends=("mms-tts-kan", "svara"),
)
