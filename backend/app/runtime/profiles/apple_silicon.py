"""Apple Silicon: Apple's MLX framework is the fastest local stack here, so it leads.

Matched on ``darwin`` *and* ``arm64``: an Apple laptop running Python under Rosetta reports
``x86_64`` and cannot use MLX either, so it correctly falls through to the generic profile.
"""

from __future__ import annotations

from app.runtime.profiles import RuntimeProfile

PROFILE = RuntimeProfile(
    name="apple-silicon",
    systems=("darwin",),
    machines=("arm64", "aarch64"),
    # MLX first (fastest and what this project measured), then the portable stacks as a net.
    stt_backends=("mlx-whisper", "faster-whisper", "transformers-whisper"),
    tts_backends=("mms-tts-kan", "svara"),
)
