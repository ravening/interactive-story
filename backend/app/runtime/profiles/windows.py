"""Windows: no MLX (it is Metal-only), so the portable CTranslate2 stack leads.

``sys.platform`` is ``win32`` on every Windows build, including 64-bit and ARM. Machine names are
left unclaimed on purpose: the profile is a preference order, and the speech service skips any
backend whose wheel is missing, so an ARM laptop still speaks through the next entry.
"""

from __future__ import annotations

from app.runtime.profiles import RuntimeProfile

PROFILE = RuntimeProfile(
    name="windows",
    systems=("win32", "cygwin", "msys"),
    machines=(),
    # faster-whisper is CTranslate2: CPU is fast enough for one child's answer, and it uses CUDA
    # when the laptop has it. transformers is the net if no CT2 wheel exists for this architecture.
    stt_backends=("faster-whisper", "transformers-whisper"),
    tts_backends=("mms-tts-kan",),
)
