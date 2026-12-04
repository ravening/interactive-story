"""Every machine-specific value the app needs, read from the environment and from ``.env``.

No other module reads ``os.environ``. Moving the app to another laptop means editing ``.env``,
not code. Real environment variables always beat the file, so a service manager or a shell
export can override any value.

All names are prefixed ``KATHE_`` so this local app never collides with an unrelated variable:

    KATHE_CONTENT_DIR      story folder root                        content/
    KATHE_DB_PATH          SQLite file                              data/storysprout.db
    KATHE_MODEL_DIR        where downloaded speech weights live     data/models
    KATHE_VAANI_DIR        Vaani Kannada Whisper checkpoint         $KATHE_MODEL_DIR/vaani-whisper-kannada
    KATHE_STT_MODEL        stock Whisper model for this machine     the active backend's default
    KATHE_MMS_MODEL_ID     single-speaker Kannada TTS               facebook/mms-tts-kan
    KATHE_SVARA_MODEL_ID   optional Kannada TTS                     mlx-community/svara-tts-v1-4bit
    KATHE_OFFLINE_ONLY     refuse to download weights               true
    KATHE_DEVICE           force an inference device                auto
    KATHE_FFMPEG           ffmpeg executable                        ffmpeg
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

# Loaded in order; the first file to define a name wins because later loads do not override.
# A checkout can keep its own .env in backend/, and `cd backend && uv run ...` finds it too.
_ENV_FILES = (REPO_ROOT / ".env", REPO_ROOT / "backend" / ".env", Path.cwd() / ".env")


def load_env_files() -> tuple[Path, ...]:
    """Read the .env files that exist. Returns the ones actually used, for logging."""
    loaded: list[Path] = []
    for candidate in _ENV_FILES:
        if candidate.is_file() and candidate not in loaded:
            load_dotenv(candidate, override=False)
            loaded.append(candidate)
    return tuple(loaded)


load_env_files()


def _text(variable: str, default: str = "") -> str:
    return os.environ.get(variable, "").strip() or default


def _flag(variable: str, default: bool) -> bool:
    raw = os.environ.get(variable)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _path(variable: str, default: Path) -> Path:
    raw = _text(variable)
    return Path(raw).expanduser() if raw else default


@dataclass(frozen=True)
class Settings:
    """One immutable snapshot of the environment, so a run never sees a half-changed config."""

    content_dir: Path
    db_path: Path
    model_dir: Path
    vaani_dir: Path
    stt_model: str
    mms_model_id: str
    svara_model_id: str
    offline_only: bool
    device: str
    ffmpeg: str

    @property
    def tts_cache_dir(self) -> Path:
        return self.db_path.parent / "tts_cache"

    @classmethod
    def load(cls) -> "Settings":
        model_dir = _path("KATHE_MODEL_DIR", REPO_ROOT / "data" / "models")
        return cls(
            content_dir=_path("KATHE_CONTENT_DIR", REPO_ROOT / "content"),
            db_path=_path("KATHE_DB_PATH", REPO_ROOT / "data" / "storysprout.db"),
            model_dir=model_dir,
            vaani_dir=_path("KATHE_VAANI_DIR", model_dir / "vaani-whisper-kannada"),
            stt_model=_text("KATHE_STT_MODEL"),
            mms_model_id=_text("KATHE_MMS_MODEL_ID", "facebook/mms-tts-kan"),
            svara_model_id=_text("KATHE_SVARA_MODEL_ID", "mlx-community/svara-tts-v1-4bit"),
            offline_only=_flag("KATHE_OFFLINE_ONLY", True),
            device=_text("KATHE_DEVICE", "auto"),
            ffmpeg=_text("KATHE_FFMPEG", "ffmpeg"),
        )


settings = Settings.load()

# Kept as module constants because every caller already imports them by these names.
CONTENT_DIR = settings.content_dir
DB_PATH = settings.db_path
