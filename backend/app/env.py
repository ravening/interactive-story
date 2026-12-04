"""Load the repo's .env once, so a machine-specific model path stays out of source.

The app is imported by uvicorn, by the CLI scripts and by the tests, so this runs before any
module reads `KATHE_VAANI_DIR` or the other `KATHE_*` variables. Real environment variables win
over the file: `KATHE_VAANI_DIR=/somewhere uv run ...` still overrides `.env`.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Path | None = None) -> Path | None:
    """Read a dotenv file into the environment without overriding what is already set."""
    env_path = path or REPO_ROOT / ".env"
    if not env_path.is_file():
        return None
    load_dotenv(env_path, override=False)
    return env_path
