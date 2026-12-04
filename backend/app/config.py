from pathlib import Path
import os

from app.env import REPO_ROOT

CONTENT_DIR = Path(os.environ.get("KATHE_CONTENT_DIR", REPO_ROOT / "content")).expanduser()
DB_PATH = Path(os.environ.get("KATHE_DB_PATH", REPO_ROOT / "data" / "storysprout.db")).expanduser()
