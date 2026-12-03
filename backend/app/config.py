from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTENT_DIR = Path(os.environ.get("KATHE_CONTENT_DIR", REPO_ROOT / "content"))
DB_PATH = Path(os.environ.get("KATHE_DB_PATH", REPO_ROOT / "data" / "storysprout.db"))
