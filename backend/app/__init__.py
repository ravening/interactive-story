"""Kannada interactive story backend.

The repo `.env` is read here, before any service module reads `KATHE_VAANI_DIR`, `KATHE_CONTENT_DIR`
or `KATHE_DB_PATH`, so uvicorn, the scripts and pytest all see the same machine-specific paths.
"""

from app.env import load_env

load_env()
