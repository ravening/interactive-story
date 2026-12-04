"""The repo `.env` is how one machine points at its own model weights."""

import os
from pathlib import Path

import pytest

from app.env import REPO_ROOT, load_env


def test_a_dotenv_file_sets_variables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KATHE_VAANI_DIR", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "KATHE_VAANI_DIR=/Volumes/T7 1/story-sprout/models/vaani-whisper-kannada\n",
        encoding="utf-8",
    )

    assert load_env(env_file) == env_file
    assert os.environ["KATHE_VAANI_DIR"] == (
        "/Volumes/T7 1/story-sprout/models/vaani-whisper-kannada"
    )


def test_a_real_environment_variable_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`KATHE_VAANI_DIR=/somewhere uv run ...` must beat whatever the file says."""
    monkeypatch.setenv("KATHE_VAANI_DIR", "/already/exported")
    env_file = tmp_path / ".env"
    env_file.write_text("KATHE_VAANI_DIR=/from/file\n", encoding="utf-8")

    load_env(env_file)

    assert os.environ["KATHE_VAANI_DIR"] == "/already/exported"


def test_a_missing_dotenv_is_not_an_error(tmp_path: Path):
    assert load_env(tmp_path / "absent.env") is None


def test_repo_root_is_the_project_root():
    assert (REPO_ROOT / "backend" / "app").is_dir()
    assert (REPO_ROOT / "content" / "stories").is_dir()


def test_the_checkpoint_default_follows_the_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A fresh shell that only has `.env` still resolves the external drive."""
    from app.services import vaani_stt

    monkeypatch.delenv("KATHE_VAANI_DIR", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("KATHE_VAANI_DIR=~/weights/vaani\n", encoding="utf-8")
    load_env(env_file)

    assert vaani_stt.default_vaani_dir() == Path("~/weights/vaani").expanduser()


def test_example_env_documents_the_variable():
    example = REPO_ROOT / ".env.example"
    assert example.is_file()
    assert "KATHE_VAANI_DIR" in example.read_text(encoding="utf-8")
