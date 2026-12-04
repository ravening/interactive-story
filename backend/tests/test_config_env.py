"""Machine-specific values come from the environment or .env, never from a constant in the code."""

import os

import pytest

from app import config
from app.models.settings import ParentSettings
from app.runtime.devices import torch_placement


def test_settings_are_read_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("KATHE_CONTENT_DIR", str(tmp_path / "content"))
    monkeypatch.setenv("KATHE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("KATHE_OFFLINE_ONLY", "false")
    # A developer's own .env may already point the checkpoint at a real folder.
    monkeypatch.delenv("KATHE_VAANI_DIR", raising=False)

    settings = config.Settings.load()

    assert settings.content_dir == tmp_path / "content"
    assert settings.vaani_dir == tmp_path / "models" / "vaani-whisper-kannada"
    assert settings.offline_only is False


def test_the_vaani_checkpoint_can_live_anywhere(monkeypatch, tmp_path):
    """It used to be a constant pointing at one Mac's external drive."""
    monkeypatch.setenv("KATHE_VAANI_DIR", str(tmp_path / "elsewhere" / "vaani"))

    assert config.Settings.load().vaani_dir == tmp_path / "elsewhere" / "vaani"


def test_a_dotenv_file_is_read(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("KATHE_TEST_VALUE=from-file\n", encoding="utf-8")
    monkeypatch.delenv("KATHE_TEST_VALUE", raising=False)
    monkeypatch.setattr(config, "_ENV_FILES", (env_file,))

    assert config.load_env_files() == (env_file,)
    assert os.environ["KATHE_TEST_VALUE"] == "from-file"


def test_a_real_environment_variable_beats_the_dotenv_file(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("KATHE_TEST_VALUE=from-file\n", encoding="utf-8")
    monkeypatch.setenv("KATHE_TEST_VALUE", "from-shell")
    monkeypatch.setattr(config, "_ENV_FILES", (env_file,))

    config.load_env_files()

    assert os.environ["KATHE_TEST_VALUE"] == "from-shell"


def test_an_unknown_forced_device_is_rejected_loudly():
    with pytest.raises(ValueError, match="KATHE_DEVICE"):
        torch_placement("gpu")


def test_a_database_written_before_the_engine_rename_still_loads():
    settings = ParentSettings.model_validate({"sttEngine": "mlx-whisper"})

    assert settings.sttEngine == "stock-whisper"


def test_the_engine_contract_names_models_not_runtimes():
    field = ParentSettings.model_fields["sttEngine"]

    assert "mlx-whisper" not in str(field.annotation)
