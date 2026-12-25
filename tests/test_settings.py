import pytest
from pydantic import ValidationError

from backend.config.settings import Settings, load_settings

VALID_ENV = """GEMINI_API_KEY=fake-gemini-key
GROQ_API_KEY=fake-groq-key
GEMINI_MODEL=test-gemini-model
GROQ_MODEL=test-groq-model
"""


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """OS variables override .env, so remove them during these tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def write_env(folder, text):
    path = folder / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_values_and_masks_keys(tmp_path):
    settings = load_settings(write_env(tmp_path, VALID_ENV))
    assert settings.primary_provider == "gemini"
    assert settings.gemini_model == "test-gemini-model"
    assert "fake-gemini-key" not in str(settings)


def test_os_variable_overrides_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "from-os")
    settings = load_settings(write_env(tmp_path, VALID_ENV))
    assert settings.groq_model == "from-os"


@pytest.mark.parametrize("extra_line", [
    "GEMINI_API_KEY=",
    "PRIMARY_PROVIDER=groq",    # same as the fallback
    "PRIMARY_PROVIDER=unknown",
])
def test_rejects_bad_configuration(tmp_path, extra_line):
    path = write_env(tmp_path, VALID_ENV + extra_line + "\n")
    with pytest.raises(ValidationError):
        load_settings(path)