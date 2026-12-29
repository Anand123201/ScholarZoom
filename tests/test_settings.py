import pytest

from config import ConfigError, load_settings

VALID_ENV = """GEMINI_API_KEY=fake-gemini-key
GROQ_API_KEY=fake-groq-key
GEMINI_MODEL=test-gemini-model
GROQ_MODEL=test-groq-model
"""


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """OS variables override .env, so remove them during these tests."""
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "GEMINI_MODEL",
                 "GROQ_MODEL", "PRIMARY_LLM"):
        monkeypatch.delenv(name, raising=False)


def write_env(folder, text):
    path = folder / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_values_and_hides_keys(tmp_path):
    settings = load_settings(write_env(tmp_path, VALID_ENV))
    assert settings.primary_provider == "gemini"
    assert settings.fallback_provider == "groq"
    assert "fake-gemini-key" not in repr(settings)


def test_os_variable_overrides_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIMARY_LLM", "groq")
    settings = load_settings(write_env(tmp_path, VALID_ENV))
    assert settings.primary_provider == "groq"
    assert settings.fallback_provider == "gemini"


@pytest.mark.parametrize("extra_line", [
    "GEMINI_API_KEY=",
    "GROQ_API_KEY=your_groq_api_key",  # untouched placeholder
    "PRIMARY_LLM=unknown",
])
def test_rejects_bad_configuration(tmp_path, extra_line):
    path = write_env(tmp_path, VALID_ENV + extra_line + "\n")
    with pytest.raises(ConfigError):
        load_settings(path)