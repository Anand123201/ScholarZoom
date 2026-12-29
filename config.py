"""Load and check application settings."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parent / ".env"
PROVIDERS = ("gemini", "groq")
REQUIRED = ("gemini_api_key", "groq_api_key", "gemini_model", "groq_model")


class ConfigError(ValueError):
    """A setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Read-only settings. repr=False keeps keys out of printed output."""

    gemini_api_key: str = field(repr=False)
    groq_api_key: str = field(repr=False)
    gemini_model: str
    groq_model: str
    primary_llm: str = "gemini"

    def __post_init__(self) -> None:
        # Error messages name the variable but never show its value
        for name in REQUIRED:
            value = getattr(self, name)
            if not value or value.startswith("your_"):
                raise ConfigError(f"Set {name.upper()} in your .env file")
        if self.primary_llm not in PROVIDERS:
            raise ConfigError("PRIMARY_LLM must be 'gemini' or 'groq'")

    @property
    def primary_provider(self) -> str:
        return self.primary_llm

    @property
    def fallback_provider(self) -> str:
        return "groq" if self.primary_llm == "gemini" else "gemini"


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    """Read .env and OS variables, with OS variables taking priority."""
    values = {**dotenv_values(env_file, encoding="utf-8-sig"), **os.environ}
    data = {name: (values.get(name.upper()) or "").strip()
            for name in REQUIRED}
    primary = (values.get("PRIMARY_LLM") or "gemini").strip().lower()
    return Settings(primary_llm=primary, **data)


if __name__ == "__main__":
    print(load_settings())  # keys are hidden