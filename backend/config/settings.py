"""Load and validate application settings."""

import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import (BaseModel, ConfigDict, Field, SecretStr,
                      field_validator, model_validator)

# settings.py -> config -> backend -> project root
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

ProviderName = Literal["gemini", "groq"]


class Settings(BaseModel):
    """Validated, read-only settings."""

    # hide_input_in_errors stops rejected values appearing in error messages
    model_config = ConfigDict(
        frozen=True, hide_input_in_errors=True, str_strip_whitespace=True
    )

    gemini_api_key: SecretStr
    groq_api_key: SecretStr
    primary_provider: ProviderName = "gemini"
    fallback_provider: ProviderName = "groq"
    gemini_model: str = Field(min_length=1)
    groq_model: str = Field(min_length=1)

    @field_validator("gemini_api_key", "groq_api_key")
    @classmethod
    def key_must_not_be_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("API key is empty")
        return value

    @model_validator(mode="after")
    def providers_must_differ(self) -> "Settings":
        if self.primary_provider == self.fallback_provider:
            raise ValueError("Primary and fallback providers must differ")
        return self


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    """Read .env and OS variables, with OS variables taking priority."""
    # utf-8-sig also handles the hidden marker some Windows editors add
    values = {**dotenv_values(env_file, encoding="utf-8-sig"), **os.environ}
    data = {
        name: values[name.upper()]
        for name in Settings.model_fields
        if values.get(name.upper()) is not None
    }
    return Settings(**data)


if __name__ == "__main__":
    # Safe to print: SecretStr masks the key values
    print(load_settings())