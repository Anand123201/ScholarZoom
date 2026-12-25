"""Shared test fixtures. pytest loads this file automatically."""

import pytest

from backend.config.settings import Settings


@pytest.fixture
def settings():
    """Fake settings, so these tests don't use your real keys."""
    return Settings(
        gemini_api_key="fake-gemini-key",
        groq_api_key="fake-groq-key",
        gemini_model="test-gemini-model",
        groq_model="test-groq-model",
    )