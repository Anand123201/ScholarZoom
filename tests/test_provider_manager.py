from unittest.mock import MagicMock

import groq
import httpx
import httpx2
import pytest
from google.genai import errors

from backend.llm.provider_manager import (AllProvidersFailedError,
                                          ProviderManager)

REQUEST = httpx.Request("POST", "https://example.test")


def gemini_error(code):
    return errors.APIError(code, {"error": {"message": "fake"}})


def groq_error(code):
    response = httpx.Response(code, request=REQUEST)
    return groq.APIStatusError("fake", response=response, body=None)


def build(settings, gemini, groq_fake, **kwargs):
    return ProviderManager(
        settings, {"gemini": gemini, "groq": groq_fake}, **kwargs)


def test_primary_success_skips_fallback(settings):
    fallback = MagicMock()
    manager = build(settings, MagicMock(return_value="ok"), fallback)

    assert manager.generate("Hi").provider == "gemini"
    fallback.assert_not_called()


@pytest.mark.parametrize("error", [
    gemini_error(429),
    gemini_error(503),
    httpx2.ReadTimeout("fake"),
])
def test_temporary_errors_fall_back(settings, error):
    manager = build(settings, MagicMock(side_effect=error),
                    MagicMock(return_value="ok"))

    assert manager.generate("Hi").provider == "groq"


@pytest.mark.parametrize("error", [
    gemini_error(400),
    gemini_error(401),
    gemini_error(403),
    gemini_error(404),
    ValueError("bug"),
])
def test_other_errors_do_not_fall_back(settings, error):
    fallback = MagicMock()
    manager = build(settings, MagicMock(side_effect=error), fallback)

    with pytest.raises(type(error)):
        manager.generate("Hi")
    fallback.assert_not_called()


@pytest.mark.parametrize("error", [
    groq_error(429),
    groq_error(500),
    groq.APITimeoutError(request=REQUEST),
])
def test_both_providers_failing(settings, error):
    primary = MagicMock(side_effect=gemini_error(503))
    fallback = MagicMock(side_effect=error)

    with pytest.raises(AllProvidersFailedError):
        build(settings, primary, fallback).generate("Hi")
    assert primary.call_count == 1
    assert fallback.call_count == 1


def test_rate_limited_provider_is_skipped_until_cooldown_ends(settings):
    now = [0.0]  # a fake clock we can move forward
    primary = MagicMock(side_effect=gemini_error(429))
    manager = build(settings, primary, MagicMock(return_value="ok"),
                    clock=lambda: now[0])

    manager.generate("first")
    manager.generate("second")
    assert primary.call_count == 1

    now[0] = 61.0
    manager.generate("third")
    assert primary.call_count == 2