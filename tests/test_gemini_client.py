from unittest.mock import MagicMock

import pytest

from backend.llm.gemini_client import generate_text


def test_returns_text_and_sends_model_and_prompt(settings):
    client = MagicMock()
    client.models.generate_content.return_value.text = "hello"

    assert generate_text("Hi", settings, client=client) == "hello"
    client.models.generate_content.assert_called_once_with(
        model="test-gemini-model", contents="Hi")


def test_empty_reply_raises(settings):
    client = MagicMock()
    client.models.generate_content.return_value.text = None

    with pytest.raises(ValueError):
        generate_text("Hi", settings, client=client)