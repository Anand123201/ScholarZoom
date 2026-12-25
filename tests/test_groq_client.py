from unittest.mock import MagicMock

import pytest

from backend.llm.groq_client import generate_text


def fake_client(content):
    client = MagicMock()
    reply = client.chat.completions.create.return_value
    reply.choices[0].message.content = content
    return client


def test_returns_text_and_sends_model_and_prompt(settings):
    client = fake_client("hello")

    assert generate_text("Hi", settings, client=client) == "hello"
    client.chat.completions.create.assert_called_once_with(
        model="test-groq-model",
        messages=[{"role": "user", "content": "Hi"}])


def test_empty_reply_raises(settings):
    with pytest.raises(ValueError):
        generate_text("Hi", settings, client=fake_client(None))