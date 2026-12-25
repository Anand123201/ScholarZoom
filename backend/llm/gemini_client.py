"""Text generation with Gemini."""

from google import genai
from google.genai import types

from backend.config.settings import Settings, load_settings


def generate_text(prompt: str, settings: Settings,
                  client: genai.Client | None = None) -> str:
    """Send one prompt to Gemini and return the reply text."""
    if client is None:  # tests can pass in a fake client instead
        client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(
                timeout=30_000,  # milliseconds
                # One attempt only: our provider manager will decide what's next
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    response = client.models.generate_content(
        model=settings.gemini_model, contents=prompt
    )
    if not response.text:
        raise ValueError("Gemini returned no text")
    return response.text


if __name__ == "__main__":
    print(generate_text("Explain RAG in one sentence.", load_settings()))