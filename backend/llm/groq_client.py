"""Text generation with Groq."""

from groq import Groq

from backend.config.settings import Settings, load_settings


def generate_text(prompt: str, settings: Settings,
                  client: Groq | None = None) -> str:
    """Send one prompt to Groq and return the reply text."""
    if client is None:
        client = Groq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=30.0,   # seconds
            max_retries=0,  # no hidden retries
        )

    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.choices[0].message.content
    if not text:
        raise ValueError("Groq returned no text")
    return text


if __name__ == "__main__":
    print(generate_text("Explain RAG in one sentence.", load_settings()))