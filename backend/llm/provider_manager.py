"""Pick a provider and fall back when it is temporarily unavailable."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import groq
import httpx2
from google.genai import errors as gemini_errors

from backend.config.settings import Settings, load_settings
from backend.llm import gemini_client, groq_client

logger = logging.getLogger(__name__)

# Only these HTTP statuses justify trying the other provider
TEMPORARY_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class AllProvidersFailedError(RuntimeError):
    """Neither provider could answer right now."""


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str


def fallback_reason(error: Exception) -> str | None:
    """Return why we may fall back, or None if the error must be raised."""
    # Covers timeouts too: timeout errors are subclasses of these
    if isinstance(error, (groq.APIConnectionError, httpx2.TransportError)):
        return "timeout or connection error"
    if isinstance(error, groq.APIStatusError):
        status = error.status_code
    elif isinstance(error, gemini_errors.APIError):
        status = error.code
    else:
        return None
    return f"HTTP {status}" if status in TEMPORARY_STATUS_CODES else None


class ProviderManager:
    """One interface over both providers."""

    def __init__(self, settings: Settings,
                 generators: dict[str, Callable] | None = None,
                 cooldown_seconds: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.settings = settings
        self.generators = generators or {
            "gemini": gemini_client.generate_text,
            "groq": groq_client.generate_text,
        }
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self._blocked_until: dict[str, float] = {}

    def generate(self, prompt: str) -> GenerationResult:
        """Try the primary, then the fallback. Each is called at most once."""
        order = (self.settings.primary_provider,
                 self.settings.fallback_provider)
        for name in order:
            if self.clock() < self._blocked_until.get(name, 0.0):
                logger.warning("Skipping %s: rate limit cooldown", name)
                continue

            logger.info("Trying %s", name)
            try:
                text = self.generators[name](prompt, self.settings)
            except Exception as error:
                reason = fallback_reason(error)
                if reason is None:
                    # Log the type only: error messages may hold sensitive data
                    logger.error("%s failed (%s); no fallback",
                                 name, type(error).__name__)
                    raise
                if reason == "HTTP 429":
                    self._blocked_until[name] = (
                        self.clock() + self.cooldown_seconds)
                logger.warning("%s unavailable: %s", name, reason)
                continue

            logger.info("Answer received from %s", name)
            return GenerationResult(text=text, provider=name)

        raise AllProvidersFailedError(
            "No provider is available. Please try again later.")


if __name__ == "__main__":
    logging.basicConfig(format="%(levelname)s: %(message)s")
    logger.setLevel(logging.INFO)  # show our messages, not the SDKs'
    result = ProviderManager(load_settings()).generate(
        "Explain RAG in one sentence.")
    print(f"[{result.provider}] {result.text}")