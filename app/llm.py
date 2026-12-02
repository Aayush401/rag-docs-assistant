"""LLM client with Groq primary generation, Gemini fallback, and tenacity retries."""

from functools import lru_cache

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import groq
from groq import Groq
import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import Settings, get_settings

_REQUEST_TIMEOUT_SECONDS = 30.0
_REQUEST_TIMEOUT_MS = 30_000
_TEMPERATURE = 0.1
_MAX_TOKENS = 700
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class LLMUnavailableError(Exception):
    """Raised when all configured LLM providers fail or are unavailable."""


def _is_transient_error(exc: BaseException) -> bool:
    """Return True if an exception represents a transient network or rate-limit error."""
    if isinstance(
        exc,
        (
            groq.RateLimitError,
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.InternalServerError,
            genai_errors.ServerError,
            httpx.TimeoutException,
            httpx.ConnectError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return isinstance(status_code, int) and status_code in _TRANSIENT_STATUS_CODES


class LLMClient:
    """Unified LLM wrapper trying Groq first and falling back to Gemini."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the client with application settings."""
        self.settings: Settings = settings or get_settings()

    @retry(
        retry=retry_if_exception(_is_transient_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        """Call the Groq chat completions API and return the response text."""
        client = Groq(
            api_key=self.settings.GROQ_API_KEY,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
        response = client.chat.completions.create(
            model=self.settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=_TEMPERATURE,
            max_tokens=_MAX_TOKENS,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
        choices = getattr(response, "choices", None) or []
        content = choices[0].message.content if choices else ""
        text = (content or "").strip()
        if not text:
            raise ValueError("Empty response received from Groq.")
        return text

    @retry(
        retry=retry_if_exception(_is_transient_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        """Call the Gemini generate_content API and return the response text."""
        client = genai.Client(
            api_key=self.settings.GEMINI_API_KEY,
            http_options=genai_types.HttpOptions(timeout=_REQUEST_TIMEOUT_MS),
        )
        response = client.models.generate_content(
            model=self.settings.GEMINI_MODEL,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=_TEMPERATURE,
                max_output_tokens=_MAX_TOKENS,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise ValueError("Empty response received from Gemini.")
        return text

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        """Generate text with Groq first, falling back to Gemini on failure."""
        if self.settings.GROQ_API_KEY.strip():
            try:
                text = self._call_groq(system_prompt, user_prompt)
                return {
                    "text": text,
                    "provider": "groq",
                    "model": self.settings.GROQ_MODEL,
                }
            except Exception:
                pass

        if self.settings.GEMINI_API_KEY.strip():
            try:
                text = self._call_gemini(system_prompt, user_prompt)
                return {
                    "text": text,
                    "provider": "gemini",
                    "model": self.settings.GEMINI_MODEL,
                }
            except Exception:
                pass

        raise LLMUnavailableError(
            "All configured LLM providers failed or have no API key set."
        )


@lru_cache
def get_llm() -> LLMClient:
    """Return one shared cached LLMClient instance."""
    return LLMClient()
