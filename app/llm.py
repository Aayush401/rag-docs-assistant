"""LLM client with Groq primary generation, Gemini fallback, and tenacity retries."""

from functools import lru_cache
from typing import Any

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
_RETRY_MAX_TOKENS = 1500
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_TRUNCATED_REASONS = {"length", "max_tokens"}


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


def _is_truncated(finish_reason: str) -> bool:
    """Return True if a provider finish reason indicates max_tokens truncation."""
    normalized = finish_reason.strip().lower()
    return any(marker in normalized for marker in _TRUNCATED_REASONS)


class LLMClient:
    """Unified LLM wrapper trying Groq first and falling back to Gemini."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the client with application settings."""
        self.settings: Settings = settings or get_settings()

    def _call_groq_once(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        attempt_counter: list[int],
    ) -> tuple[str, str]:
        """Call Groq with tenacity transient-error retries and return (text, finish_reason)."""

        @retry(
            retry=retry_if_exception(_is_transient_error),
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            reraise=True,
        )
        def _invoke() -> tuple[str, str]:
            attempt_counter[0] += 1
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
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
            choices = getattr(response, "choices", None) or []
            if not choices:
                return "", ""
            content = getattr(choices[0].message, "content", None) or ""
            finish_reason = str(getattr(choices[0], "finish_reason", "") or "")
            return content.strip(), finish_reason

        return _invoke()

    def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = _TEMPERATURE,
        attempt_counter: list[int] | None = None,
    ) -> tuple[str, str]:
        """Call Groq and retry once with higher max_tokens if empty or truncated."""
        counter = attempt_counter if attempt_counter is not None else [0]
        text, finish_reason = self._call_groq_once(
            system_prompt,
            user_prompt,
            temperature,
            _MAX_TOKENS,
            counter,
        )
        if not text or _is_truncated(finish_reason):
            text, finish_reason = self._call_groq_once(
                system_prompt,
                user_prompt,
                temperature,
                _RETRY_MAX_TOKENS,
                counter,
            )
        if not text:
            raise ValueError("Empty response received from Groq.")
        return text, finish_reason or "stop"

    def _call_gemini_once(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        attempt_counter: list[int],
    ) -> tuple[str, str]:
        """Call Gemini with tenacity transient-error retries and return (text, finish_reason)."""

        @retry(
            retry=retry_if_exception(_is_transient_error),
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            reraise=True,
        )
        def _invoke() -> tuple[str, str]:
            attempt_counter[0] += 1
            client = genai.Client(
                api_key=self.settings.GEMINI_API_KEY,
                http_options=genai_types.HttpOptions(timeout=_REQUEST_TIMEOUT_MS),
            )
            response = client.models.generate_content(
                model=self.settings.GEMINI_MODEL,
                contents=user_prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            candidates = getattr(response, "candidates", None) or []
            finish_reason = ""
            if candidates:
                raw_reason = getattr(candidates[0], "finish_reason", None)
                finish_reason = getattr(raw_reason, "name", str(raw_reason or ""))
            return text, finish_reason

        return _invoke()

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = _TEMPERATURE,
        attempt_counter: list[int] | None = None,
    ) -> tuple[str, str]:
        """Call Gemini and retry once with higher max_tokens if empty or truncated."""
        counter = attempt_counter if attempt_counter is not None else [0]
        text, finish_reason = self._call_gemini_once(
            system_prompt,
            user_prompt,
            temperature,
            _MAX_TOKENS,
            counter,
        )
        if not text or _is_truncated(finish_reason):
            text, finish_reason = self._call_gemini_once(
                system_prompt,
                user_prompt,
                temperature,
                _RETRY_MAX_TOKENS,
                counter,
            )
        if not text:
            raise ValueError("Empty response received from Gemini.")
        return text, finish_reason or "stop"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = _TEMPERATURE,
    ) -> dict[str, Any]:
        """Generate text with Groq first, falling back to Gemini on failure."""
        total_attempts = [0]
        groq_configured = bool(self.settings.GROQ_API_KEY.strip())

        if groq_configured:
            try:
                text, finish_reason = self._call_groq(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    attempt_counter=total_attempts,
                )
                return {
                    "text": text,
                    "provider": "groq",
                    "model": self.settings.GROQ_MODEL,
                    "attempts": total_attempts[0],
                    "fallback_used": False,
                    "finish_reason": finish_reason,
                    "truncated": _is_truncated(finish_reason),
                }
            except Exception:
                pass

        if self.settings.GEMINI_API_KEY.strip():
            try:
                text, finish_reason = self._call_gemini(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    attempt_counter=total_attempts,
                )
                return {
                    "text": text,
                    "provider": "gemini",
                    "model": self.settings.GEMINI_MODEL,
                    "attempts": total_attempts[0],
                    "fallback_used": groq_configured,
                    "finish_reason": finish_reason,
                    "truncated": _is_truncated(finish_reason),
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
