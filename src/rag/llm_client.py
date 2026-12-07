"""Official Google GenAI (Gemini) client wrapper with safe error handling."""

import math
import os
import re
import urllib.parse
from typing import Any, Callable, NoReturn, Protocol

from rag.config import DEFAULT_GEMINI_MODEL


class LLMError(RuntimeError):
    """Base error raised when LLM generation fails."""


class LLMConfigurationError(LLMError):
    """Raised when the Gemini SDK, API key, or model configuration is invalid."""


class LLMNetworkError(LLMError):
    """Raised when a network or timeout failure occurs while calling Gemini."""


class LLMApiError(LLMError):
    """Raised when the Gemini API rejects or fails to process a request."""


class EmptyLLMResponseError(LLMError):
    """Raised when Gemini returns an empty or missing text response."""


class TextGenerator(Protocol):
    """Minimal generation protocol allowing clean mocking in unit tests."""

    model_name: str

    def generate(self, prompt: str, *, system_instruction: str | None = None) -> str:
        """Generate text from a prompt and optional system instruction."""


_QUERY_KEY_RE = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)


def _redact_secret(text: str, secret: str | None) -> str:
    redacted = _QUERY_KEY_RE.sub(r"\1***", text)
    if not secret:
        return redacted
    redacted = redacted.replace(secret, "***")
    encoded = urllib.parse.quote(secret, safe="")
    if encoded and encoded != secret:
        redacted = redacted.replace(encoded, "***")
    return redacted


def _exception_chain_contains_secret(exc: BaseException, secret: str | None) -> bool:
    if not secret:
        return False
    encoded = urllib.parse.quote(secret, safe="")
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for text in (str(current), repr(current)):
            if secret in text or (encoded and encoded in text):
                return True
        current = current.__cause__ or current.__context__
    return False


def _raise_sanitized(
    error_cls: type[LLMError],
    prefix: str,
    exc: BaseException,
    secret: str | None,
) -> NoReturn:
    detail = _redact_secret(f"{prefix} ({type(exc).__name__}): {exc}", secret)
    # Break the exception chain if the original exception or any cause embeds the secret.
    if _exception_chain_contains_secret(exc, secret):
        raise error_cls(detail) from None
    raise error_cls(detail) from exc


class GeminiClient:
    """Wrapper around the official `google-genai` SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        if not isinstance(resolved_key, str) or not resolved_key.strip():
            raise LLMConfigurationError(
                "GEMINI_API_KEY is missing or empty. Configure it in .env or environment variables."
            )
        resolved_model = (
            model_name
            if model_name is not None
            else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        )
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise LLMConfigurationError("GEMINI_MODEL cannot be empty.")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or not 0.0 <= float(temperature) <= 2.0
        ):
            raise LLMConfigurationError("temperature must be a finite number between 0.0 and 2.0.")
        if (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or max_output_tokens <= 0
        ):
            raise LLMConfigurationError("max_output_tokens must be a positive integer.")

        self._api_key = resolved_key.strip()
        self.model_name = resolved_model.strip()
        self.temperature = float(temperature)
        self.max_output_tokens = max_output_tokens
        self._client_factory = client_factory
        self._client: Any | None = None

    def __repr__(self) -> str:
        model_name = getattr(self, "model_name", None)
        temperature = getattr(self, "temperature", None)
        return f"GeminiClient(model_name={model_name!r}, temperature={temperature})"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            try:
                self._client = self._client_factory(self._api_key)
            except Exception as exc:
                _raise_sanitized(
                    LLMConfigurationError,
                    "Unable to initialize Gemini client",
                    exc,
                    self._api_key,
                )
            return self._client
        try:
            from google import genai
        except ImportError as exc:
            raise LLMConfigurationError(
                "google-genai is required; install the `rag` extra."
            ) from exc
        try:
            self._client = genai.Client(api_key=self._api_key)
        except Exception as exc:
            _raise_sanitized(
                LLMConfigurationError,
                "Unable to initialize Gemini client",
                exc,
                self._api_key,
            )
        return self._client

    def generate(self, prompt: str, *, system_instruction: str | None = None) -> str:
        """Send a prompt to Gemini and return non-empty generated text."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        client = self._get_client()
        config: Any
        try:
            from google.genai import errors as genai_errors
            from google.genai import types as genai_types

            config = genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
            api_error_cls: tuple[type[BaseException], ...] = (genai_errors.APIError,)
        except ImportError:
            config = {
                "system_instruction": system_instruction,
                "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens,
            }
            api_error_cls = ()

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except api_error_cls as exc:
            _raise_sanitized(LLMApiError, "Gemini API error", exc, self._api_key)
        except (TimeoutError, ConnectionError, OSError) as exc:
            _raise_sanitized(
                LLMNetworkError, "Network error while contacting Gemini", exc, self._api_key
            )
        except Exception as exc:
            if "httpx" in type(exc).__module__ or "httpcore" in type(exc).__module__:
                _raise_sanitized(
                    LLMNetworkError,
                    "HTTP transport error while contacting Gemini",
                    exc,
                    self._api_key,
                )
            _raise_sanitized(LLMApiError, "Gemini generation failed", exc, self._api_key)

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise EmptyLLMResponseError("Gemini returned an empty response.")
        return text.strip()
