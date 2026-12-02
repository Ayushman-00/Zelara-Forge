"""Optional BYOK Google Gemini LLM provider (dormant unless explicitly configured)."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from src.config import LLMConfig
from src.llm.base import LLMConfigError, LLMProviderError

T = TypeVar("T", bound=BaseModel)


def _validate_gemini_config(
    *,
    api_key: str,
    model: str,
    temperature: float,
    max_completion_tokens: int,
) -> tuple[str, str, float, int]:
    """Validate BYOK Gemini settings against architecture guardrails."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise LLMConfigError("GEMINI_API_KEY is required when llm.provider is 'gemini'.")
    if not isinstance(model, str) or not model.strip():
        raise LLMConfigError("Gemini model must be a non-empty string.")

    cleaned_key = api_key.strip()
    cleaned_model = model.strip()
    if "2.5-flash" in cleaned_model.lower():
        raise LLMConfigError(
            "When llm.provider is 'gemini', llm.model must specify a supported BYOK "
            "Gemini model."
        )

    try:
        validated = LLMConfig(
            provider="gemini",
            model=cleaned_model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
    except ValueError as exc:
        raise LLMConfigError(str(exc)) from exc

    return (
        cleaned_key,
        validated.model.strip(),
        validated.temperature,
        validated.max_completion_tokens,
    )


def _validate_generation_overrides(
    *,
    temperature: float,
    max_completion_tokens: int,
    response_model: Any,
) -> None:
    """Validate per-call generation parameters before invoking the Gemini SDK."""
    if not isinstance(response_model, type) or not issubclass(response_model, BaseModel):
        raise LLMConfigError("response_model must be a Pydantic BaseModel subclass.")
    if isinstance(temperature, bool) or not 0.0 <= float(temperature) <= 2.0:
        raise LLMConfigError(f"temperature must be between 0.0 and 2.0, got {temperature!r}.")
    if isinstance(max_completion_tokens, bool) or int(max_completion_tokens) <= 0:
        raise LLMConfigError(
            f"max_completion_tokens must be > 0, got {max_completion_tokens!r}."
        )


def _build_generation_config(
    *,
    system_prompt: str,
    temperature: float,
    max_output_tokens: int,
    response_model: type[BaseModel],
    genai_types: Any | None,
) -> Any:
    """Build ``types.GenerateContentConfig`` when available, else a matching dict."""
    payload: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "response_mime_type": "application/json",
        "response_schema": response_model,
    }
    if genai_types is not None and hasattr(genai_types, "GenerateContentConfig"):
        return genai_types.GenerateContentConfig(**payload)
    return payload


def _parse_structured_response(
    response: Any,
    response_model: type[T],
    model: str,
) -> T:
    """Extract a validated Pydantic instance from a Gemini ``generate_content`` response."""
    if response is None:
        raise LLMProviderError(f"Gemini returned an empty response object for model '{model}'.")

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, response_model):
        return parsed

    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMProviderError(f"Gemini returned an empty response for model '{model}'.")

    try:
        return response_model.model_validate_json(raw_text)
    except (ValidationError, ValueError) as exc:
        raise LLMProviderError(
            f"Gemini response failed schema validation for {response_model.__name__}: {exc}"
        ) from exc


class GeminiBYOKProvider:
    """Optional BYOK Gemini provider implementing ``LLMProvider`` without fallbacks.

    ``google-genai`` is imported lazily only when an actual API call needs a client,
    keeping this module 100% dormant when ``google-genai`` is not installed and
    ``GEMINI_API_KEY`` is unset.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        temperature: float = 0.2,
        max_completion_tokens: int = 2048,
        client: Any | None = None,
    ) -> None:
        cleaned_key, cleaned_model, valid_temp, valid_max_tokens = _validate_gemini_config(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
        self._api_key = cleaned_key
        self._model = cleaned_model
        self._temperature = valid_temp
        self._max_completion_tokens = valid_max_tokens
        self._client = client

    @property
    def provider_name(self) -> str:
        """Return the configured provider identifier."""
        return "gemini"

    @property
    def model_name(self) -> str:
        """Return the configured Gemini model string verbatim."""
        return self._model

    def _resolve_client_and_types(self) -> tuple[Any, Any | None]:
        """Lazily import ``google.genai`` and instantiate a client when needed."""
        if self._client is not None:
            try:
                from google.genai import types as genai_types
            except ImportError:
                genai_types = None
            return self._client, genai_types

        try:
            from google import genai
            from google.genai import types as genai_types
        except ImportError as exc:
            raise ImportError(
                "google-genai is required when llm.provider is set to 'gemini'. "
                "Install it with: pip install -e '.[gemini]' "
                "(or pip install 'google-genai>=1.0.0')."
            ) from exc

        try:
            self._client = genai.Client(api_key=self._api_key)
        except Exception as exc:
            raise LLMProviderError(f"Failed to initialize Gemini client: {exc}") from exc

        return self._client, genai_types

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
    ) -> T:
        """Execute a structured JSON request against the configured Gemini model."""
        effective_temp = self._temperature if temperature is None else temperature
        effective_max_tokens = (
            self._max_completion_tokens if max_completion_tokens is None else max_completion_tokens
        )
        _validate_generation_overrides(
            temperature=effective_temp,
            max_completion_tokens=effective_max_tokens,
            response_model=response_model,
        )

        client, genai_types = self._resolve_client_and_types()
        config = _build_generation_config(
            system_prompt=system_prompt,
            temperature=float(effective_temp),
            max_output_tokens=int(effective_max_tokens),
            response_model=response_model,
            genai_types=genai_types,
        )

        try:
            response = client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=config,
            )
        except Exception as exc:
            raise LLMProviderError(
                f"Gemini request failed for model '{self._model}': {exc}"
            ) from exc

        return _parse_structured_response(response, response_model, self._model)


__all__ = ["GeminiBYOKProvider"]
