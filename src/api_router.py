"""Unified 3-way AI provider router (``groq`` | ``gemini`` | ``both``)."""

from __future__ import annotations

from typing import Literal, cast

from src.config import AppSettings
from src.llm.base import LLMConfigError, LLMProvider
from src.llm.gemini_rest import GeminiRestProvider
from src.llm.groq_provider import GROQ_MODEL, GroqProvider

ApiMode = Literal["groq", "gemini", "both"]
API_MODES: tuple[ApiMode, ...] = ("groq", "gemini", "both")


def normalize_api_mode(raw: str | None, *, default: ApiMode = "both") -> ApiMode:
    """Validate and canonicalize ``raw`` into ``'groq'``, ``'gemini'``, or ``'both'``."""
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ValueError(f"api_mode must be a string or None, got {type(raw).__name__}.")
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in API_MODES:
        return cast(ApiMode, cleaned)
    allowed = ", ".join(API_MODES)
    raise ValueError(f"Unsupported api_mode {raw!r}; expected one of: {allowed}.")


def _build_groq_provider(settings: AppSettings, api_key: str) -> GroqProvider:
    return GroqProvider(
        api_key=api_key,
        model=GROQ_MODEL,
        reasoning_effort=settings.llm.reasoning_effort,
        temperature=settings.llm.temperature,
        max_completion_tokens=settings.llm.max_completion_tokens,
        tpm_limit=settings.llm.tpm_limit,
    )


def _build_gemini_provider(settings: AppSettings, api_key: str) -> GeminiRestProvider:
    return GeminiRestProvider(
        api_key=api_key,
        model=settings.multimodal.vision_model,
        temperature=settings.llm.temperature,
        max_completion_tokens=settings.llm.max_completion_tokens,
    )


def resolve_llm_provider(
    settings: AppSettings,
    *,
    api_mode: ApiMode = "both",
    prefer_gemini_for_hinglish: bool = False,
) -> LLMProvider:
    """Resolve an ``LLMProvider`` strictly matching ``api_mode`` without hidden jumps."""
    mode = normalize_api_mode(api_mode)
    groq_key = settings.groq_api_key.strip()
    gemini_key = settings.gemini_api_key.strip()

    if mode == "groq":
        if not groq_key:
            raise LLMConfigError("GROQ_API_KEY is required when api_mode is 'groq'.")
        return _build_groq_provider(settings, groq_key)

    if mode == "gemini":
        if not gemini_key:
            raise LLMConfigError("GEMINI_API_KEY is required when api_mode is 'gemini'.")
        return _build_gemini_provider(settings, gemini_key)

    # mode == "both": prefer Gemini REST (250K TPM, native Hinglish), else Groq if present.
    _ = prefer_gemini_for_hinglish
    if gemini_key:
        return _build_gemini_provider(settings, gemini_key)
    if groq_key:
        return _build_groq_provider(settings, groq_key)
    raise LLMConfigError(
        "At least one of GEMINI_API_KEY or GROQ_API_KEY is required when api_mode is 'both'."
    )


def resolve_stt_backend(
    settings: AppSettings,
    *,
    api_mode: ApiMode = "both",
    language: str | None = None,
) -> Literal["groq", "gemini"]:
    """Resolve the STT backend for ``api_mode`` (``'groq'`` or ``'gemini'``)."""
    _ = (settings, language)
    mode = normalize_api_mode(api_mode)
    if mode == "gemini":
        return "gemini"
    return "groq"


def resolve_vision_backend(
    settings: AppSettings,
    *,
    api_mode: ApiMode = "both",
) -> Literal["groq_qwen", "gemini", "offline_motion"]:
    """Resolve the visual curation backend for ``api_mode``."""
    mode = normalize_api_mode(api_mode)
    if mode == "groq":
        return "groq_qwen"
    if mode == "gemini":
        return "gemini"

    if settings.gemini_api_key.strip():
        return "gemini"
    if settings.groq_api_key.strip():
        return "groq_qwen"
    return "offline_motion"


__all__ = [
    "API_MODES",
    "ApiMode",
    "normalize_api_mode",
    "resolve_llm_provider",
    "resolve_stt_backend",
    "resolve_vision_backend",
]
