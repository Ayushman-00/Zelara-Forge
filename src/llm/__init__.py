"""LLM provider factory with zero automatic cross-provider fallbacks."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from src.config import AppSettings, LLMConfig, load_settings
from src.llm.base import (
    LLMConfigError,
    LLMProvider,
    LLMProviderError,
    build_strict_json_schema,
    estimate_messages_tokens,
    estimate_tokens,
)
from src.llm.groq_provider import GROQ_MODEL, GroqProvider, TokenBucket


def _resolve_mapping_key(
    mapping: Mapping[str, Any],
    lower_name: str,
    upper_name: str,
    *,
    allow_generic_api_key: bool = False,
) -> str:
    """Resolve an API key explicitly supplied in a mapping, falling back only to env."""
    if lower_name in mapping:
        return str(mapping[lower_name] or "").strip()
    if upper_name in mapping:
        return str(mapping[upper_name] or "").strip()
    if allow_generic_api_key and "api_key" in mapping:
        return str(mapping["api_key"] or "").strip()
    return os.environ.get(upper_name, "").strip()


def _extract_settings_and_keys(
    config: AppSettings | Mapping[str, Any] | None,
) -> tuple[LLMConfig, str, str]:
    """Normalize config input into ``(LLMConfig, groq_key, gemini_key)``."""
    if config is None:
        settings = load_settings()
        return settings.llm, settings.groq_api_key.strip(), settings.gemini_api_key.strip()

    if isinstance(config, AppSettings):
        return config.llm, config.groq_api_key.strip(), config.gemini_api_key.strip()

    if isinstance(config, Mapping):
        if "llm" in config:
            raw_llm = config["llm"]
            if not isinstance(raw_llm, Mapping):
                raise LLMConfigError("config['llm'] must be a mapping when provided.")
            is_flat_llm = False
        elif "provider" in config:
            raw_llm = {
                key: config[key]
                for key in (
                    "provider",
                    "model",
                    "reasoning_effort",
                    "tpm_limit",
                    "temperature",
                    "max_completion_tokens",
                )
                if key in config
            }
            is_flat_llm = True
        else:
            raw_llm = {}
            is_flat_llm = False

        try:
            llm_cfg = LLMConfig.model_validate(raw_llm)
        except Exception as exc:
            raise LLMConfigError(f"Invalid LLM configuration: {exc}") from exc

        groq_key = _resolve_mapping_key(
            config,
            "groq_api_key",
            "GROQ_API_KEY",
            allow_generic_api_key=is_flat_llm and llm_cfg.provider == "groq",
        )
        gemini_key = _resolve_mapping_key(
            config,
            "gemini_api_key",
            "GEMINI_API_KEY",
            allow_generic_api_key=is_flat_llm and llm_cfg.provider == "gemini",
        )
        return llm_cfg, groq_key, gemini_key

    raise LLMConfigError(
        f"config must be AppSettings, Mapping, or None, got {type(config).__name__}"
    )


def get_llm_provider(config: AppSettings | Mapping[str, Any] | None = None) -> LLMProvider:
    """Instantiate the explicitly configured ``LLMProvider`` with zero fallback chains.

    - ``provider == "groq"``: returns ``GroqProvider`` pinned to ``openai/gpt-oss-120b``.
    - ``provider == "gemini"``: lazily imports ``GeminiBYOKProvider`` only inside this
      branch so ``src.llm`` remains import-safe without ``google-genai`` or ``GEMINI_API_KEY``.
    """
    llm_cfg, groq_key, gemini_key = _extract_settings_and_keys(config)

    if llm_cfg.provider == "groq":
        if not groq_key:
            raise LLMConfigError("GROQ_API_KEY is required when llm.provider is 'groq'.")
        if llm_cfg.model != GROQ_MODEL:
            raise LLMConfigError(
                f"Groq LLM provider must use '{GROQ_MODEL}' (got {llm_cfg.model!r})."
            )
        return GroqProvider(
            api_key=groq_key,
            model=llm_cfg.model,
            reasoning_effort=llm_cfg.reasoning_effort,
            temperature=llm_cfg.temperature,
            max_completion_tokens=llm_cfg.max_completion_tokens,
            tpm_limit=llm_cfg.tpm_limit,
        )

    if llm_cfg.provider == "gemini":
        if not gemini_key:
            raise LLMConfigError("GEMINI_API_KEY is required when llm.provider is 'gemini'.")
        # Strict lazy import so optional google-genai is never touched on default Groq paths.
        from src.llm.gemini_byok import GeminiBYOKProvider

        return GeminiBYOKProvider(
            api_key=gemini_key,
            model=llm_cfg.model,
            temperature=llm_cfg.temperature,
            max_completion_tokens=llm_cfg.max_completion_tokens,
        )

    raise LLMConfigError(f"Unsupported LLM provider: {llm_cfg.provider!r}")


__all__ = [
    "GROQ_MODEL",
    "GroqProvider",
    "LLMConfigError",
    "LLMProvider",
    "LLMProviderError",
    "TokenBucket",
    "build_strict_json_schema",
    "estimate_messages_tokens",
    "estimate_tokens",
    "get_llm_provider",
]
