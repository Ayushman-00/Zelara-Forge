"""Groq Qwen multimodal vision caller sending 1 contact sheet per request (under 8K TPM)."""

from __future__ import annotations

import base64
import email.utils
import math
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.llm.base import LLMConfigError, LLMProviderError, build_strict_json_schema

T = TypeVar("T", bound=BaseModel)

DEFAULT_GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_VISION_TIMEOUT_SEC = 60.0
DEFAULT_GROQ_VISION_MAX_RETRIES = 4


def _coerce_clamped_int(value: Any, *, low: int, high: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric score, got bool: {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Expected finite numeric score, got {value!r}")
    return min(high, max(low, int(round(parsed))))


class VisualShortItem(BaseModel):
    """Strict visual highlight candidate emitted by Groq Qwen vision."""

    model_config = ConfigDict(extra="forbid")

    start_sec: float = Field(ge=0.0, description="Start timestamp in source-clip seconds.")
    end_sec: float = Field(ge=0.0, description="End timestamp in source-clip seconds.")
    virality_score: int = Field(description="Overall virality score (0-99).")
    hook: int = Field(description="Visual hook strength score (0-25).")
    flow: int = Field(description="Pacing and flow score (0-25).")
    emotion: int = Field(description="Emotional / curiosity resonance score (0-25).")
    shareability: int = Field(description="Shareability score (0-25).")
    rationale: str = Field(default="", description="Concise 1-line rationale.")
    hook_banner: str = Field(default="", description="3-6 punchy words for opening hook banner.")
    title: str = Field(default="", description="Catchy YouTube Shorts title.")
    description: str = Field(default="", description="Concise Shorts description.")
    hashtags: list[str] = Field(default_factory=list, description="3-5 relevant hashtags.")
    broll_queries: list[str] = Field(
        default_factory=list,
        description="0-2 concise stock B-roll search queries.",
    )

    @field_validator("hook", "flow", "emotion", "shareability", mode="before")
    @classmethod
    def _clamp_subscore(cls, value: Any) -> int:
        return _coerce_clamped_int(value, low=0, high=25)

    @field_validator("virality_score", mode="before")
    @classmethod
    def _clamp_virality(cls, value: Any) -> int:
        return _coerce_clamped_int(value, low=0, high=99)


class VisualShortBatch(BaseModel):
    """Strict JSON schema batch response returned by Groq Qwen vision for one contact sheet."""

    model_config = ConfigDict(extra="forbid")

    clips: list[VisualShortItem] = Field(
        default_factory=list,
        description="Selected visual Shorts candidates in source-clip seconds.",
    )


def _is_retryable_status(status_code: int | None) -> bool:
    return status_code is not None and (status_code == 429 or 500 <= status_code < 600)


def _parse_retry_after_seconds(headers: Any) -> float | None:
    if headers is None:
        return None
    raw_value: Any = None
    getter = getattr(headers, "get", None)
    if callable(getter):
        raw_value = getter("Retry-After") or getter("retry-after")
    if not isinstance(raw_value, (str, int, float)) or isinstance(raw_value, bool):
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        secs = float(text)
        if math.isfinite(secs):
            return min(60.0, max(0.5, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if math.isfinite(delta):
            return min(60.0, max(0.5, delta))
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def _extract_choice_content(payload: Any, model: str) -> str:
    if not isinstance(payload, dict):
        raise LLMProviderError(f"Groq vision returned non-object response for '{model}'.")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMProviderError(f"Groq vision response contained no choices for '{model}'.")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise LLMProviderError(f"Groq vision message content was empty for '{model}'.")
    return content.strip()


def call_groq_vision_sheet(
    *,
    api_key: str,
    image_bytes: bytes,
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_GROQ_VISION_MODEL,
    response_model: type[T] = VisualShortBatch,  # type: ignore[assignment]
    temperature: float = 0.2,
    max_completion_tokens: int = 1024,
    timeout_sec: float = DEFAULT_GROQ_VISION_TIMEOUT_SEC,
    max_retries: int = DEFAULT_GROQ_VISION_MAX_RETRIES,
    base_backoff_sec: float = 2.0,
    max_backoff_sec: float = 60.0,
    mime_type: str = "image/jpeg",
    api_url: str = GROQ_CHAT_COMPLETIONS_URL,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> T:
    """Send 1 contact-sheet image to Groq Qwen vision with strict JSON schema output.

    Omits ``reasoning_format`` intentionally so strict JSON mode never conflicts with
    raw reasoning output tokens.
    """
    cleaned_key = api_key.strip() if isinstance(api_key, str) else ""
    if not cleaned_key:
        raise LLMConfigError("GROQ_API_KEY is required when using Groq Qwen vision.")
    if not image_bytes:
        raise ValueError("image_bytes must be non-empty for Groq vision requests.")
    if not isinstance(response_model, type) or not issubclass(response_model, BaseModel):
        raise LLMConfigError("response_model must be a Pydantic BaseModel subclass.")
    if max_completion_tokens <= 0:
        raise LLMConfigError(f"max_completion_tokens must be > 0, got {max_completion_tokens!r}.")
    if max_retries < 0:
        raise LLMConfigError(f"max_retries must be >= 0, got {max_retries!r}.")

    cleaned_model = model.strip() or DEFAULT_GROQ_VISION_MODEL
    b64_image = base64.b64encode(image_bytes).decode("ascii")
    data_uri = f"data:{mime_type};base64,{b64_image}"
    strict_schema = build_strict_json_schema(response_model)

    payload: dict[str, Any] = {
        "model": cleaned_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ],
        "temperature": float(temperature),
        "max_completion_tokens": int(max_completion_tokens),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "strict": True,
                "schema": strict_schema,
            },
        },
    }
    headers = {
        "Authorization": f"Bearer {cleaned_key}",
        "Content-Type": "application/json",
    }

    poster = client.post if client is not None else httpx.post
    eff_sleep = sleep_fn if sleep_fn is not None else time.sleep
    last_error: LLMProviderError | None = None

    for attempt in range(max_retries + 1):
        try:
            resp = poster(
                api_url,
                headers=headers,
                json=payload,
                timeout=timeout_sec,
            )
            status_code = getattr(resp, "status_code", 200)
            if _is_retryable_status(status_code) and attempt < max_retries:
                retry_after = _parse_retry_after_seconds(getattr(resp, "headers", None))
                exp_delay = min(max_backoff_sec, base_backoff_sec * (2**attempt))
                wait_sec = (
                    min(max_backoff_sec, max(retry_after, exp_delay))
                    if retry_after is not None
                    else exp_delay
                )
                eff_sleep(wait_sec)
                continue
            resp.raise_for_status()
            body = resp.json()
            raw_content = _extract_choice_content(body, cleaned_model)
            return response_model.model_validate_json(raw_content)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else None
            detail = exc.response.text[:400] if exc.response is not None else str(exc)
            last_error = LLMProviderError(
                f"Groq vision HTTP {status or 'unknown'} for model '{cleaned_model}': {detail}"
            )
            if _is_retryable_status(status) and attempt < max_retries:
                retry_after = _parse_retry_after_seconds(getattr(exc.response, "headers", None))
                exp_delay = min(max_backoff_sec, base_backoff_sec * (2**attempt))
                wait_sec = (
                    min(max_backoff_sec, max(retry_after, exp_delay))
                    if retry_after is not None
                    else exp_delay
                )
                eff_sleep(wait_sec)
                continue
            raise last_error from exc
        except (ValidationError, ValueError) as exc:
            raise LLMProviderError(
                f"Failed to parse Groq vision JSON output into {response_model.__name__}: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            last_error = LLMProviderError(
                f"Groq vision request failed for model '{cleaned_model}': {exc}"
            )
            if attempt < max_retries:
                eff_sleep(min(max_backoff_sec, base_backoff_sec * (2**attempt)))
                continue
            raise last_error from exc

    raise last_error or LLMProviderError(
        f"Groq vision request failed after {max_retries + 1} attempts for '{cleaned_model}'."
    )


__all__ = [
    "DEFAULT_GROQ_VISION_MAX_RETRIES",
    "DEFAULT_GROQ_VISION_MODEL",
    "DEFAULT_GROQ_VISION_TIMEOUT_SEC",
    "GROQ_CHAT_COMPLETIONS_URL",
    "VisualShortBatch",
    "VisualShortItem",
    "call_groq_vision_sheet",
]
