"""Groq openai/gpt-oss-120b structured LLM provider with sliding-window 8K TPM limiter."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

import groq
from groq import Groq  # noqa: F401 - allows patching groq.Groq or src.llm.groq_provider.Groq
from pydantic import BaseModel

from src.llm.base import (
    LLMConfigError,
    LLMProviderError,
    build_strict_json_schema,
    estimate_messages_tokens,
)

T = TypeVar("T", bound=BaseModel)

GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_TPM_LIMIT = 8000
DEFAULT_SAFETY_CEILING = 7500
DEFAULT_WINDOW_SECONDS = 60.0
_SUPPORTED_REASONING_EFFORTS = frozenset({"low", "medium", "high"})

_DEFAULT_GROQ_CLS = groq.Groq


@dataclass
class _LedgerEntry:
    reservation_id: str
    timestamp: float
    tokens: int


class TokenBucket:
    """Thread-safe 60-second rolling sliding-window token rate limiter for Groq Free Tier."""

    def __init__(
        self,
        tpm_limit: int = DEFAULT_TPM_LIMIT,
        safety_ceiling: int = DEFAULT_SAFETY_CEILING,
        *,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if tpm_limit <= 0:
            raise ValueError(f"tpm_limit must be > 0, got {tpm_limit}")
        if safety_ceiling <= 0:
            raise ValueError(f"safety_ceiling must be > 0, got {safety_ceiling}")
        if window_seconds <= 0.0:
            raise ValueError(f"window_seconds must be > 0, got {window_seconds}")

        # Keep ceiling strictly <= 7,500 for default 8,000 TPM (0.9375 safety factor).
        proportional_ceiling = max(1, int(tpm_limit * 0.9375))
        self._tpm_limit = tpm_limit
        self._ceiling = min(safety_ceiling, proportional_ceiling)
        self._window_seconds = float(window_seconds)
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn

        self._lock = threading.Lock()
        self._ledger: deque[_LedgerEntry] = deque()
        self._next_id = 1

    @property
    def tpm_limit(self) -> int:
        """Configured nominal tokens-per-minute limit."""
        return self._tpm_limit

    @property
    def ceiling(self) -> int:
        """Effective safety ceiling enforced across the rolling window."""
        return self._ceiling

    @property
    def safety_ceiling(self) -> int:
        """Alias for ``ceiling``."""
        return self._ceiling

    @property
    def window_seconds(self) -> float:
        """Sliding window length in seconds."""
        return self._window_seconds

    @property
    def sleep_fn(self) -> Callable[[float], None]:
        """Injected or default sleep callable used when waiting for capacity."""
        return self._sleep_fn

    @property
    def entries(self) -> list[tuple[float, int]]:
        """Snapshot of active ``(monotonic_ts, tokens)`` entries in the window."""
        with self._lock:
            self._prune_locked(self._time_fn())
            return [(entry.timestamp, entry.tokens) for entry in self._ledger]

    def used_tokens(self) -> int:
        """Return total tokens currently occupying the rolling 60-second window."""
        with self._lock:
            self._prune_locked(self._time_fn())
            return sum(entry.tokens for entry in self._ledger)

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self._window_seconds
        while self._ledger and self._ledger[0].timestamp <= cutoff:
            self._ledger.popleft()

    def acquire(self, estimated_tokens: int) -> str:
        """Reserve ``estimated_tokens`` in the rolling window, sleeping if capacity is full."""
        if estimated_tokens < 0:
            raise ValueError(f"estimated_tokens must be >= 0, got {estimated_tokens}")
        if estimated_tokens > self._ceiling:
            raise ValueError(
                f"Single request estimated_tokens ({estimated_tokens}) exceeds "
                f"TPM safety ceiling ({self._ceiling})."
            )

        while True:
            wait_sec = 0.0
            with self._lock:
                now = self._time_fn()
                self._prune_locked(now)
                current_used = sum(entry.tokens for entry in self._ledger)

                if current_used + estimated_tokens <= self._ceiling:
                    res_id = f"res-{self._next_id}"
                    self._next_id += 1
                    self._ledger.append(
                        _LedgerEntry(
                            reservation_id=res_id,
                            timestamp=now,
                            tokens=estimated_tokens,
                        )
                    )
                    return res_id

                oldest_ts = self._ledger[0].timestamp
                wait_sec = max(0.001, oldest_ts + self._window_seconds + 0.05 - now)

            # Release lock before sleeping so concurrent reconcile() calls cannot deadlock.
            self._sleep_fn(wait_sec)

    def reconcile(self, reservation: str, actual_tokens: int) -> None:
        """Replace a pre-reserved estimate with the provider's reported ``usage.total_tokens``."""
        if actual_tokens < 0:
            raise ValueError(f"actual_tokens must be >= 0, got {actual_tokens}")

        with self._lock:
            for entry in self._ledger:
                if entry.reservation_id == reservation:
                    entry.tokens = int(actual_tokens)
                    return


def _build_groq_client(api_key: str) -> Any:
    """Instantiate the Groq SDK client while respecting module/SDK monkeypatches."""
    client_cls = Groq if Groq is not _DEFAULT_GROQ_CLS else groq.Groq
    return client_cls(api_key=api_key)


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents an HTTP 429 rate-limit response."""
    if isinstance(exc, groq.RateLimitError):
        return True
    if getattr(exc, "status_code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True
    return False


def _is_scalar_header_value(value: Any) -> bool:
    """Ignore unconfigured MagicMock attributes when reading response headers."""
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _parse_retry_after_seconds(raw_value: Any) -> float | None:
    """Parse an integer/float or HTTP-date ``Retry-After`` header value into seconds."""
    if not _is_scalar_header_value(raw_value):
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    delta = dt.timestamp() - time.time()
    return max(0.0, delta)


def _extract_retry_after(exc: BaseException) -> float | None:
    """Extract ``retry-after`` seconds from an exception's response headers if present."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    for key in ("retry-after", "Retry-After"):
        getter = getattr(headers, "get", None)
        if callable(getter):
            candidate = getter(key)
            parsed = _parse_retry_after_seconds(candidate)
            if parsed is not None:
                return parsed

    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if str(key).lower() == "retry-after":
                return _parse_retry_after_seconds(value)

    items_fn = getattr(headers, "items", None)
    if callable(items_fn):
        for key, value in items_fn():
            if str(key).lower() == "retry-after":
                return _parse_retry_after_seconds(value)
    return None


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from either a mapping or an object attribute."""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_total_tokens(response: Any) -> int | None:
    """Return integer ``response.usage.total_tokens`` when reported by the API."""
    usage = _extract_attr_or_key(response, "usage", None)
    if usage is None:
        return None
    total = _extract_attr_or_key(usage, "total_tokens", None)
    if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
        return total
    return None


def _extract_message_content(response: Any) -> str:
    """Extract non-empty assistant JSON content from a chat completion response."""
    choices = _extract_attr_or_key(response, "choices", None)
    if not choices:
        raise LLMProviderError("Groq completion response contained no choices.")

    first_choice = choices[0]
    message = _extract_attr_or_key(first_choice, "message", None)
    if message is None:
        raise LLMProviderError("Groq completion choice contained no message.")

    content = _extract_attr_or_key(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise LLMProviderError("Groq completion message content was empty.")
    return content


class GroqProvider:
    """Free-tier Groq ``openai/gpt-oss-120b`` provider with strict ``json_schema`` output."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = GROQ_MODEL,
        *,
        reasoning_effort: str = "low",
        temperature: float = 0.2,
        max_completion_tokens: int = 2048,
        tpm_limit: int = DEFAULT_TPM_LIMIT,
        safety_ceiling: int = DEFAULT_SAFETY_CEILING,
        max_retries: int = 4,
        base_backoff_sec: float = 1.0,
        max_backoff_sec: float = 60.0,
        client: Any | None = None,
        rate_limiter: TokenBucket | None = None,
        time_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if model != GROQ_MODEL:
            raise LLMConfigError(
                f"GroqProvider supports only '{GROQ_MODEL}' (got {model!r}); "
                "silent model fallbacks are prohibited."
            )
        if reasoning_effort not in _SUPPORTED_REASONING_EFFORTS:
            raise LLMConfigError(
                f"Unsupported reasoning_effort {reasoning_effort!r}; "
                f"expected one of {sorted(_SUPPORTED_REASONING_EFFORTS)}."
            )
        if max_completion_tokens <= 0:
            raise LLMConfigError(
                f"max_completion_tokens must be > 0, got {max_completion_tokens}"
            )
        if max_retries < 0:
            raise LLMConfigError(f"max_retries must be >= 0, got {max_retries}")

        cleaned_key = api_key.strip() if isinstance(api_key, str) else ""
        if client is None:
            if not cleaned_key:
                raise LLMConfigError("GROQ_API_KEY is required when using GroqProvider.")
            self._client = _build_groq_client(cleaned_key)
        else:
            if api_key is not None and not cleaned_key:
                raise LLMConfigError("GROQ_API_KEY cannot be blank.")
            self._client = client

        if rate_limiter is not None:
            self._rate_limiter = rate_limiter
            self._sleep_fn = sleep_fn if sleep_fn is not None else rate_limiter.sleep_fn
        else:
            effective_sleep = sleep_fn if sleep_fn is not None else time.sleep
            effective_time = time_fn if time_fn is not None else time.monotonic
            self._rate_limiter = TokenBucket(
                tpm_limit=tpm_limit,
                safety_ceiling=safety_ceiling,
                time_fn=effective_time,
                sleep_fn=effective_sleep,
            )
            self._sleep_fn = effective_sleep

        self._model = model
        self._reasoning_effort = reasoning_effort
        self._temperature = float(temperature)
        self._max_completion_tokens = int(max_completion_tokens)
        self._max_retries = int(max_retries)
        self._base_backoff_sec = float(base_backoff_sec)
        self._max_backoff_sec = float(max_backoff_sec)

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier."""
        return "groq"

    @property
    def model_name(self) -> str:
        """Pinned Groq model identifier (``openai/gpt-oss-120b``)."""
        return self._model

    @property
    def rate_limiter(self) -> TokenBucket:
        """Expose the active sliding-window ``TokenBucket``."""
        return self._rate_limiter

    def _compute_backoff_delay(self, attempt: int, exc: BaseException) -> float:
        """Compute bounded exponential backoff delay honoring ``Retry-After`` if present."""
        exp_delay = min(self._max_backoff_sec, self._base_backoff_sec * (2**attempt))
        retry_after = _extract_retry_after(exc)
        if retry_after is not None:
            return min(self._max_backoff_sec, max(retry_after, exp_delay))
        return exp_delay

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
    ) -> T:
        """Call ``openai/gpt-oss-120b`` with strict ``json_schema`` and parse into ``T``."""
        effective_temp = self._temperature if temperature is None else float(temperature)
        effective_max_tokens = (
            self._max_completion_tokens
            if max_completion_tokens is None
            else int(max_completion_tokens)
        )
        if effective_max_tokens <= 0:
            raise ValueError(f"max_completion_tokens must be > 0, got {effective_max_tokens}")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        strict_schema = build_strict_json_schema(response_model)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "strict": True,
                "schema": strict_schema,
            },
        }
        estimated_tokens = estimate_messages_tokens(messages) + effective_max_tokens

        last_exc: BaseException | None = None
        for attempt in range(self._max_retries + 1):
            reservation = self._rate_limiter.acquire(estimated_tokens)
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    reasoning_effort=self._reasoning_effort,
                    temperature=effective_temp,
                    max_completion_tokens=effective_max_tokens,
                    response_format=response_format,
                )
            except Exception as exc:
                self._rate_limiter.reconcile(reservation, 0)
                last_exc = exc
                if _is_rate_limit_error(exc) and attempt < self._max_retries:
                    delay = self._compute_backoff_delay(attempt, exc)
                    self._sleep_fn(delay)
                    continue
                if _is_rate_limit_error(exc):
                    raise LLMProviderError(
                        f"Groq rate limit (429) exhausted after {attempt + 1} attempts: {exc}"
                    ) from exc
                raise LLMProviderError(f"Groq completion request failed: {exc}") from exc

            actual_tokens = _extract_total_tokens(response)
            if actual_tokens is not None:
                self._rate_limiter.reconcile(reservation, actual_tokens)

            raw_content = _extract_message_content(response)
            try:
                return response_model.model_validate_json(raw_content)
            except Exception as exc:
                raise LLMProviderError(
                    f"Failed to parse Groq JSON output into {response_model.__name__}: {exc}"
                ) from exc

        raise LLMProviderError(
            f"Groq rate limit (429) exhausted after {self._max_retries + 1} attempts: {last_exc}"
        )


__all__ = [
    "DEFAULT_SAFETY_CEILING",
    "DEFAULT_TPM_LIMIT",
    "DEFAULT_WINDOW_SECONDS",
    "GROQ_MODEL",
    "GroqProvider",
    "TokenBucket",
]
