"""Shared LLM provider protocol, errors, token estimator, and strict JSON schema helper."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# OpenAI/Groq chat framing adds ~4 tokens per message plus 3 tokens for reply priming.
_PER_MESSAGE_OVERHEAD_TOKENS = 4
_REQUEST_PRIMING_OVERHEAD_TOKENS = 3

# Keys stripped from schema nodes when building Groq strict-mode JSON schemas.
# Strip numeric range bounds (`minimum`/`maximum`/...) because Groq strict-mode post-validates
# them instead of constraining token generation, causing HTTP 400 `json_validate_failed` on
# minor LLM score overshoot; Pydantic validators clamp/validate bounds locally after parsing.
_STRIPPED_SCHEMA_KEYS = frozenset(
    {
        "title",
        "default",
        "$schema",
        "$defs",
        "definitions",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    }
)


class LLMConfigError(ValueError):
    """Raised when LLM provider configuration or credentials are missing or invalid."""


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider call fails or returns invalid structured output."""


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by all structured-output LLM providers (no silent fallbacks)."""

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier (e.g. ``'groq'`` or ``'gemini'``)."""
        ...

    @property
    def model_name(self) -> str:
        """Exact model identifier sent to the provider API."""
        ...

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
    ) -> T:
        """Generate a response strictly validated against ``response_model``."""
        ...


def estimate_tokens(text: str) -> int:
    """Conservatively and deterministically estimate tokens for ``text``.

    Uses ~3.5 characters per token (``ceil(len(text) / 3.5) == (2 * len + 6) // 7``),
    providing an ~14% safety margin over the standard 4-chars/token heuristic so
    client-side rate-limiting and chunking stay safely below Groq free-tier TPM caps.
    Returns ``0`` for an empty string.
    """
    if not text:
        return 0
    return (len(text) * 2 + 6) // 7


def estimate_messages_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Estimate total input tokens for a sequence of chat messages including framing."""
    if not messages:
        return 0

    total = _REQUEST_PRIMING_OVERHEAD_TOKENS
    for message in messages:
        role = message.get("role") or ""
        content = message.get("content") or ""
        total += _PER_MESSAGE_OVERHEAD_TOKENS
        total += estimate_tokens(role)
        total += estimate_tokens(content)
        name = message.get("name")
        if name:
            total += estimate_tokens(name) + 1
    return total


def _extract_ref_name(ref: str) -> str:
    """Extract definition name from a local ``#/$defs/...`` or ``#/definitions/...`` ref."""
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            return ref[len(prefix) :]
    raise ValueError(f"Unsupported $ref target in strict JSON schema: {ref!r}")


def _resolve_and_strictify(
    node: dict[str, Any],
    defs: Mapping[str, dict[str, Any]],
    active_refs: frozenset[str],
) -> dict[str, Any]:
    """Recursively dereference ``$ref``s and enforce Groq strict ``json_schema`` rules."""
    working = copy.deepcopy(node)

    # Dereference local $ref first while checking for cycles.
    if "$ref" in working:
        ref = str(working.pop("$ref"))
        ref_name = _extract_ref_name(ref)
        if ref_name in active_refs:
            raise ValueError(
                f"Recursive $ref ({ref!r}) is not supported in strict JSON schema mode."
            )
        if ref_name not in defs:
            raise ValueError(f"Unresolved $ref target {ref!r} in JSON schema.")

        resolved = _resolve_and_strictify(
            defs[ref_name],
            defs,
            active_refs | {ref_name},
        )
        for key, value in working.items():
            if key in _STRIPPED_SCHEMA_KEYS:
                continue
            if key == "description" or key not in resolved:
                resolved[key] = value
        working = resolved

    for stripped_key in _STRIPPED_SCHEMA_KEYS:
        working.pop(stripped_key, None)

    # Flatten single-element allOf wrappers when no explicit properties exist on the outer node.
    all_of = working.get("allOf")
    if isinstance(all_of, list) and len(all_of) == 1 and "properties" not in working:
        working.pop("allOf")
        inner = _resolve_and_strictify(all_of[0], defs, active_refs)
        for key, value in working.items():
            if key == "description" or key not in inner:
                inner[key] = value
        working = inner

    # Transform child schema containers (never treating the `properties` dict itself as a node).
    raw_props = working.get("properties")
    if isinstance(raw_props, dict):
        working["properties"] = {
            prop_name: _resolve_and_strictify(prop_schema, defs, active_refs)
            for prop_name, prop_schema in raw_props.items()
        }

    if "items" in working:
        items = working["items"]
        if isinstance(items, dict):
            working["items"] = _resolve_and_strictify(items, defs, active_refs)
        elif isinstance(items, list):
            working["items"] = [
                _resolve_and_strictify(item, defs, active_refs) if isinstance(item, dict) else item
                for item in items
            ]

    if "prefixItems" in working and isinstance(working["prefixItems"], list):
        working["prefixItems"] = [
            _resolve_and_strictify(item, defs, active_refs) if isinstance(item, dict) else item
            for item in working["prefixItems"]
        ]

    for combiner in ("anyOf", "oneOf", "allOf"):
        variants = working.get(combiner)
        if isinstance(variants, list):
            working[combiner] = [
                _resolve_and_strictify(sub, defs, active_refs) if isinstance(sub, dict) else sub
                for sub in variants
            ]

    if "not" in working and isinstance(working["not"], dict):
        working["not"] = _resolve_and_strictify(working["not"], defs, active_refs)

    # Enforce strict-mode invariants on every object node anywhere in the tree.
    if working.get("type") == "object" or "properties" in working:
        working["type"] = "object"
        props = working.get("properties")
        if not isinstance(props, dict):
            props = {}
            working["properties"] = props
        working["required"] = list(props.keys())
        working["additionalProperties"] = False

    return working


def build_strict_json_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Build a dereferenced, Groq strict-mode compatible JSON schema from a Pydantic model.

    Guarantees that:
    - All ``$defs`` / ``$ref`` references are dereferenced inline (non-recursive models).
    - Every object node anywhere in the schema sets ``"additionalProperties": False`` and
      lists all keys of its ``"properties"`` map in ``"required"``.
    - Unsupported or erratic strict-mode metadata keys (``"title"``, ``"default"``,
      ``"$defs"``, ``"minimum"``, ``"maximum"``, ``"exclusiveMinimum"``,
      ``"exclusiveMaximum"``) are removed from schema nodes without touching field names
      inside ``"properties"``.
    """
    if not (isinstance(response_model, type) and issubclass(response_model, BaseModel)):
        raise TypeError(
            f"response_model must be a Pydantic BaseModel subclass, got {response_model!r}"
        )

    raw_schema = response_model.model_json_schema()
    defs: dict[str, dict[str, Any]] = {}
    for key in ("$defs", "definitions"):
        raw_defs = raw_schema.get(key)
        if isinstance(raw_defs, dict):
            defs.update(raw_defs)

    return _resolve_and_strictify(raw_schema, defs, frozenset())


__all__ = [
    "LLMConfigError",
    "LLMProvider",
    "LLMProviderError",
    "build_strict_json_schema",
    "estimate_messages_tokens",
    "estimate_tokens",
]
