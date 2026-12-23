"""Zero-dependency Google Gemini REST provider and Files API chunked transcription."""

from __future__ import annotations

import copy
import email.utils
import json
import logging
import math
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.contracts import Transcript, TranscriptSegment, WordToken
from src.ffmpeg_utils import resolve_ffmpeg_binary, resolve_ffprobe_binary
from src.llm.base import LLMConfigError, LLMProviderError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_UPLOAD_BASE = "https://generativelanguage.googleapis.com/upload/v1beta/files"
DEFAULT_GEMINI_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_STT_MODEL = "gemini-transcribe-1"
DEFAULT_GEMINI_TIMEOUT_SEC = 60.0
DEFAULT_GEMINI_STT_TIMEOUT_SEC = 120.0
DEFAULT_CHUNK_DURATION_SEC = 1200.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_POLL_INTERVAL_SEC = 1.0
DEFAULT_POLL_TIMEOUT_SEC = 120.0

_AUDIO_MIME_BY_SUFFIX: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

_STRIPPED_GEMINI_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "$schema",
        "$defs",
        "definitions",
        "title",
        "default",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    }
)


class _GeminiWordItem(BaseModel):
    """Strict word-level timestamp item emitted by Gemini verbatim transcription."""

    model_config = ConfigDict(extra="forbid")

    word: str = Field(description="Single spoken word token.")
    start: float = Field(description="Start offset in seconds relative to this audio chunk.")
    end: float = Field(description="End offset in seconds relative to this audio chunk.")


class _GeminiTranscriptOutput(BaseModel):
    """Strict structured transcript output emitted by Gemini verbatim transcription."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(description="Detected or requested language label or ISO code.")
    text: str = Field(description="Complete verbatim transcript text for this audio chunk.")
    words: list[_GeminiWordItem] = Field(
        default_factory=list,
        description="Chronological word tokens with start/end timestamps in seconds.",
    )


def _extract_ref_name(ref: str) -> str:
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            return ref[len(prefix) :]
    raise ValueError(f"Unsupported $ref target in Gemini response schema: {ref!r}")


def _clean_gemini_schema_node(
    node: dict[str, Any],
    defs: Mapping[str, dict[str, Any]],
    active_refs: frozenset[str],
) -> dict[str, Any]:
    working = copy.deepcopy(node)

    if "$ref" in working:
        ref = str(working.pop("$ref"))
        ref_name = _extract_ref_name(ref)
        if ref_name in active_refs:
            raise ValueError(f"Recursive $ref ({ref!r}) is not supported in Gemini responseSchema.")
        if ref_name not in defs:
            raise ValueError(f"Unresolved $ref target {ref!r} in Gemini responseSchema.")
        resolved = _clean_gemini_schema_node(defs[ref_name], defs, active_refs | {ref_name})
        for key, value in working.items():
            if key in _STRIPPED_GEMINI_SCHEMA_KEYS:
                continue
            if key == "description" or key not in resolved:
                resolved[key] = value
        working = resolved

    for stripped_key in _STRIPPED_GEMINI_SCHEMA_KEYS:
        working.pop(stripped_key, None)

    if "const" in working:
        const_val = working.pop("const")
        working.setdefault("enum", [const_val])

    # Convert Pydantic `T | None` (anyOf: [T, {"type": "null"}]) to OpenAPI 3.0 `nullable: True`.
    for combiner in ("anyOf", "oneOf"):
        variants = working.get(combiner)
        if isinstance(variants, list):
            non_null: list[dict[str, Any]] = []
            saw_null = False
            for variant in variants:
                if isinstance(variant, dict) and variant.get("type") == "null":
                    saw_null = True
                elif isinstance(variant, dict):
                    non_null.append(_clean_gemini_schema_node(variant, defs, active_refs))
            if saw_null and len(non_null) == 1:
                working.pop(combiner)
                merged = non_null[0]
                merged["nullable"] = True
                for key, value in working.items():
                    if key == "description" or key not in merged:
                        merged[key] = value
                working = merged
            else:
                working[combiner] = non_null

    all_of = working.get("allOf")
    if isinstance(all_of, list) and len(all_of) == 1 and "properties" not in working:
        working.pop("allOf")
        inner = _clean_gemini_schema_node(all_of[0], defs, active_refs)
        for key, value in working.items():
            if key == "description" or key not in inner:
                inner[key] = value
        working = inner
    elif isinstance(all_of, list):
        working["allOf"] = [
            _clean_gemini_schema_node(sub, defs, active_refs) if isinstance(sub, dict) else sub
            for sub in all_of
        ]

    raw_props = working.get("properties")
    if isinstance(raw_props, dict):
        working["properties"] = {
            prop_name: _clean_gemini_schema_node(prop_schema, defs, active_refs)
            for prop_name, prop_schema in raw_props.items()
        }

    if "items" in working:
        items = working["items"]
        if isinstance(items, dict):
            working["items"] = _clean_gemini_schema_node(items, defs, active_refs)
        elif isinstance(items, list):
            working["items"] = [
                _clean_gemini_schema_node(item, defs, active_refs)
                if isinstance(item, dict)
                else item
                for item in items
            ]

    if working.get("type") == "object" or "properties" in working:
        working["type"] = "object"
        props = working.get("properties")
        if isinstance(props, dict) and "required" in working:
            working["required"] = [key for key in working["required"] if key in props]

    return working


def _build_gemini_response_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Build a dereferenced JSON schema compatible with Gemini REST ``responseSchema``."""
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

    return _clean_gemini_schema_node(raw_schema, defs, frozenset())


def _is_retryable_status(status_code: int | None) -> bool:
    return status_code is not None and (status_code == 429 or 500 <= status_code < 600)


def _parse_retry_after_seconds(header_value: Any) -> float | None:
    if not isinstance(header_value, (str, int, float)) or isinstance(header_value, bool):
        return None
    cleaned = str(header_value).strip()
    if not cleaned:
        return None
    try:
        secs = float(cleaned)
        if math.isfinite(secs):
            return min(60.0, max(0.5, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if math.isfinite(delta):
            return min(60.0, max(0.5, delta))
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def _get_header_case_insensitive(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    target = name.lower()
    getter = getattr(headers, "get", None)
    if callable(getter):
        for candidate in (name, name.lower(), name.title()):
            val = getter(candidate)
            if isinstance(val, str) and val.strip():
                return val.strip()
    items_fn = getattr(headers, "items", None)
    if callable(items_fn):
        for key, value in items_fn():
            if str(key).lower() == target and isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _extract_rest_text(payload: Any, model: str) -> str:
    if not isinstance(payload, dict):
        raise LLMProviderError(f"Gemini REST returned non-object JSON payload for '{model}'.")
    if payload.get("error"):
        raise LLMProviderError(f"Gemini REST error for model '{model}': {payload['error']}")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = payload.get("promptFeedback")
        raise LLMProviderError(
            f"Gemini REST returned no candidates for model '{model}' (feedback={feedback!r})."
        )
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first, dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    texts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    joined = "".join(texts).strip()
    if not joined:
        finish_reason = first.get("finishReason") if isinstance(first, dict) else None
        raise LLMProviderError(
            f"Gemini REST returned empty candidate text for model '{model}' "
            f"(finishReason={finish_reason!r})."
        )
    return joined


def _validate_gemini_model_name(model: str) -> str:
    if not isinstance(model, str) or not model.strip():
        raise LLMConfigError("Gemini model must be a non-empty string.")
    cleaned = model.strip()
    if "2.5-flash" in cleaned.lower():
        raise LLMConfigError(
            f"Unsupported Gemini model {cleaned!r}; specify a supported Gemini model."
        )
    return cleaned


def _post_with_retries(
    *,
    url: str,
    headers: dict[str, str],
    json_payload: dict[str, Any] | None = None,
    content_bytes: bytes | None = None,
    timeout_sec: float,
    max_retries: int,
    model_label: str,
    client: httpx.Client | None,
    sleep_fn: Callable[[float], None],
) -> httpx.Response:
    poster = client.post if client is not None else httpx.post
    last_error: LLMProviderError | None = None

    for attempt in range(max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "headers": headers,
                "timeout": timeout_sec,
            }
            if json_payload is not None:
                kwargs["json"] = json_payload
            if content_bytes is not None:
                kwargs["content"] = content_bytes

            resp = poster(url, **kwargs)
            status_code = getattr(resp, "status_code", 200)
            if _is_retryable_status(status_code) and attempt < max_retries:
                retry_after = _parse_retry_after_seconds(
                    _get_header_case_insensitive(getattr(resp, "headers", None), "Retry-After")
                )
                wait_sec = retry_after if retry_after is not None else min(60.0, 2.0 * (2**attempt))
                sleep_fn(wait_sec)
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else None
            detail = exc.response.text[:400] if exc.response is not None else str(exc)
            last_error = LLMProviderError(
                f"Gemini REST HTTP {status or 'unknown'} for model '{model_label}': {detail}"
            )
            if _is_retryable_status(status) and attempt < max_retries:
                retry_after = _parse_retry_after_seconds(
                    _get_header_case_insensitive(
                        getattr(exc.response, "headers", None), "Retry-After"
                    )
                )
                wait_sec = retry_after if retry_after is not None else min(60.0, 2.0 * (2**attempt))
                sleep_fn(wait_sec)
                continue
            raise last_error from exc
        except httpx.HTTPError as exc:
            last_error = LLMProviderError(
                f"Gemini REST request failed for model '{model_label}': {exc}"
            )
            if attempt < max_retries:
                sleep_fn(min(60.0, 2.0 * (2**attempt)))
                continue
            raise last_error from exc

    raise last_error or LLMProviderError(
        f"Gemini REST request failed after {max_retries + 1} attempts for '{model_label}'."
    )


class GeminiRestProvider:
    """Zero-dependency Gemini REST structured-output provider implementing ``LLMProvider``."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_LLM_MODEL,
        *,
        temperature: float = 0.2,
        max_completion_tokens: int = 2048,
        timeout_sec: float = DEFAULT_GEMINI_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        api_base: str = DEFAULT_GEMINI_API_BASE,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        cleaned_key = api_key.strip() if isinstance(api_key, str) else ""
        if not cleaned_key:
            raise LLMConfigError("GEMINI_API_KEY is required when using GeminiRestProvider.")
        cleaned_model = _validate_gemini_model_name(model)
        if isinstance(temperature, bool) or not 0.0 <= float(temperature) <= 2.0:
            raise LLMConfigError(f"temperature must be between 0.0 and 2.0, got {temperature!r}.")
        if isinstance(max_completion_tokens, bool) or int(max_completion_tokens) <= 0:
            raise LLMConfigError(
                f"max_completion_tokens must be > 0, got {max_completion_tokens!r}."
            )
        if timeout_sec <= 0.0:
            raise LLMConfigError(f"timeout_sec must be > 0, got {timeout_sec!r}.")
        if max_retries < 0:
            raise LLMConfigError(f"max_retries must be >= 0, got {max_retries!r}.")

        self._api_key = cleaned_key
        self._model = cleaned_model
        self._temperature = float(temperature)
        self._max_completion_tokens = int(max_completion_tokens)
        self._timeout_sec = float(timeout_sec)
        self._max_retries = int(max_retries)
        self._api_base = api_base.rstrip("/")
        self._client = client
        self._sleep_fn = sleep_fn if sleep_fn is not None else time.sleep

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier."""
        return "gemini"

    @property
    def model_name(self) -> str:
        """Exact Gemini model identifier sent to the REST API."""
        return self._model

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
    ) -> T:
        """Call Gemini REST ``generateContent`` with ``responseSchema`` and validate into ``T``."""
        if not isinstance(response_model, type) or not issubclass(response_model, BaseModel):
            raise LLMConfigError("response_model must be a Pydantic BaseModel subclass.")

        effective_temp = self._temperature if temperature is None else float(temperature)
        effective_max_tokens = (
            self._max_completion_tokens
            if max_completion_tokens is None
            else int(max_completion_tokens)
        )
        if not 0.0 <= effective_temp <= 2.0:
            raise LLMConfigError(f"temperature must be between 0.0 and 2.0, got {temperature!r}.")
        if effective_max_tokens <= 0:
            raise LLMConfigError(
                f"max_completion_tokens must be > 0, got {max_completion_tokens!r}."
            )

        response_schema = _build_gemini_response_schema(response_model)
        url = f"{self._api_base}/models/{self._model}:generateContent"
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": effective_temp,
                "maxOutputTokens": effective_max_tokens,
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        resp = _post_with_retries(
            url=url,
            headers=headers,
            json_payload=payload,
            timeout_sec=self._timeout_sec,
            max_retries=self._max_retries,
            model_label=self._model,
            client=self._client,
            sleep_fn=self._sleep_fn,
        )
        try:
            body = resp.json()
        except ValueError as exc:
            raise LLMProviderError(
                f"Gemini REST returned invalid JSON envelope for '{self._model}': {exc}"
            ) from exc

        raw_text = _extract_rest_text(body, self._model)
        try:
            return response_model.model_validate_json(_strip_json_fences(raw_text))
        except (ValidationError, ValueError) as exc:
            raise LLMProviderError(
                f"Gemini response failed schema validation for {response_model.__name__}: {exc}"
            ) from exc


def _probe_audio_duration_best_effort(audio_path: Path) -> float | None:
    ffprobe_exe = resolve_ffprobe_binary()
    try:
        proc = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        payload = json.loads(proc.stdout or "{}")
        dur = float((payload.get("format") or {}).get("duration") or 0.0)
        return dur if math.isfinite(dur) and dur > 0.0 else None
    except (ValueError, TypeError):
        return None


def _split_audio_for_gemini(
    audio_path: Path,
    total_duration_sec: float,
    chunk_duration_sec: float,
    tmp_dir: Path,
) -> list[tuple[Path, float, float]]:
    """Extract fixed-window chunks using FFmpeg stream copy and return ``(path, offset, dur)``."""
    ffmpeg_exe = resolve_ffmpeg_binary()
    suffix = audio_path.suffix.lower() or ".mp3"
    chunks: list[tuple[Path, float, float]] = []
    cursor = 0.0
    idx = 0
    while cursor < total_duration_sec - 1e-3:
        seg_dur = min(chunk_duration_sec, total_duration_sec - cursor)
        chunk_path = tmp_dir / f"gemini_chunk_{idx:04d}{suffix}"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ss",
            f"{cursor:.6f}",
            "-t",
            f"{seg_dur:.6f}",
            "-c",
            "copy",
        ]
        if suffix == ".mp3":
            cmd.extend(["-write_xing", "0"])
        cmd.append(str(chunk_path))
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0 or not chunk_path.is_file():
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
            raise LLMProviderError(f"FFmpeg audio chunking for Gemini failed: {detail}")

        actual_dur = _probe_audio_duration_best_effort(chunk_path) or seg_dur
        chunks.append((chunk_path, cursor, actual_dur))
        cursor += actual_dur if actual_dur > 0.0 else seg_dur
        idx += 1
    return chunks


def _infer_audio_mime(audio_path: Path) -> str:
    return _AUDIO_MIME_BY_SUFFIX.get(audio_path.suffix.lower(), "audio/mpeg")


def _normalize_file_resource_name(file_name: str) -> str:
    cleaned = file_name.strip().lstrip("/")
    if not cleaned:
        raise LLMProviderError("Gemini Files API response did not include a file name.")
    return cleaned


def _upload_audio_resumable(
    chunk_path: Path,
    *,
    api_key: str,
    mime_type: str,
    upload_base: str,
    api_base: str,
    model_label: str,
    timeout_sec: float,
    max_retries: int,
    poll_interval_sec: float,
    poll_timeout_sec: float,
    client: httpx.Client | None,
    sleep_fn: Callable[[float], None],
) -> tuple[str, str]:
    """Upload one audio chunk via Gemini Files API resumable protocol and wait for ACTIVE."""
    file_bytes = chunk_path.read_bytes()
    file_size = len(file_bytes)
    if file_size <= 0:
        raise LLMProviderError(f"Audio chunk is empty: {chunk_path}")

    start_headers = {
        "x-goog-api-key": api_key,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": mime_type,
        "Content-Type": "application/json",
    }
    start_resp = _post_with_retries(
        url=upload_base,
        headers=start_headers,
        json_payload={"file": {"display_name": chunk_path.name}},
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        model_label=model_label,
        client=client,
        sleep_fn=sleep_fn,
    )
    upload_url = _get_header_case_insensitive(
        getattr(start_resp, "headers", None), "X-Goog-Upload-URL"
    )
    if not upload_url:
        raise LLMProviderError("Gemini Files API start response missing X-Goog-Upload-URL header.")

    finalize_headers = {
        "Content-Length": str(file_size),
        "X-Goog-Upload-Offset": "0",
        "X-Goog-Upload-Command": "upload, finalize",
        "Content-Type": mime_type,
    }
    finalize_resp = _post_with_retries(
        url=upload_url,
        headers=finalize_headers,
        content_bytes=file_bytes,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        model_label=model_label,
        client=client,
        sleep_fn=sleep_fn,
    )
    try:
        upload_body = finalize_resp.json()
    except ValueError as exc:
        raise LLMProviderError(f"Gemini Files API returned invalid JSON metadata: {exc}") from exc

    file_info = upload_body.get("file", upload_body) if isinstance(upload_body, dict) else {}
    if not isinstance(file_info, dict):
        raise LLMProviderError("Gemini Files API response missing file metadata object.")

    file_name = _normalize_file_resource_name(str(file_info.get("name") or ""))
    file_uri = str(file_info.get("uri") or "").strip()
    state = str(file_info.get("state") or "").strip().upper()

    getter = client.get if client is not None else httpx.get
    deadline = time.monotonic() + max(1.0, poll_timeout_sec)
    while state != "ACTIVE":
        if state == "FAILED":
            raise LLMProviderError(f"Gemini Files API processing failed for '{file_name}'.")
        if time.monotonic() >= deadline:
            raise LLMProviderError(
                f"Timed out waiting for Gemini uploaded file '{file_name}' to become ACTIVE."
            )
        sleep_fn(max(0.05, poll_interval_sec))
        poll_url = f"{api_base}/{file_name}"
        try:
            poll_resp = getter(
                poll_url,
                headers={"x-goog-api-key": api_key},
                timeout=timeout_sec,
            )
            poll_resp.raise_for_status()
            poll_body = poll_resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMProviderError(
                f"Failed polling Gemini file status for '{file_name}': {exc}"
            ) from exc
        poll_info = poll_body.get("file", poll_body) if isinstance(poll_body, dict) else {}
        if isinstance(poll_info, dict):
            state = str(poll_info.get("state") or "").strip().upper()
            if not file_uri:
                file_uri = str(poll_info.get("uri") or "").strip()

    if not file_uri:
        raise LLMProviderError(f"Gemini Files API did not return a URI for '{file_name}'.")
    return file_name, file_uri


def _delete_uploaded_file_best_effort(
    file_name: str,
    *,
    api_key: str,
    api_base: str,
    timeout_sec: float,
    client: httpx.Client | None,
) -> None:
    deleter = client.delete if client is not None else httpx.delete
    url = f"{api_base}/{_normalize_file_resource_name(file_name)}"
    try:
        deleter(
            url,
            headers={"x-goog-api-key": api_key},
            timeout=min(timeout_sec, 30.0),
        )
    except Exception as exc:
        logger.debug("Best-effort Gemini file cleanup failed for %s: %s", file_name, exc)


def _build_stt_prompts(language: str | None) -> tuple[str, str]:
    cleaned_lang = " ".join((language or "").split())
    if cleaned_lang.lower() == "hinglish":
        lang_rule = (
            "Transcribe verbatim using native Romanized Hinglish code-switching: "
            "write Hindi words strictly in Latin/Roman script mixed naturally with English "
            "(never use Devanagari script)."
        )
        user_hint = "Target language: Hinglish (Roman/Latin script only, verbatim)."
    elif cleaned_lang and cleaned_lang.lower() != "auto":
        lang_rule = f"Transcribe verbatim in {cleaned_lang}."
        user_hint = f"Target language: {cleaned_lang} (verbatim)."
    else:
        lang_rule = "Auto-detect the spoken language and transcribe verbatim."
        user_hint = "Target language: Auto-detect (verbatim)."

    system_prompt = (
        "You are a verbatim audio transcription engine returning word-level timestamps.\n"
        f"{lang_rule}\n"
        "Rules:\n"
        "- Transcribe every spoken word verbatim without summarizing or omitting filler words.\n"
        "- Return chronological `words` entries with `word`, `start`, and `end` in seconds "
        "relative to the beginning of THIS audio file (0.0s).\n"
        "- Ensure `end >= start` and timestamps never go backward."
    )
    user_prompt = f"{user_hint}\nReturn strict JSON matching the requested schema."
    return system_prompt, user_prompt


def _group_words_into_segments(words: Sequence[WordToken]) -> list[TranscriptSegment]:
    if not words:
        return []
    segments: list[TranscriptSegment] = []
    current: list[WordToken] = []
    for token in words:
        if current:
            prev = current[-1]
            pause = token.start - prev.end
            ends_sentence = prev.word.rstrip("\"'”’)]}").endswith((".", "?", "!", "\u0964"))
            if pause > 0.6 or ends_sentence or len(current) >= 16:
                segments.append(
                    TranscriptSegment(
                        id=len(segments),
                        start=current[0].start,
                        end=max(tok.end for tok in current),
                        text=" ".join(tok.word for tok in current),
                        words=list(current),
                    )
                )
                current = [token]
                continue
        current.append(token)
    if current:
        segments.append(
            TranscriptSegment(
                id=len(segments),
                start=current[0].start,
                end=max(tok.end for tok in current),
                text=" ".join(tok.word for tok in current),
                words=list(current),
            )
        )
    return segments


def _transcribe_single_chunk_gemini(
    chunk_path: Path,
    *,
    api_key: str,
    model: str,
    language: str | None,
    timeout_sec: float,
    max_retries: int,
    poll_interval_sec: float,
    poll_timeout_sec: float,
    api_base: str,
    upload_base: str,
    client: httpx.Client | None,
    sleep_fn: Callable[[float], None],
) -> _GeminiTranscriptOutput:
    mime_type = _infer_audio_mime(chunk_path)
    file_name: str | None = None
    try:
        file_name, file_uri = _upload_audio_resumable(
            chunk_path,
            api_key=api_key,
            mime_type=mime_type,
            upload_base=upload_base,
            api_base=api_base,
            model_label=model,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            poll_interval_sec=poll_interval_sec,
            poll_timeout_sec=poll_timeout_sec,
            client=client,
            sleep_fn=sleep_fn,
        )
        system_prompt, user_prompt = _build_stt_prompts(language)
        schema = _build_gemini_response_schema(_GeminiTranscriptOutput)
        url = f"{api_base}/models/{model}:generateContent"
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"fileData": {"mimeType": mime_type, "fileUri": file_uri}},
                        {"text": user_prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        resp = _post_with_retries(
            url=url,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json_payload=payload,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            model_label=model,
            client=client,
            sleep_fn=sleep_fn,
        )
        try:
            body = resp.json()
        except ValueError as exc:
            raise LLMProviderError(
                f"Gemini STT returned invalid JSON envelope for '{model}': {exc}"
            ) from exc
        raw_text = _extract_rest_text(body, model)
        try:
            return _GeminiTranscriptOutput.model_validate_json(_strip_json_fences(raw_text))
        except (ValidationError, ValueError) as exc:
            raise LLMProviderError(
                f"Gemini STT response failed schema validation: {exc}"
            ) from exc
    finally:
        if file_name:
            _delete_uploaded_file_best_effort(
                file_name,
                api_key=api_key,
                api_base=api_base,
                timeout_sec=timeout_sec,
                client=client,
            )


def transcribe_audio_gemini(
    audio_path: Path | str,
    api_key: str,
    *,
    model: str = DEFAULT_GEMINI_STT_MODEL,
    language: str | None = None,
    source_id: str = "",
    timeout_sec: float = DEFAULT_GEMINI_STT_TIMEOUT_SEC,
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
    max_retries: int = DEFAULT_MAX_RETRIES,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
    poll_timeout_sec: float = DEFAULT_POLL_TIMEOUT_SEC,
    timestamp_offset_sec: float = 0.0,
    api_base: str = DEFAULT_GEMINI_API_BASE,
    upload_base: str = DEFAULT_GEMINI_UPLOAD_BASE,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> Transcript:
    """Transcribe audio verbatim with Gemini Files API resumable uploads and chunk merging."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    cleaned_key = api_key.strip() if isinstance(api_key, str) else ""
    if not cleaned_key:
        raise LLMConfigError("GEMINI_API_KEY is required when using Gemini transcription.")
    cleaned_model = _validate_gemini_model_name(model)
    if chunk_duration_sec <= 0.0:
        raise ValueError(f"chunk_duration_sec must be > 0, got {chunk_duration_sec!r}")
    if (
        isinstance(timestamp_offset_sec, bool)
        or not math.isfinite(timestamp_offset_sec)
        or timestamp_offset_sec < 0.0
    ):
        raise ValueError(
            f"timestamp_offset_sec must be finite and >= 0, got {timestamp_offset_sec!r}"
        )

    eff_api_base = api_base.rstrip("/")
    eff_upload_base = upload_base.rstrip("/")
    eff_sleep = sleep_fn if sleep_fn is not None else time.sleep
    base_offset = float(timestamp_offset_sec)
    probed_dur = _probe_audio_duration_best_effort(path)

    def _run_chunks(chunk_list: Sequence[tuple[Path, float, float]]) -> Transcript:
        all_words: list[WordToken] = []
        text_parts: list[str] = []
        detected_language = ""
        prev_start = 0.0
        max_end = 0.0

        for chunk_path, chunk_offset, chunk_dur in chunk_list:
            chunk_out = _transcribe_single_chunk_gemini(
                chunk_path,
                api_key=cleaned_key,
                model=cleaned_model,
                language=language,
                timeout_sec=timeout_sec,
                max_retries=max_retries,
                poll_interval_sec=poll_interval_sec,
                poll_timeout_sec=poll_timeout_sec,
                api_base=eff_api_base,
                upload_base=eff_upload_base,
                client=client,
                sleep_fn=eff_sleep,
            )
            if chunk_out.language.strip() and not detected_language:
                detected_language = chunk_out.language.strip()
            if chunk_out.text.strip():
                text_parts.append(" ".join(chunk_out.text.split()))

            total_offset = base_offset + chunk_offset
            max_end = max(max_end, total_offset + max(0.0, chunk_dur))

            chunk_tokens: list[WordToken] = []
            for raw_word in sorted(chunk_out.words, key=lambda w: (w.start, w.end)):
                word_str = " ".join(raw_word.word.split())
                if not word_str:
                    continue
                w_start = round(max(0.0, prev_start, total_offset + float(raw_word.start)), 6)
                w_end = round(max(w_start, total_offset + float(raw_word.end)), 6)
                chunk_tokens.append(WordToken(word=word_str, start=w_start, end=w_end))
                prev_start = w_start
                max_end = max(max_end, w_end)
            all_words.extend(chunk_tokens)

        all_words.sort(key=lambda tok: (tok.start, tok.end))
        merged_text = " ".join(text_parts).strip()
        if not merged_text and all_words:
            merged_text = " ".join(tok.word for tok in all_words)

        segments = _group_words_into_segments(all_words)
        total_dur = max(
            max_end,
            (base_offset + probed_dur) if probed_dur is not None else 0.0,
        )
        default_lang = (
            "hinglish"
            if (language or "").strip().lower() == "hinglish"
            else ((language or "").strip() or "en")
        )
        return Transcript(
            source_id=source_id,
            language=detected_language or default_lang,
            duration_sec=round(max(0.0, total_dur), 6),
            segments=segments,
            words=all_words,
            text=merged_text,
        )

    if probed_dur is not None and probed_dur > chunk_duration_sec:
        with tempfile.TemporaryDirectory(prefix="gemini_stt_chunks_") as tmp_dir:
            chunks = _split_audio_for_gemini(path, probed_dur, chunk_duration_sec, Path(tmp_dir))
            return _run_chunks(chunks)

    return _run_chunks([(path, 0.0, probed_dur or 0.0)])


__all__ = [
    "DEFAULT_CHUNK_DURATION_SEC",
    "DEFAULT_GEMINI_API_BASE",
    "DEFAULT_GEMINI_LLM_MODEL",
    "DEFAULT_GEMINI_STT_MODEL",
    "DEFAULT_GEMINI_STT_TIMEOUT_SEC",
    "DEFAULT_GEMINI_TIMEOUT_SEC",
    "DEFAULT_GEMINI_UPLOAD_BASE",
    "GeminiRestProvider",
    "transcribe_audio_gemini",
]
