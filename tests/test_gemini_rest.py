"""Mocked HTTPX integration tests for src/llm/gemini_rest.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

import src.llm.gemini_rest as gemini_rest_mod
from src.llm.base import LLMConfigError, LLMProviderError
from src.llm.gemini_rest import (
    DEFAULT_GEMINI_API_BASE,
    DEFAULT_GEMINI_LLM_MODEL,
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_GEMINI_UPLOAD_BASE,
    GeminiRestProvider,
    _build_gemini_response_schema,
    transcribe_audio_gemini,
)


class _NestedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(description="Item label.")
    note: str | None = Field(default=None, description="Optional note.")


class _SampleResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="Summary text.")
    score: int = Field(default=5, ge=0, le=10, description="Score.")
    items: list[_NestedItem] = Field(default_factory=list)


def _assert_keys_absent(node: Any, forbidden: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            assert key not in forbidden, f"Forbidden schema key {key!r} found in {node}"
            _assert_keys_absent(value, forbidden)
    elif isinstance(node, list):
        for item in node:
            _assert_keys_absent(item, forbidden)


def test_build_gemini_response_schema_cleans_openapi_constraints() -> None:
    schema = _build_gemini_response_schema(_SampleResponse)
    _assert_keys_absent(
        schema,
        {"additionalProperties", "$defs", "definitions", "$ref", "title", "default"},
    )
    items_schema = schema["properties"]["items"]["items"]
    assert items_schema["type"] == "object"
    assert items_schema["properties"]["note"]["nullable"] is True
    assert "anyOf" not in items_schema["properties"]["note"]


def test_gemini_rest_provider_requires_api_key() -> None:
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        GeminiRestProvider(api_key="")
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        GeminiRestProvider(api_key="   ")


def test_gemini_rest_provider_generate_structured_success_and_retries_429() -> None:
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []
    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers.get("x-goog-api-key") == "gem-test-key"
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1"},
                text="rate limited",
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "summary": "Solid hook",
                                            "score": 8,
                                            "items": [{"label": "opening", "note": None}],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        provider = GeminiRestProvider(
            api_key="gem-test-key",
            model=DEFAULT_GEMINI_LLM_MODEL,
            client=client,
            sleep_fn=sleeps.append,
        )
        result = provider.generate_structured(
            system_prompt="Return structured output.",
            user_prompt="Analyze clip.",
            response_model=_SampleResponse,
        )

    assert attempts == 2
    assert sleeps == [1.0]
    assert result.summary == "Solid hook"
    assert result.score == 8
    assert result.items[0].note is None

    gen_cfg = calls[0]["generationConfig"]
    assert gen_cfg["responseMimeType"] == "application/json"
    _assert_keys_absent(gen_cfg["responseSchema"], {"additionalProperties", "$defs", "$ref"})


def test_gemini_rest_provider_error_cases() -> None:
    def _http_err(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad request")

    def _invalid_json(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "not-json{["}]}}]},
        )

    def _schema_mismatch(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"wrong": 1}'}]}}]},
        )

    for handler, match_text in (
        (_http_err, "HTTP 400"),
        (_invalid_json, "failed schema validation"),
        (_schema_mismatch, "failed schema validation"),
    ):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = GeminiRestProvider(
                api_key="gem-key",
                max_retries=0,
                client=client,
                sleep_fn=lambda _s: None,
            )
            with pytest.raises(LLMProviderError, match=match_text):
                provider.generate_structured(
                    system_prompt="sys",
                    user_prompt="usr",
                    response_model=_SampleResponse,
                )


def test_transcribe_audio_gemini_resumable_poll_hinglish_and_cleanup(tmp_path: Path) -> None:
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"ID3fakeaudiobytes")

    events: list[str] = []
    poll_count = 0
    stt_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        url = str(request.url)
        if request.method == "POST" and url == DEFAULT_GEMINI_UPLOAD_BASE:
            assert request.headers.get("X-Goog-Upload-Command") == "start"
            assert request.headers.get("x-goog-api-key") == "gem-stt-key"
            events.append("upload_start")
            return httpx.Response(
                200,
                headers={"X-Goog-Upload-URL": "https://upload.example.test/session-1"},
                json={},
            )
        if request.method == "POST" and url == "https://upload.example.test/session-1":
            assert request.headers.get("X-Goog-Upload-Command") == "upload, finalize"
            assert request.content == b"ID3fakeaudiobytes"
            events.append("upload_finalize")
            return httpx.Response(
                200,
                json={
                    "file": {
                        "name": "files/abc123",
                        "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
                        "state": "PROCESSING",
                    }
                },
            )
        if request.method == "GET" and url == f"{DEFAULT_GEMINI_API_BASE}/files/abc123":
            poll_count += 1
            events.append(f"poll_{poll_count}")
            state = "ACTIVE" if poll_count >= 2 else "PROCESSING"
            return httpx.Response(
                200,
                json={
                    "name": "files/abc123",
                    "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
                    "state": state,
                },
            )
        stt_url = f"{DEFAULT_GEMINI_API_BASE}/models/{DEFAULT_GEMINI_STT_MODEL}:generateContent"
        if request.method == "POST" and url == stt_url:
            events.append("generate")
            stt_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "language": "hinglish",
                                                "text": "Yeh trick amazing hai",
                                                "words": [
                                                    {"word": "Yeh", "start": 0.0, "end": 0.3},
                                                    {"word": "trick", "start": 0.3, "end": 0.7},
                                                    {"word": "amazing", "start": 0.7, "end": 1.2},
                                                    {"word": "hai", "start": 1.2, "end": 1.5},
                                                ],
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        if request.method == "DELETE" and url == f"{DEFAULT_GEMINI_API_BASE}/files/abc123":
            events.append("delete")
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected request: {request.method} {url}")

    with (
        patch.object(gemini_rest_mod, "_probe_audio_duration_best_effort", return_value=2.0),
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
    ):
        transcript = transcribe_audio_gemini(
            audio_file,
            "gem-stt-key",
            language="Hinglish",
            source_id="src-1",
            poll_interval_sec=0.01,
            client=client,
            sleep_fn=lambda _s: None,
        )

    assert events == ["upload_start", "upload_finalize", "poll_1", "poll_2", "generate", "delete"]
    assert transcript.language == "hinglish"
    assert transcript.text == "Yeh trick amazing hai"
    assert [w.word for w in transcript.words] == ["Yeh", "trick", "amazing", "hai"]
    assert "Hinglish" in stt_payloads[0]["systemInstruction"]["parts"][0]["text"]
    assert "Roman" in stt_payloads[0]["systemInstruction"]["parts"][0]["text"]


def test_transcribe_audio_gemini_deletes_uploaded_file_on_generate_failure(tmp_path: Path) -> None:
    audio_file = tmp_path / "fail.mp3"
    audio_file.write_bytes(b"audio-bytes")
    deleted: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url == DEFAULT_GEMINI_UPLOAD_BASE:
            return httpx.Response(
                200,
                headers={"X-Goog-Upload-URL": "https://upload.example.test/fail-1"},
            )
        if request.method == "POST" and url == "https://upload.example.test/fail-1":
            return httpx.Response(
                200,
                json={"file": {"name": "files/del-me", "uri": "https://x/f", "state": "ACTIVE"}},
            )
        if request.method == "POST" and ":generateContent" in url:
            return httpx.Response(400, text="stt exploded")
        if request.method == "DELETE" and url.endswith("/files/del-me"):
            deleted.append(url)
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected request: {request.method} {url}")

    with (
        patch.object(gemini_rest_mod, "_probe_audio_duration_best_effort", return_value=5.0),
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
    ):
        with pytest.raises(LLMProviderError, match="HTTP 400"):
            transcribe_audio_gemini(
                audio_file,
                "gem-key",
                max_retries=0,
                client=client,
                sleep_fn=lambda _s: None,
            )

    assert len(deleted) == 1


def test_transcribe_audio_gemini_chunks_over_20_minutes_and_merges_offsets(tmp_path: Path) -> None:
    long_audio = tmp_path / "long.mp3"
    long_audio.write_bytes(b"long-audio")

    chunk_0 = tmp_path / "c0.mp3"
    chunk_1 = tmp_path / "c1.mp3"
    chunk_0.write_bytes(b"chunk-zero")
    chunk_1.write_bytes(b"chunk-one")

    call_idx = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        url = str(request.url)
        if request.method == "POST" and url == DEFAULT_GEMINI_UPLOAD_BASE:
            return httpx.Response(
                200,
                headers={"X-Goog-Upload-URL": f"https://upload.example.test/c-{call_idx}"},
            )
        if request.method == "POST" and url.startswith("https://upload.example.test/c-"):
            idx = call_idx
            call_idx += 1
            return httpx.Response(
                200,
                json={
                    "file": {
                        "name": f"files/c{idx}",
                        "uri": f"https://x/c{idx}",
                        "state": "ACTIVE",
                    }
                },
            )
        if request.method == "POST" and ":generateContent" in url:
            body = json.loads(request.content.decode("utf-8"))
            file_uri = body["contents"][0]["parts"][0]["fileData"]["fileUri"]
            if file_uri.endswith("/c0"):
                payload = {
                    "language": "en",
                    "text": "First chunk",
                    "words": [
                        {"word": "First", "start": 1.0, "end": 1.4},
                        {"word": "chunk", "start": 1.5, "end": 2.0},
                    ],
                }
            else:
                payload = {
                    "language": "en",
                    "text": "Second chunk",
                    "words": [
                        {"word": "Second", "start": 0.5, "end": 1.0},
                        {"word": "chunk", "start": 1.1, "end": 1.6},
                    ],
                }
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
            )
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected request: {request.method} {url}")

    with (
        patch.object(gemini_rest_mod, "_probe_audio_duration_best_effort", return_value=1500.0),
        patch.object(
            gemini_rest_mod,
            "_split_audio_for_gemini",
            return_value=[(chunk_0, 0.0, 1200.0), (chunk_1, 1200.0, 300.0)],
        ) as mock_split,
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
    ):
        transcript = transcribe_audio_gemini(
            long_audio,
            "gem-key",
            chunk_duration_sec=1200.0,
            client=client,
            sleep_fn=lambda _s: None,
        )

    mock_split.assert_called_once()
    assert transcript.text == "First chunk Second chunk"
    assert [(w.word, w.start, w.end) for w in transcript.words] == [
        ("First", 1.0, 1.4),
        ("chunk", 1.5, 2.0),
        ("Second", 1200.5, 1201.0),
        ("chunk", 1201.1, 1201.6),
    ]
    assert transcript.duration_sec == 1500.0
