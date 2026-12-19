"""Tests for src.llm base utilities, TokenBucket, GroqProvider, and provider factory."""

from __future__ import annotations

import importlib
import sys
import threading
from enum import Enum
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import MagicMock

import groq
import httpx
import pytest
from pydantic import BaseModel, Field

import src.llm
from src.config import AppSettings, LLMConfig
from src.llm import (
    GROQ_MODEL,
    GroqProvider,
    LLMConfigError,
    LLMProvider,
    LLMProviderError,
    TokenBucket,
    build_strict_json_schema,
    estimate_messages_tokens,
    estimate_tokens,
    get_llm_provider,
)


class _Tone(str, Enum):
    BOLD = "bold"
    CALM = "calm"


class _CueSchema(BaseModel):
    start_sec: float = Field(ge=0.0)
    query: str


class _SampleClipSchema(BaseModel):
    title: str
    default: str = "fallback-name-literal"
    hook: int = Field(ge=0, le=25)
    mode: Literal["single", "split"] = "single"
    tone: _Tone = _Tone.BOLD
    note: str | None = None
    optional_cue: _CueSchema | None = None
    cues: list[_CueSchema] = Field(default_factory=list)


class _SampleEnvelope(BaseModel):
    clips: list[_SampleClipSchema]


def _assert_strict_schema_tree(node: dict[str, Any], path: str = "$") -> None:
    """Recursively verify Groq strict-mode compliance on every schema node."""
    assert "$defs" not in node, f"Unexpected $defs at {path}"
    assert "definitions" not in node, f"Unexpected definitions at {path}"
    assert "$ref" not in node, f"Unexpected $ref at {path}"
    assert "title" not in node, f"Unexpected schema title at {path}"
    assert "default" not in node, f"Unexpected schema default at {path}"

    if node.get("type") == "object" or "properties" in node:
        assert node.get("type") == "object", f"Missing type='object' at {path}"
        assert node.get("additionalProperties") is False, (
            f"additionalProperties must be False at {path}"
        )
        props = node.get("properties")
        assert isinstance(props, dict), f"properties must be a dict at {path}"
        assert set(node.get("required", [])) == set(props.keys()), (
            f"required must list all properties at {path}"
        )
        for prop_name, prop_schema in props.items():
            _assert_strict_schema_tree(prop_schema, f"{path}.properties.{prop_name}")

    items = node.get("items")
    if isinstance(items, dict):
        _assert_strict_schema_tree(items, f"{path}.items")
    elif isinstance(items, list):
        for idx, sub in enumerate(items):
            if isinstance(sub, dict):
                _assert_strict_schema_tree(sub, f"{path}.items[{idx}]")

    for combiner in ("anyOf", "oneOf", "allOf"):
        variants = node.get(combiner)
        if isinstance(variants, list):
            for idx, sub in enumerate(variants):
                if isinstance(sub, dict):
                    _assert_strict_schema_tree(sub, f"{path}.{combiner}[{idx}]")


def _make_fake_rate_limit_error(
    status_code: int = 429,
    headers: dict[str, str] | None = None,
    message: str = "Rate limit exceeded",
) -> Exception:
    """Create an exception carrying status_code and optional response headers."""
    response = SimpleNamespace(status_code=status_code, headers=headers or {})
    exc = RuntimeError(message)
    exc.status_code = status_code  # type: ignore[attr-defined]
    exc.response = response  # type: ignore[attr-defined]
    return exc


def _make_completion_response(payload_json: str, total_tokens: int | None = 512) -> Any:
    """Build a minimal mock Groq chat completion response."""
    usage = SimpleNamespace(total_tokens=total_tokens) if total_tokens is not None else None
    message = SimpleNamespace(content=payload_json)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], usage=usage)


class TestBaseHelpersAndStrictSchema:
    """Verify errors, token estimation, and strict JSON schema builder."""

    def test_exception_hierarchy(self) -> None:
        assert issubclass(LLMConfigError, ValueError)
        assert issubclass(LLMProviderError, RuntimeError)

    def test_token_estimation_is_deterministic_and_conservative(self) -> None:
        assert estimate_tokens("") == 0
        assert estimate_messages_tokens([]) == 0

        text = "word " * 100  # 500 chars -> 125 at 4 chars/tok; conservative ~3.5 chars/tok -> 143
        est1 = estimate_tokens(text)
        est2 = estimate_tokens(text)
        assert est1 == est2
        assert est1 >= len(text) // 4 + 10

        msg_tokens = estimate_messages_tokens(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": text},
            ]
        )
        assert msg_tokens > est1

    def test_build_strict_json_schema_dereferences_and_preserves_field_names(self) -> None:
        schema = build_strict_json_schema(_SampleEnvelope)
        _assert_strict_schema_tree(schema)

        clip_props = schema["properties"]["clips"]["items"]["properties"]
        clip_required = schema["properties"]["clips"]["items"]["required"]
        # Fields literally named 'title' and 'default' must NOT be stripped from properties!
        assert "title" in clip_props
        assert "default" in clip_props
        assert "title" in clip_required
        assert "default" in clip_required
        assert "note" in clip_required
        assert "optional_cue" in clip_required

        # Nested optional object inside anyOf also satisfies strict rules.
        optional_cue_variants = clip_props["optional_cue"]["anyOf"]
        cue_obj_variant = next(v for v in optional_cue_variants if v.get("type") == "object")
        assert cue_obj_variant["additionalProperties"] is False
        assert set(cue_obj_variant["required"]) == {"start_sec", "query"}

        # Numeric range bounds must be stripped so Groq strict-mode never throws 400 on overshoot.
        for forbidden_range_key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            assert forbidden_range_key not in clip_props["hook"]
            assert forbidden_range_key not in cue_obj_variant["properties"]["start_sec"]

    def test_build_strict_json_schema_rejects_recursive_and_non_models(self) -> None:
        class _Node(BaseModel):
            name: str
            child: _Node | None = None

        _Node.model_rebuild()
        with pytest.raises(ValueError, match="Recursive"):
            build_strict_json_schema(_Node)

        with pytest.raises(TypeError):
            build_strict_json_schema(dict)  # type: ignore[arg-type]


class TestTokenBucket:
    """Verify sliding-window 7,500 TPM cap, pruning, sleep, reconcile, and overshoot."""

    def test_default_ceiling_never_exceeds_7500_for_8000_tpm(self) -> None:
        default_bucket = TokenBucket()
        assert default_bucket.tpm_limit == 8000
        assert default_bucket.ceiling == 7500

        high_safety_bucket = TokenBucket(tpm_limit=8000, safety_ceiling=8000)
        assert high_safety_bucket.ceiling == 7500

        smaller_tpm_bucket = TokenBucket(tpm_limit=4000)
        assert smaller_tpm_bucket.ceiling == 3750

    def test_sliding_window_sleep_and_pruning(self) -> None:
        now = [100.0]
        sleeps: list[float] = []

        def fake_time() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        bucket = TokenBucket(time_fn=fake_time, sleep_fn=fake_sleep)

        res1 = bucket.acquire(4000)
        assert res1
        assert bucket.used_tokens() == 4000

        now[0] = 110.0
        res2 = bucket.acquire(3500)
        assert res2
        assert bucket.used_tokens() == 7500

        # Next request at t=120 needs 1000 tokens -> must sleep until oldest (100.0) + 60.05.
        now[0] = 120.0
        res3 = bucket.acquire(1000)
        assert res3
        assert len(sleeps) == 1
        assert sleeps[0] == pytest.approx(40.05, abs=1e-6)
        assert now[0] == pytest.approx(160.05, abs=1e-6)
        # First entry (t=100.0) pruned; res2 (t=110.0, 3500) + res3 (t=160.05, 1000) active.
        assert bucket.used_tokens() == 4500

    def test_reconcile_replaces_pre_reservation_with_actual_usage(self) -> None:
        now = [0.0]
        sleeps: list[float] = []

        def fake_time() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        bucket = TokenBucket(time_fn=fake_time, sleep_fn=fake_sleep)

        res1 = bucket.acquire(5000)
        assert bucket.used_tokens() == 5000

        # Actual tokens were only 1200 -> 3800 tokens become available immediately.
        bucket.reconcile(res1, 1200)
        assert bucket.used_tokens() == 1200

        res2 = bucket.acquire(5000)
        assert res2
        assert sleeps == []
        assert bucket.used_tokens() == 6200

    def test_overshoot_raises_value_error_without_sleeping(self) -> None:
        sleeps: list[float] = []
        bucket = TokenBucket(time_fn=lambda: 0.0, sleep_fn=sleeps.append)

        with pytest.raises(ValueError, match="exceeds"):
            bucket.acquire(7501)
        assert sleeps == []

    def test_rolling_window_invariant_across_many_chunks(self) -> None:
        now = [0.0]
        recorded_windows: list[int] = []

        def fake_time() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            now[0] += dt

        bucket = TokenBucket(time_fn=fake_time, sleep_fn=fake_sleep)
        for _ in range(25):
            res = bucket.acquire(4800)
            recorded_windows.append(bucket.used_tokens())
            bucket.reconcile(res, 2400)
            recorded_windows.append(bucket.used_tokens())
            now[0] += 5.0

        assert all(used <= 7500 for used in recorded_windows)

    def test_thread_safety_under_concurrent_acquires(self) -> None:
        clock_lock = threading.Lock()
        now = [0.0]

        def fake_time() -> float:
            with clock_lock:
                return now[0]

        def fake_sleep(dt: float) -> None:
            with clock_lock:
                now[0] += dt

        bucket = TokenBucket(time_fn=fake_time, sleep_fn=fake_sleep)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(10):
                    res = bucket.acquire(2500)
                    assert bucket.used_tokens() <= 7500
                    bucket.reconcile(res, 1500)
            except BaseException as exc:  # pragma: no cover - asserted empty below
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []


class TestGroqProvider:
    """Verify Groq openai/gpt-oss-120b strict calls, 429 Retry-After backoff, and errors."""

    def test_implements_protocol_and_rejects_invalid_models(self) -> None:
        mock_client = MagicMock()
        provider = GroqProvider(api_key="gsk-test", client=mock_client)
        assert isinstance(provider, LLMProvider)
        assert provider.provider_name == "groq"
        assert provider.model_name == GROQ_MODEL == "openai/gpt-oss-120b"

        with pytest.raises(LLMConfigError, match="openai/gpt-oss-120b"):
            GroqProvider(api_key="gsk-test", model="other/fallback-model", client=mock_client)

        with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
            GroqProvider(api_key="   ")

    def test_generate_structured_strict_payload_and_reconciliation(self) -> None:
        expected = _SampleEnvelope(
            clips=[
                _SampleClipSchema(
                    title="Pricing Debate",
                    default="kept",
                    hook=22,
                    mode="split",
                    tone=_Tone.BOLD,
                    note=None,
                    optional_cue=_CueSchema(start_sec=12.5, query="pricing chart"),
                    cues=[_CueSchema(start_sec=12.5, query="pricing chart")],
                )
            ]
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion_response(
            expected.model_dump_json(),
            total_tokens=940,
        )
        bucket = TokenBucket(time_fn=lambda: 10.0, sleep_fn=lambda _: None)
        provider = GroqProvider(
            api_key="gsk-test",
            client=mock_client,
            rate_limiter=bucket,
        )

        result = provider.generate_structured(
            system_prompt="Score viral clips.",
            user_prompt="0:hello 1:world",
            response_model=_SampleEnvelope,
        )

        assert result == expected
        assert bucket.used_tokens() == 940

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "openai/gpt-oss-120b"
        assert call_kwargs["reasoning_effort"] == "low"
        assert "tools" not in call_kwargs
        assert "tool_choice" not in call_kwargs

        response_format = call_kwargs["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "_SampleEnvelope"
        assert response_format["json_schema"]["strict"] is True
        _assert_strict_schema_tree(response_format["json_schema"]["schema"])

    def test_http_429_honors_retry_after_and_exponential_backoff(self) -> None:
        now = [0.0]
        sleeps: list[float] = []

        def fake_time() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        bucket = TokenBucket(time_fn=fake_time, sleep_fn=fake_sleep)
        valid_payload = _SampleEnvelope(
            clips=[
                _SampleClipSchema(
                    title="Clip One",
                    hook=20,
                    cues=[_CueSchema(start_sec=1.0, query="office desk")],
                )
            ]
        ).model_dump_json()

        err_retry_after_dict = _make_fake_rate_limit_error(
            status_code=429,
            headers={"Retry-After": "2.5"},
        )
        err_real_sdk = groq.RateLimitError(
            message="Too Many Requests",
            response=httpx.Response(
                429,
                headers={"retry-after": "1.2"},
                request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
            ),
            body={"error": {"message": "rate_limit_exceeded"}},
        )
        err_no_header = _make_fake_rate_limit_error(status_code=429, headers={})

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            err_retry_after_dict,
            err_real_sdk,
            err_no_header,
            _make_completion_response(valid_payload, total_tokens=600),
        ]

        provider = GroqProvider(
            api_key="gsk-test",
            client=mock_client,
            rate_limiter=bucket,
            max_retries=3,
            base_backoff_sec=1.0,
            max_backoff_sec=30.0,
            sleep_fn=fake_sleep,
        )

        result = provider.generate_structured(
            system_prompt="Score clips.",
            user_prompt="0:test",
            response_model=_SampleEnvelope,
        )

        assert len(result.clips) == 1
        # Attempt 0: max(Retry-After=2.5, exp=1.0) -> 2.5
        # Attempt 1: max(retry-after=1.2, exp=2.0) -> 2.0
        # Attempt 2: no header, exp=4.0 -> 4.0
        assert sleeps == [pytest.approx(2.5), pytest.approx(2.0), pytest.approx(4.0)]
        assert mock_client.chat.completions.create.call_count == 4
        # Failed attempt reservations were released (reconciled to 0), leaving only 600.
        assert bucket.used_tokens() == 600

    def test_http_429_exhaustion_raises_loudly_without_fallback(self) -> None:
        sleeps: list[float] = []
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = _make_fake_rate_limit_error(
            status_code=429,
            headers={"retry-after": "1"},
        )
        provider = GroqProvider(
            api_key="gsk-test",
            client=mock_client,
            max_retries=2,
            base_backoff_sec=0.5,
            sleep_fn=sleeps.append,
        )

        with pytest.raises(LLMProviderError, match="429"):
            provider.generate_structured(
                system_prompt="Score",
                user_prompt="0:hi",
                response_model=_SampleEnvelope,
            )

        assert mock_client.chat.completions.create.call_count == 3
        assert len(sleeps) == 2

    def test_non_429_and_invalid_json_fail_loudly_without_retries(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("500 upstream down")
        provider = GroqProvider(api_key="gsk-test", client=mock_client, max_retries=3)

        with pytest.raises(LLMProviderError, match="upstream down"):
            provider.generate_structured(
                system_prompt="Score",
                user_prompt="0:hi",
                response_model=_SampleEnvelope,
            )
        assert mock_client.chat.completions.create.call_count == 1

        bad_json_client = MagicMock()
        bad_json_client.chat.completions.create.return_value = _make_completion_response(
            "{not valid json",
            total_tokens=100,
        )
        provider2 = GroqProvider(api_key="gsk-test", client=bad_json_client)
        with pytest.raises(LLMProviderError, match="Failed to parse"):
            provider2.generate_structured(
                system_prompt="Score",
                user_prompt="0:hi",
                response_model=_SampleEnvelope,
            )


class TestGetLLMProvider:
    """Verify provider factory, missing key errors, zero fallbacks, and lazy Gemini import."""

    def test_import_safety_without_google_genai_or_gemini_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setitem(sys.modules, "google.genai", None)
        monkeypatch.delitem(sys.modules, "src.llm.gemini_byok", raising=False)

        reloaded = importlib.reload(src.llm)
        assert "src.llm.gemini_byok" not in sys.modules

        settings = AppSettings(
            _env_file=None,
            groq_api_key="gsk-valid",
            gemini_api_key="",
            llm=LLMConfig(provider="groq", model="openai/gpt-oss-120b"),
        )
        provider = reloaded.get_llm_provider(settings)
        assert isinstance(provider, GroqProvider)
        assert "src.llm.gemini_byok" not in sys.modules

    def test_missing_keys_raise_llm_config_error_with_zero_fallbacks(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        # Even if GEMINI_API_KEY is present, groq provider MUST fail when GROQ_API_KEY is missing.
        groq_missing = AppSettings(
            _env_file=None,
            groq_api_key="",
            gemini_api_key="gem-present",
            llm=LLMConfig(provider="groq", model="openai/gpt-oss-120b"),
        )
        with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
            get_llm_provider(groq_missing)

        # Even if GROQ_API_KEY is present, gemini provider MUST fail when GEMINI_API_KEY is missing.
        gemini_missing = AppSettings(
            _env_file=None,
            groq_api_key="gsk-present",
            gemini_api_key="   ",
            llm=LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
        )
        with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
            get_llm_provider(gemini_missing)

        # Mapping input with missing key also raises LLMConfigError.
        with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
            get_llm_provider({"llm": {"provider": "groq"}, "groq_api_key": ""})

    def test_gemini_branch_lazily_imports_gemini_byok(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        created: dict[str, Any] = {}

        class _FakeGeminiBYOKProvider:
            def __init__(
                self,
                api_key: str,
                model: str,
                *,
                temperature: float = 0.2,
                max_completion_tokens: int = 2048,
                client: Any | None = None,
            ) -> None:
                created["api_key"] = api_key
                created["model"] = model
                created["temperature"] = temperature
                created["max_completion_tokens"] = max_completion_tokens
                created["client"] = client

            @property
            def provider_name(self) -> str:
                return "gemini"

            @property
            def model_name(self) -> str:
                return str(created["model"])

            def generate_structured(
                self,
                *,
                system_prompt: str,
                user_prompt: str,
                response_model: type[Any],
                temperature: float | None = None,
                max_completion_tokens: int | None = None,
            ) -> Any:
                raise NotImplementedError

        fake_module = SimpleNamespace(GeminiBYOKProvider=_FakeGeminiBYOKProvider)
        monkeypatch.setitem(sys.modules, "src.llm.gemini_byok", fake_module)

        settings = AppSettings(
            _env_file=None,
            groq_api_key="",
            gemini_api_key="gem-secret-123",
            llm=LLMConfig(
                provider="gemini",
                model="gemini-3.5-flash-lite",
                temperature=0.35,
                max_completion_tokens=1536,
            ),
        )
        provider = get_llm_provider(settings)
        assert isinstance(provider, LLMProvider)
        assert provider.provider_name == "gemini"
        assert provider.model_name == "gemini-3.5-flash-lite"
        assert created == {
            "api_key": "gem-secret-123",
            "model": "gemini-3.5-flash-lite",
            "temperature": 0.35,
            "max_completion_tokens": 1536,
            "client": None,
        }

    def test_mapping_config_supports_groq_and_rejects_invalid_provider(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        provider = get_llm_provider(
            {
                "llm": {"provider": "groq", "model": "openai/gpt-oss-120b"},
                "groq_api_key": "gsk-from-dict",
            }
        )
        assert isinstance(provider, GroqProvider)

        with pytest.raises(LLMConfigError):
            get_llm_provider({"llm": {"provider": "unknown-provider"}})
