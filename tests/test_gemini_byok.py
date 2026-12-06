"""Tests for the optional BYOK Gemini provider (dormancy, config, SDK contract, errors)."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field

from src.llm import LLMConfigError, LLMProvider, LLMProviderError, get_llm_provider
from src.llm.gemini_byok import GeminiBYOKProvider


class _DemoPayload(BaseModel):
    """Sample structured output schema for Gemini provider tests."""

    title: str
    score: int = Field(ge=0, le=100)


class _RecordingModels:
    """Fake ``client.models`` endpoint recording ``generate_content`` invocations."""

    def __init__(self, responses: list[Any] | Exception) -> None:
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._responses, Exception):
            raise self._responses
        if not self._responses:
            raise AssertionError("No fake Gemini responses remaining.")
        return self._responses.pop(0)


class _RecordingGeminiClient:
    """Fake ``genai.Client`` stub exposing ``.models.generate_content``."""

    def __init__(self, responses: list[Any] | Exception) -> None:
        self.models = _RecordingModels(responses)


def _install_fake_genai_sdk(
    monkeypatch: pytest.MonkeyPatch,
    client_instance: _RecordingGeminiClient,
) -> dict[str, Any]:
    """Register a minimal fake ``google.genai`` SDK in ``sys.modules``."""
    recorded: dict[str, Any] = {"client_inits": [], "config_inits": []}

    class _FakeGenerateContentConfig:
        def __init__(self, **kwargs: Any) -> None:
            recorded["config_inits"].append(kwargs)
            for key, value in kwargs.items():
                setattr(self, key, value)

    def _fake_client_factory(*, api_key: str) -> _RecordingGeminiClient:
        recorded["client_inits"].append(api_key)
        return client_instance

    fake_types = ModuleType("google.genai.types")
    fake_types.GenerateContentConfig = _FakeGenerateContentConfig  # type: ignore[attr-defined]

    fake_genai = ModuleType("google.genai")
    fake_genai.Client = _fake_client_factory  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    return recorded


def test_dormant_import_without_google_genai_and_unset_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing ``src.llm.gemini_byok`` succeeds with google-genai blocked and no key."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "google", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "google.genai", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "google.genai.types", None)  # type: ignore[arg-type]

    previous = sys.modules.pop("src.llm.gemini_byok", None)
    try:
        reloaded = importlib.import_module("src.llm.gemini_byok")
        assert hasattr(reloaded, "GeminiBYOKProvider")
    finally:
        if previous is not None:
            sys.modules["src.llm.gemini_byok"] = previous

    source_path = Path(__file__).resolve().parent.parent / "src" / "llm" / "gemini_byok.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("google")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("google")


def test_missing_google_genai_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling ``generate_structured`` without an injected client requires ``google-genai``."""
    monkeypatch.setitem(sys.modules, "google.genai", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "google.genai.types", None)  # type: ignore[arg-type]

    provider = GeminiBYOKProvider(api_key="test-gemini-key", model="gemini-3.5-flash-lite")
    with pytest.raises(ImportError, match="google-genai"):
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_prompt="Score this clip.",
            response_model=_DemoPayload,
        )


@pytest.mark.parametrize(
    ("api_key", "model"),
    [
        ("", "gemini-3.5-flash-lite"),
        ("   ", "gemini-3.5-flash-lite"),
        ("valid-key", ""),
        ("valid-key", "   "),
        ("valid-key", "openai/gpt-oss-120b"),
        ("valid-key", "gemini-" + "2.5-flash"),
        ("valid-key", "models/GEMINI-" + "2.5-FLASH-lite"),
    ],
)
def test_invalid_api_key_or_model_raises_value_error(api_key: str, model: str) -> None:
    """Blank keys/models and disallowed models raise ``LLMConfigError`` (``ValueError``)."""
    with pytest.raises(ValueError) as exc_info:
        GeminiBYOKProvider(api_key=api_key, model=model)
    assert isinstance(exc_info.value, LLMConfigError)


def test_invalid_generation_params_raise_value_error() -> None:
    """Out-of-range temperature, token budget, or non-BaseModel schema fail loudly."""
    with pytest.raises(ValueError):
        GeminiBYOKProvider(api_key="key", model="gemini-3.5-flash-lite", temperature=-0.1)
    with pytest.raises(ValueError):
        GeminiBYOKProvider(api_key="key", model="gemini-3.5-flash-lite", max_completion_tokens=0)

    fake_client = _RecordingGeminiClient([])
    provider = GeminiBYOKProvider(
        api_key="key",
        model="gemini-3.5-flash-lite",
        client=fake_client,
    )
    with pytest.raises(ValueError):
        provider.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=dict,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        provider.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=_DemoPayload,
            temperature=2.5,
        )
    with pytest.raises(ValueError):
        provider.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=_DemoPayload,
            max_completion_tokens=0,
        )


@pytest.mark.parametrize(
    "configured_model",
    [
        "gemini-3.5-flash-lite",
        "gemini-3-pro-preview",
        "models/gemini-2.0-flash",
        "custom-user-gemini-model",
    ],
)
def test_accepts_arbitrary_user_configured_model_verbatim(
    monkeypatch: pytest.MonkeyPatch,
    configured_model: str,
) -> None:
    """User-configured BYOK Gemini model names are stored and passed verbatim."""
    client = _RecordingGeminiClient(
        [SimpleNamespace(parsed=None, text='{"title": "Hook", "score": 88}')]
    )
    _install_fake_genai_sdk(monkeypatch, client)

    provider = GeminiBYOKProvider(api_key="user-key", model=f"  {configured_model}  ")
    assert provider.provider_name == "gemini"
    assert provider.model_name == configured_model

    result = provider.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=_DemoPayload,
    )
    assert result == _DemoPayload(title="Hook", score=88)
    assert client.models.calls[0]["model"] == configured_model


def test_generate_structured_with_mocked_sdk_json_and_parsed_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mocked ``google.genai`` SDK builds strict config and supports text + parsed responses."""
    pre_parsed = _DemoPayload(title="Parsed Directly", score=96)
    client = _RecordingGeminiClient(
        [
            SimpleNamespace(parsed=None, text='{"title": "From JSON", "score": 84}'),
            SimpleNamespace(parsed=pre_parsed, text=""),
        ]
    )
    recorded = _install_fake_genai_sdk(monkeypatch, client)

    provider = GeminiBYOKProvider(
        api_key="byok-secret-key",
        model="gemini-3.5-flash-lite",
        temperature=0.35,
        max_completion_tokens=1500,
    )

    first = provider.generate_structured(
        system_prompt="You are a highlight curator.",
        user_prompt="Analyze transcript chunk 1.",
        response_model=_DemoPayload,
    )
    second = provider.generate_structured(
        system_prompt="You are a highlight curator.",
        user_prompt="Analyze transcript chunk 2.",
        response_model=_DemoPayload,
        temperature=0.1,
        max_completion_tokens=900,
    )

    assert first == _DemoPayload(title="From JSON", score=84)
    assert second is pre_parsed

    # Client initialized lazily once with user API key.
    assert recorded["client_inits"] == ["byok-secret-key"]
    assert len(recorded["config_inits"]) == 2

    cfg1 = recorded["config_inits"][0]
    assert cfg1["system_instruction"] == "You are a highlight curator."
    assert cfg1["temperature"] == 0.35
    assert cfg1["max_output_tokens"] == 1500
    assert cfg1["response_mime_type"] == "application/json"
    assert cfg1["response_schema"] is _DemoPayload

    cfg2 = recorded["config_inits"][1]
    assert cfg2["temperature"] == 0.1
    assert cfg2["max_output_tokens"] == 900

    assert client.models.calls[0]["contents"] == "Analyze transcript chunk 1."
    assert client.models.calls[1]["contents"] == "Analyze transcript chunk 2."


def test_injected_client_works_even_when_google_genai_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Injected test client works with dict config when ``google-genai`` is absent."""
    monkeypatch.setitem(sys.modules, "google.genai", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "google.genai.types", None)  # type: ignore[arg-type]

    client = _RecordingGeminiClient(
        [SimpleNamespace(parsed=None, text='{"title": "Injected", "score": 92}')]
    )
    provider = GeminiBYOKProvider(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        client=client,
    )

    result = provider.generate_structured(
        system_prompt="System instructions",
        user_prompt="User content",
        response_model=_DemoPayload,
    )
    assert result == _DemoPayload(title="Injected", score=92)
    sent_config = client.models.calls[0]["config"]
    assert isinstance(sent_config, dict)
    assert sent_config["system_instruction"] == "System instructions"
    assert sent_config["response_mime_type"] == "application/json"
    assert sent_config["response_schema"] is _DemoPayload


def test_loud_failure_on_sdk_error_and_invalid_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider fails loudly on API, empty, or malformed responses with zero fallback."""
    failing_client = _RecordingGeminiClient(RuntimeError("429 quota exceeded"))
    _install_fake_genai_sdk(monkeypatch, failing_client)

    provider = GeminiBYOKProvider(api_key="key", model="gemini-3.5-flash-lite")
    with pytest.raises(LLMProviderError, match="429 quota exceeded") as err:
        provider.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=_DemoPayload,
        )
    assert isinstance(err.value, RuntimeError)
    assert len(failing_client.models.calls) == 1

    bad_responses = [
        None,
        SimpleNamespace(parsed=None, text=""),
        SimpleNamespace(parsed=None, text="   "),
        SimpleNamespace(parsed=None, text="{not valid json"),
        SimpleNamespace(parsed=None, text='{"title": "Missing score"}'),
    ]
    for bad in bad_responses:
        client = _RecordingGeminiClient([bad])
        bad_provider = GeminiBYOKProvider(
            api_key="key",
            model="gemini-3.5-flash-lite",
            client=client,
        )
        with pytest.raises(LLMProviderError):
            bad_provider.generate_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=_DemoPayload,
            )


def test_protocol_compliance_and_factory_integration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``GeminiBYOKProvider`` satisfies ``LLMProvider`` and integrates via ``get_llm_provider``."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "google.genai", None)  # type: ignore[arg-type]

    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        get_llm_provider(
            {
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "GROQ_API_KEY": "groq-should-not-fallback",
            }
        )

    provider = get_llm_provider(
        {
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "gemini_api_key": "test-byok-key",
            "temperature": 0.4,
            "max_completion_tokens": 1024,
        }
    )
    assert isinstance(provider, GeminiBYOKProvider)
    assert isinstance(provider, LLMProvider)
    assert provider.provider_name == "gemini"
    assert provider.model_name == "gemini-3.5-flash-lite"
