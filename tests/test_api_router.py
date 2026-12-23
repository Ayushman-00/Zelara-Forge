"""Integration tests for src/api_router.py and Groq Qwen vision routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

import src.pipeline as pipeline_mod
from src.api_router import (
    API_MODES,
    normalize_api_mode,
    resolve_llm_provider,
    resolve_stt_backend,
    resolve_vision_backend,
)
from src.config import AppSettings
from src.contracts import (
    AnalyzeResult,
    ClipCandidate,
    Transcript,
    TranscriptSegment,
    ViralityBreakdown,
    WordToken,
)
from src.ingest import IngestResult
from src.llm.base import LLMConfigError
from src.llm.gemini_rest import GeminiRestProvider
from src.llm.groq_provider import GroqProvider
from src.llm.groq_vision import (
    DEFAULT_GROQ_VISION_MODEL,
    VisualShortBatch,
    call_groq_vision_sheet,
)
from src.translator import translate_clip


def _make_settings(*, groq_key: str = "", gemini_key: str = "") -> AppSettings:
    return AppSettings(
        _env_file=None,
        groq_api_key=groq_key,
        gemini_api_key=gemini_key,
    )


def test_normalize_api_mode_defaults_case_and_validation() -> None:
    assert API_MODES == ("groq", "gemini", "both")
    assert normalize_api_mode(None) == "both"
    assert normalize_api_mode("") == "both"
    assert normalize_api_mode("   ") == "both"
    assert normalize_api_mode(None, default="groq") == "groq"
    assert normalize_api_mode("GROQ") == "groq"
    assert normalize_api_mode("  Gemini ") == "gemini"
    assert normalize_api_mode("BoTh") == "both"

    with pytest.raises(ValueError, match="Unsupported api_mode"):
        normalize_api_mode("openai")
    with pytest.raises(ValueError, match="must be a string or None"):
        normalize_api_mode(123)  # type: ignore[arg-type]


def test_resolve_llm_provider_strict_groq_mode() -> None:
    with_groq = _make_settings(groq_key="gsk-test-123", gemini_key="gem-test-456")
    provider = resolve_llm_provider(with_groq, api_mode="groq")
    assert isinstance(provider, GroqProvider)
    assert provider.provider_name == "groq"

    # Strict groq MUST fail loudly even when Gemini key is configured.
    missing_groq = _make_settings(groq_key="", gemini_key="gem-test-456")
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        resolve_llm_provider(missing_groq, api_mode="groq")


def test_resolve_llm_provider_strict_gemini_mode() -> None:
    with_gemini = _make_settings(groq_key="gsk-test-123", gemini_key="gem-test-456")
    provider = resolve_llm_provider(with_gemini, api_mode="gemini")
    assert isinstance(provider, GeminiRestProvider)
    assert provider.provider_name == "gemini"

    # Strict gemini MUST fail loudly even when Groq key is configured.
    missing_gemini = _make_settings(groq_key="gsk-test-123", gemini_key="")
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        resolve_llm_provider(missing_gemini, api_mode="gemini")


def test_resolve_llm_provider_both_mode_preference_and_missing_keys() -> None:
    both_keys = _make_settings(groq_key="gsk-test-123", gemini_key="gem-test-456")
    provider = resolve_llm_provider(both_keys, api_mode="both")
    assert isinstance(provider, GeminiRestProvider)

    only_groq = _make_settings(groq_key="gsk-test-123", gemini_key="")
    provider_groq = resolve_llm_provider(only_groq, api_mode="both")
    assert isinstance(provider_groq, GroqProvider)

    neither = _make_settings(groq_key="", gemini_key="")
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY or GROQ_API_KEY"):
        resolve_llm_provider(neither, api_mode="both")


def test_resolve_stt_backend_matrix() -> None:
    settings = _make_settings(groq_key="gsk-1", gemini_key="gem-1")
    assert resolve_stt_backend(settings, api_mode="groq") == "groq"
    assert resolve_stt_backend(settings, api_mode="gemini") == "gemini"
    assert resolve_stt_backend(settings, api_mode="both") == "groq"
    assert resolve_stt_backend(settings, api_mode="both", language="Hinglish") == "groq"
    assert resolve_stt_backend(settings, api_mode="gemini", language="Hinglish") == "gemini"


def test_resolve_vision_backend_matrix() -> None:
    both = _make_settings(groq_key="gsk-1", gemini_key="gem-1")
    only_groq = _make_settings(groq_key="gsk-1", gemini_key="")
    only_gemini = _make_settings(groq_key="", gemini_key="gem-1")
    neither = _make_settings(groq_key="", gemini_key="")

    assert resolve_vision_backend(both, api_mode="groq") == "groq_qwen"
    assert resolve_vision_backend(neither, api_mode="groq") == "groq_qwen"
    assert resolve_vision_backend(both, api_mode="gemini") == "gemini"
    assert resolve_vision_backend(neither, api_mode="gemini") == "gemini"

    assert resolve_vision_backend(both, api_mode="both") == "gemini"
    assert resolve_vision_backend(only_gemini, api_mode="both") == "gemini"
    assert resolve_vision_backend(only_groq, api_mode="both") == "groq_qwen"
    assert resolve_vision_backend(neither, api_mode="both") == "offline_motion"


def test_groq_vision_sheet_contract_and_payload() -> None:
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        content = json.dumps(
            {
                "clips": [
                    {
                        "start_sec": 2.0,
                        "end_sec": 18.5,
                        "virality_score": 88,
                        "hook": 22,
                        "flow": 21,
                        "emotion": 23,
                        "shareability": 22,
                        "rationale": "Strong visual reveal.",
                        "hook_banner": "WAIT FOR IT",
                        "title": "Insane Visual Reveal",
                        "description": "Watch till the end.",
                        "hashtags": ["#shorts", "#viral", "#wow"],
                        "broll_queries": ["camera zoom"],
                    }
                ]
            }
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        batch = call_groq_vision_sheet(
            api_key="gsk-vision-key",
            image_bytes=b"\xff\xd8\xff\xe0fakejpeg",
            system_prompt="Select visual shorts.",
            user_prompt="Contact sheet for 0-60s.",
            client=client,
            sleep_fn=lambda _s: None,
        )

    assert isinstance(batch, VisualShortBatch)
    assert len(batch.clips) == 1
    assert batch.clips[0].virality_score == 88
    assert batch.clips[0].hook_banner == "WAIT FOR IT"

    assert len(captured) == 1
    payload = captured[0]
    assert payload["model"] == DEFAULT_GROQ_VISION_MODEL == "qwen/qwen3.8-27b"
    assert "reasoning_format" not in payload
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True

    user_content = payload["messages"][1]["content"]
    image_parts = [part for part in user_content if part.get("type") == "image_url"]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_hinglish_routing_in_pipeline_analyze_both_and_gemini(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.mp3"
    audio_path.write_bytes(b"fake-mp3")
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"fake-mp4")

    ingest_res = IngestResult(
        source_id="vid-hinglish",
        source_url="",
        source_path=str(video_path),
        audio_path=audio_path,
        duration_sec=30.0,
        has_audio=True,
        source_audio_kind="speech",
    )
    sample_words = [
        WordToken(word="Hello", start=0.0, end=0.5),
        WordToken(word="dosto", start=0.6, end=1.1),
        WordToken(word="kaise", start=1.2, end=1.6),
        WordToken(word="ho", start=1.7, end=2.0),
    ]
    sample_transcript = Transcript(
        source_id="vid-hinglish",
        language="hi",
        duration_sec=30.0,
        segments=[TranscriptSegment(id=0, start=0.0, end=2.0, text="Hello dosto kaise ho")],
        words=sample_words,
        text="Hello dosto kaise ho",
    )
    sample_clip = ClipCandidate(
        clip_id="clip-01",
        start=0.0,
        end=10.0,
        virality_score=82.0,
        breakdown=ViralityBreakdown(
            hook=21, flow=20, emotion=21, shareability=20, composite=82.0, rationale="Great"
        ),
        title="Hinglish Clip",
        hook_banner="SUNO BHAI",
        words=sample_words,
        transcript_text="Hello dosto kaise ho",
    )

    settings = _make_settings(groq_key="gsk-key", gemini_key="gem-key")

    # 1. api_mode="both" + language="Hinglish": Groq STT (language=None) -> Hinglish post-step
    groq_stt_kwargs: list[dict[str, Any]] = []
    translit_called = False
    curate_called = False

    def _fake_groq_stt(path: Any, key: str, **kwargs: Any) -> Transcript:
        groq_stt_kwargs.append({"path": str(path), "key": key, **kwargs})
        return sample_transcript

    def _fake_translit(transcript: Transcript, *, provider: Any) -> Transcript:
        nonlocal translit_called
        translit_called = True
        assert provider.provider_name == "gemini"
        return transcript.model_copy(update={"language": "hinglish"})

    def _fake_curate(transcript: Transcript, **kwargs: Any) -> list[ClipCandidate]:
        nonlocal curate_called
        curate_called = True
        assert transcript.language == "hinglish"
        return [sample_clip]

    with (
        patch.object(pipeline_mod, "fetch_audio_and_signals", return_value=ingest_res),
        patch.object(pipeline_mod, "transcribe_audio", side_effect=_fake_groq_stt),
        patch.object(
            pipeline_mod, "transliterate_transcript_to_hinglish", side_effect=_fake_translit
        ),
        patch.object(pipeline_mod, "curate_highlights", side_effect=_fake_curate),
    ):
        result_both = pipeline_mod.analyze(
            str(video_path),
            settings=settings,
            work_dir=tmp_path / "work_both",
            api_mode="both",
            language="Hinglish",
        )

    assert isinstance(result_both, AnalyzeResult)
    assert len(groq_stt_kwargs) == 1
    assert "language" not in groq_stt_kwargs[0]  # Whisper auto-detect (None) for Hinglish
    assert translit_called is True
    assert curate_called is True

    # 2. api_mode="gemini" + language="Hinglish": native Gemini STT w/ language="Hinglish"
    gemini_stt_calls: list[dict[str, Any]] = []

    def _fake_gemini_stt(path: Any, api_key: str, **kwargs: Any) -> Transcript:
        gemini_stt_calls.append({"path": str(path), "api_key": api_key, **kwargs})
        return sample_transcript.model_copy(update={"language": "hinglish"})

    with (
        patch.object(pipeline_mod, "fetch_audio_and_signals", return_value=ingest_res),
        patch.object(pipeline_mod, "transcribe_audio_gemini", side_effect=_fake_gemini_stt),
        patch.object(pipeline_mod, "curate_highlights", return_value=[sample_clip]),
    ):
        pipeline_mod.analyze(
            str(video_path),
            settings=settings,
            work_dir=tmp_path / "work_gem",
            api_mode="gemini",
            language="Hinglish",
        )

    assert len(gemini_stt_calls) == 1
    assert gemini_stt_calls[0]["language"] == "Hinglish"

    # 3. translator.translate_clip with api_mode="both" + Hinglish routes straight to Gemini
    with patch("src.translator.resolve_llm_provider") as mock_resolve:

        class _StubProvider:
            provider_name = "gemini"
            model_name = "gemini-3.5-flash-lite"

            def generate_structured(self, **_kw: Any) -> Any:
                from src.translator import TranslatedPhraseItem, TranslationBatchOutput

                return TranslationBatchOutput(
                    title="Dosto Suno",
                    hook_banner="YEH DEKHO BHAI",
                    phrases=[TranslatedPhraseItem(phrase_index=0, translated_text="Hello dosto")],
                )

        mock_resolve.return_value = _StubProvider()
        res = translate_clip(sample_clip, "Hinglish", config=settings, api_mode="both")
        assert res.target_language == "Hinglish"
        mock_resolve.assert_called_once()
        _, kwargs = mock_resolve.call_args
        assert kwargs["prefer_gemini_for_hinglish"] is True
