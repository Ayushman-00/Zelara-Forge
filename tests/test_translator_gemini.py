"""Tests for 10-language translation, Hinglish transliteration, and Gemini routing."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from src.config import AppSettings
from src.contracts import ClipCandidate, Transcript, TranscriptSegment, WordToken
from src.llm.base import LLMConfigError, LLMProviderError
from src.translator import (
    LANGUAGE_WHISPER_CODES,
    SUPPORTED_LANGUAGES,
    HinglishTranscriptBatch,
    TranslatedPhraseItem,
    TranslationBatchOutput,
    _language_style_guidance,
    translate_clip,
    transliterate_transcript_to_hinglish,
)


def _settings(*, groq_key: str = "", gemini_key: str = "") -> AppSettings:
    return AppSettings(
        _env_file=None,
        groq_api_key=groq_key,
        gemini_api_key=gemini_key,
    )


def _sample_clip() -> ClipCandidate:
    return ClipCandidate(
        clip_id="clip-tr",
        start=0.0,
        end=4.0,
        title="Original Title",
        hook_banner="WATCH THIS NOW",
        words=[
            WordToken(word="Hello", start=0.0, end=0.5),
            WordToken(word="friends", start=0.5, end=1.1),
            WordToken(word="today.", start=1.1, end=1.8),
        ],
        transcript_text="Hello friends today.",
    )


class _FakeLLM:
    def __init__(self, provider_name: str, *, fail_with: Exception | None = None) -> None:
        self.provider_name = provider_name
        self.model_name = f"{provider_name}-model"
        self.fail_with = fail_with
        self.calls = 0

    def generate_structured(self, *, response_model: Any, **_kw: Any) -> Any:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        if response_model is HinglishTranscriptBatch:
            return HinglishTranscriptBatch(
                phrases=[
                    TranslatedPhraseItem(phrase_index=0, translated_text="Yeh bahut acha hai"),
                    TranslatedPhraseItem(phrase_index=1, translated_text="Zaroor try karo"),
                ]
            )
        return TranslationBatchOutput(
            title=f"{self.provider_name} Title",
            hook_banner=f"{self.provider_name.upper()} HOOK",
            phrases=[TranslatedPhraseItem(phrase_index=0, translated_text="Translated phrase")],
        )


def test_supported_languages_and_whisper_codes() -> None:
    expected = (
        "English",
        "Hinglish",
        "Hindi",
        "Spanish",
        "French",
        "German",
        "Portuguese",
        "Japanese",
        "Korean",
        "Arabic",
    )
    assert SUPPORTED_LANGUAGES == expected
    assert len(SUPPORTED_LANGUAGES) == 10
    assert LANGUAGE_WHISPER_CODES["Auto"] is None
    assert LANGUAGE_WHISPER_CODES["Hinglish"] is None
    for lang in SUPPORTED_LANGUAGES:
        if lang != "Hinglish":
            code = LANGUAGE_WHISPER_CODES[lang]
            assert isinstance(code, str) and len(code) == 2


def test_language_style_guidance_for_cjk_rtl_and_hinglish() -> None:
    ja = _language_style_guidance("Japanese")
    ko = _language_style_guidance("Korean")
    ar = _language_style_guidance("Arabic")
    hi_en = _language_style_guidance("Hinglish")

    assert ja and "Kanji" in ja and "Hiragana" in ja
    assert ko and "Hangul" in ko
    assert ar and "Arabic script" in ar and "right-to-left" in ar.lower()
    assert hi_en and "Roman" in hi_en and "Devanagari" in hi_en


def test_translate_clip_api_mode_gemini_and_both_retry_and_strict_groq() -> None:
    clip = _sample_clip()
    both_keys = _settings(groq_key="gsk-1", gemini_key="gem-1")

    # 1. api_mode="gemini" routes directly to Gemini.
    gem_stub = _FakeLLM("gemini")
    with patch("src.translator.resolve_llm_provider", return_value=gem_stub) as mock_res:
        out = translate_clip(clip, "Japanese", config=both_keys, api_mode="gemini")
    assert out.title == "gemini Title"
    assert mock_res.call_args.kwargs["api_mode"] == "gemini"
    assert gem_stub.calls == 1

    # 2. api_mode="both": retries ONCE on Gemini when Groq raises LLMProviderError.
    groq_fail = _FakeLLM("groq", fail_with=LLMProviderError("groq 429"))
    gem_ok = _FakeLLM("gemini")

    def _resolve_both_then_gem(_cfg: Any, *, api_mode: str = "both", **_kw: Any) -> Any:
        return groq_fail if api_mode == "both" else gem_ok

    with patch("src.translator.resolve_llm_provider", side_effect=_resolve_both_then_gem):
        out_retry = translate_clip(clip, "Korean", config=both_keys, api_mode="both")
    assert groq_fail.calls == 1
    assert gem_ok.calls == 1
    assert out_retry.title == "gemini Title"

    # 3. Strict api_mode="groq": does NOT fall back to Gemini on LLMProviderError.
    strict_groq_fail = _FakeLLM("groq", fail_with=LLMProviderError("groq down"))
    with patch("src.translator.resolve_llm_provider", return_value=strict_groq_fail) as mock_res:
        with pytest.raises(LLMProviderError, match="groq down"):
            translate_clip(clip, "Arabic", config=both_keys, api_mode="groq")
    assert mock_res.call_count == 1
    assert strict_groq_fail.calls == 1

    # 4. Loud failure when no key is set.
    no_keys = _settings()
    with pytest.raises(LLMConfigError):
        translate_clip(clip, "Spanish", config=no_keys, api_mode="both")


def test_transliterate_transcript_to_hinglish_preserves_phrase_bounds() -> None:
    words = [
        WordToken(word="यह", start=0.2, end=0.6),
        WordToken(word="बहुत", start=0.6, end=1.0),
        WordToken(word="अच्छा", start=1.0, end=1.5),
        WordToken(word="है।", start=1.5, end=2.0),
        # Sentence break creates second phrase starting at 2.8
        WordToken(word="ज़रूर", start=2.8, end=3.3),
        WordToken(word="देखें", start=3.3, end=4.0),
    ]
    transcript = Transcript(
        source_id="vid-1",
        language="hi",
        duration_sec=4.0,
        segments=[TranscriptSegment(id=0, start=0.2, end=4.0, text="यह बहुत अच्छा है। ज़रूर देखें")],
        words=words,
        text="यह बहुत अच्छा है। ज़रूर देखें",
    )
    provider = _FakeLLM("gemini")
    result = transliterate_transcript_to_hinglish(transcript, provider=provider)

    assert result.language == "hinglish"
    assert len(result.segments) == 2
    assert result.segments[0].start == pytest.approx(0.2)
    assert result.segments[0].end == pytest.approx(2.0)
    assert result.segments[1].start == pytest.approx(2.8)
    assert result.segments[1].end == pytest.approx(4.0)
    assert result.text == "Yeh bahut acha hai Zaroor try karo"
    assert result.words[0].start == pytest.approx(0.2)
    assert result.words[-1].end == pytest.approx(4.0)
    for prev, curr in zip(result.words, result.words[1:], strict=False):
        assert curr.start >= prev.start
        assert curr.end >= curr.start
