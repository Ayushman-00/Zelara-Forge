"""Tests for src/clip_coach.py strict schema, context handling, and api_mode routing."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.clip_coach import (
    ClipImprovementReport,
    ClipSuggestionItem,
    generate_clip_improvements,
)
from src.config import AppSettings
from src.contracts import ClipCandidate, ViralityBreakdown, WordToken
from src.llm.base import LLMConfigError


def _sample_report() -> ClipImprovementReport:
    return ClipImprovementReport(
        overall_assessment="Strong insight, tighten the first two seconds.",
        estimated_score_lift=12,
        suggestions=[
            ClipSuggestionItem(
                category="hook",
                impact="high",
                title="Add punchy hook banner",
                suggestion="Clarify the payoff in the opening frame.",
                quick_action="apply_hook_banner",
                suggested_value="DON'T SKIP THIS TRICK",
            ),
            ClipSuggestionItem(
                category="pacing",
                impact="medium",
                title="Enable punch zoom",
                suggestion="Add visual energy on key beats.",
                quick_action="enable_punch_zoom",
                suggested_value=None,
            ),
            ClipSuggestionItem(
                category="seo",
                impact="low",
                title="Sharpen hashtags",
                suggestion="Add 3-5 topic tags for discovery.",
                quick_action="apply_hashtags",
                suggested_value="#shorts #editing #creator",
            ),
        ],
    )


def _settings(*, groq_key: str = "", gemini_key: str = "") -> AppSettings:
    return AppSettings(
        _env_file=None,
        groq_api_key=groq_key,
        gemini_api_key=gemini_key,
    )


def test_clip_coach_schema_strictness_and_bounds() -> None:
    report = _sample_report()
    assert 0 <= report.estimated_score_lift <= 20
    assert 3 <= len(report.suggestions) <= 5

    # extra="forbid"
    with pytest.raises(ValidationError):
        ClipSuggestionItem(
            category="hook",
            impact="high",
            title="Test",
            suggestion="Body",
            extra_field="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ClipImprovementReport(
            overall_assessment="ok",
            estimated_score_lift=5,
            suggestions=report.suggestions,
            unexpected=True,  # type: ignore[call-arg]
        )

    # estimated_score_lift bounds 0..20
    with pytest.raises(ValidationError):
        ClipImprovementReport(
            overall_assessment="ok",
            estimated_score_lift=-1,
            suggestions=report.suggestions,
        )
    with pytest.raises(ValidationError):
        ClipImprovementReport(
            overall_assessment="ok",
            estimated_score_lift=21,
            suggestions=report.suggestions,
        )

    # suggestions length 3..5
    with pytest.raises(ValidationError):
        ClipImprovementReport(
            overall_assessment="ok",
            estimated_score_lift=5,
            suggestions=report.suggestions[:2],
        )
    with pytest.raises(ValidationError):
        ClipImprovementReport(
            overall_assessment="ok",
            estimated_score_lift=5,
            suggestions=report.suggestions * 2,
        )

    # invalid literals rejected
    with pytest.raises(ValidationError):
        ClipSuggestionItem(
            category="invalid_cat",  # type: ignore[arg-type]
            impact="high",
            title="Bad cat",
            suggestion="Body",
        )
    with pytest.raises(ValidationError):
        ClipSuggestionItem(
            category="hook",
            impact="extreme",  # type: ignore[arg-type]
            title="Bad impact",
            suggestion="Body",
        )
    with pytest.raises(ValidationError):
        ClipSuggestionItem(
            category="hook",
            impact="high",
            title="Bad action",
            suggestion="Body",
            quick_action="delete_everything",  # type: ignore[arg-type]
        )


def test_clip_coach_supports_ai_and_manual_unscored_clips() -> None:
    captured_prompts: list[str] = []

    class _StubProvider:
        provider_name = "stub"
        model_name = "stub-model"

        def generate_structured(self, *, user_prompt: str, response_model: Any, **_kw: Any) -> Any:
            assert response_model is ClipImprovementReport
            captured_prompts.append(user_prompt)
            return _sample_report()

    ai_clip = ClipCandidate(
        clip_id="clip-ai",
        start=5.0,
        end=25.0,
        virality_score=84.0,
        breakdown=ViralityBreakdown(
            hook=22, flow=20, emotion=21, shareability=21, composite=84.0, rationale="Good hook"
        ),
        title="AI Title",
        hook_banner="WATCH THIS",
        hashtags=["#shorts"],
        words=[WordToken(word="Hello", start=5.0, end=5.4)],
        transcript_text="Hello world insight",
        is_manual=False,
    )
    manual_clip = ClipCandidate(
        clip_id="manual-001",
        start=10.0,
        end=22.0,
        virality_score=0.0,
        breakdown=None,
        title="Manual Cut",
        words=[],
        transcript_text="",
        is_manual=True,
        aspect_ratio="16:9",
    )

    provider = _StubProvider()
    res_ai = generate_clip_improvements(ai_clip, provider=provider)
    res_manual = generate_clip_improvements(manual_clip, provider=provider)

    assert len(res_ai.suggestions) == 3
    assert len(res_manual.suggestions) == 3
    assert "Virality Score: 84/99" in captured_prompts[0]
    assert "Good hook" in captured_prompts[0]
    assert "manual" in captured_prompts[1].lower()
    assert "Not scored yet" in captured_prompts[1]
    assert "16:9" in captured_prompts[1]


def test_clip_coach_api_mode_routing_and_missing_key_errors() -> None:
    clip = ClipCandidate(clip_id="c1", start=0.0, end=12.0, transcript_text="Sample text")
    report = _sample_report()

    class _StubProvider:
        provider_name = "stub"
        model_name = "stub-model"

        def generate_structured(self, **_kw: Any) -> ClipImprovementReport:
            return report

    # Explicit provider wins even when no API keys are configured.
    no_keys = _settings()
    out = generate_clip_improvements(clip, settings=no_keys, provider=_StubProvider())
    assert out == report

    # Strict missing-key loud failures
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        generate_clip_improvements(
            clip,
            settings=_settings(gemini_key="gem-only"),
            api_mode="groq",
        )
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        generate_clip_improvements(
            clip,
            settings=_settings(groq_key="groq-only"),
            api_mode="gemini",
        )
    with pytest.raises(LLMConfigError):
        generate_clip_improvements(clip, settings=no_keys, api_mode="both")

    # api_mode forwarded to resolve_llm_provider
    both_keys = _settings(groq_key="gsk-1", gemini_key="gem-1")
    with patch("src.clip_coach.resolve_llm_provider", return_value=_StubProvider()) as mock_res:
        generate_clip_improvements(clip, settings=both_keys, api_mode="groq")
        mock_res.assert_called_once_with(both_keys, api_mode="groq")
