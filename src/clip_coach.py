"""On-demand AI Clip Improvements Coach producing ranked actionable edits."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.api_router import ApiMode, resolve_llm_provider
from src.config import AppSettings, load_settings
from src.contracts import ClipCandidate
from src.llm.base import LLMProvider

SuggestionCategory = Literal[
    "hook",
    "pacing",
    "retention",
    "visuals",
    "audio",
    "seo",
    "cta",
]
SuggestionImpact = Literal["high", "medium", "low"]
SuggestionQuickAction = Literal[
    "none",
    "enable_jump_cuts",
    "enable_punch_zoom",
    "enable_progress_bar",
    "enable_seamless_loop",
    "enable_micro_sfx",
    "enable_broll",
    "enable_captions",
    "apply_hook_banner",
    "apply_title",
    "apply_hashtags",
]


class ClipSuggestionItem(BaseModel):
    """Single actionable improvement suggestion for a Short clip."""

    model_config = ConfigDict(extra="forbid")

    category: SuggestionCategory
    impact: SuggestionImpact
    title: str = Field(min_length=1, description="Short imperative action label.")
    suggestion: str = Field(min_length=1, description="Concise explanation of why and how.")
    quick_action: SuggestionQuickAction = "none"
    suggested_value: str | None = Field(
        default=None,
        description=(
            "Replacement text when quick_action is apply_hook_banner, apply_title, "
            "or apply_hashtags; otherwise null."
        ),
    )


class ClipImprovementReport(BaseModel):
    """Strict structured improvement report with 3-5 prioritized suggestions."""

    model_config = ConfigDict(extra="forbid")

    overall_assessment: str = Field(min_length=1)
    estimated_score_lift: int = Field(ge=0, le=20)
    suggestions: list[ClipSuggestionItem] = Field(min_length=3, max_length=5)


def _build_coach_prompts(clip: ClipCandidate) -> tuple[str, str]:
    system_prompt = (
        "You are an expert short-form video retention coach reviewing a single vertical/social "
        "clip candidate.\n"
        "Return a concise `overall_assessment`, an integer `estimated_score_lift` (0-20), "
        "and 3 to 5 ranked `suggestions` sorted from highest to lowest impact.\n"
        "Rules:\n"
        "- Only recommend `quick_action` values from the schema enum.\n"
        "- When using `apply_hook_banner`, provide a punchy 3-6 word `suggested_value`.\n"
        "- When using `apply_title`, provide a curiosity-driven Shorts title in "
        "`suggested_value`.\n"
        "- When using `apply_hashtags`, provide 3-5 space-separated `#tags` in `suggested_value`.\n"
        "- For toggle quick actions or `none`, set `suggested_value` to null.\n"
        "- Be concrete and tailored to the clip's transcript, duration, and active settings."
    )

    transcript_text = " ".join((clip.transcript_text or "").split())
    if not transcript_text and clip.words:
        transcript_text = " ".join(tok.word for tok in clip.words if tok.word.strip())
    if not transcript_text:
        transcript_text = "(No spoken transcript — visual or manual clip.)"
    if len(transcript_text) > 2000:
        transcript_text = f"{transcript_text[:2000]}..."

    if clip.breakdown is not None:
        score_line = (
            f"Virality Score: {clip.virality_score:.0f}/99 "
            f"(hook={clip.breakdown.hook}/25, flow={clip.breakdown.flow}/25, "
            f"emotion={clip.breakdown.emotion}/25, shareability={clip.breakdown.shareability}/25)"
        )
        rationale_line = clip.breakdown.rationale or "n/a"
    else:
        score_line = "Virality Score: Not scored yet (manual/unscored clip)"
        rationale_line = "n/a"

    hashtags_line = " ".join(clip.hashtags) if clip.hashtags else "(none)"
    is_manual = bool(getattr(clip, "is_manual", False))

    user_prompt = "\n".join(
        [
            f"Clip ID: {clip.clip_id} ({'manual' if is_manual else clip.curation_mode})",
            f"Window: {clip.start:.2f}s - {clip.end:.2f}s (duration: {clip.duration:.1f}s)",
            f"Aspect Ratio: {clip.aspect_ratio}",
            score_line,
            f"Score Rationale: {rationale_line}",
            f"Title: {clip.title or '(none)'}",
            f"Hook Banner: {clip.hook_banner or clip.hook_line or '(none)'}",
            f"Hashtags: {hashtags_line}",
            (
                "Active Effects: "
                f"jump_cuts={bool(clip.keep_intervals)}, "
                f"punch_zoom={clip.punch_zoom_enabled}, "
                f"progress_bar={clip.progress_bar_enabled}, "
                f"seamless_loop={clip.seamless_loop_enabled}, "
                f"micro_sfx={clip.micro_sfx_enabled}, "
                f"color_polish={clip.color_polish_enabled}, "
                f"broll_cues={len(clip.broll_cues)}, "
                f"has_words={bool(clip.words)}"
            ),
            f"Transcript:\n{transcript_text}",
        ]
    )
    return system_prompt, user_prompt


def generate_clip_improvements(
    clip: ClipCandidate,
    *,
    settings: AppSettings | None = None,
    provider: LLMProvider | None = None,
    api_mode: ApiMode = "both",
) -> ClipImprovementReport:
    """Generate 3-5 prioritized improvement suggestions for an AI or manual clip."""
    cfg = settings if settings is not None else load_settings()
    active_provider = (
        provider if provider is not None else resolve_llm_provider(cfg, api_mode=api_mode)
    )
    system_prompt, user_prompt = _build_coach_prompts(clip)
    return active_provider.generate_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=ClipImprovementReport,
        temperature=0.3,
    )


__all__ = [
    "ClipImprovementReport",
    "ClipSuggestionItem",
    "SuggestionCategory",
    "SuggestionImpact",
    "SuggestionQuickAction",
    "generate_clip_improvements",
]
