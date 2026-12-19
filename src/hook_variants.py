"""3x A/B Hook & Title variant generator using strict structured LLM output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import AppSettings, load_settings
from src.contracts import ClipCandidate
from src.llm import LLMConfigError, LLMProvider, LLMProviderError, get_llm_provider

HOOK_STYLES: tuple[str, ...] = ("Contrarian", "Curiosity Gap", "Outcome-First")
HookStyle = Literal["Contrarian", "Curiosity Gap", "Outcome-First"]

_STYLE_CANONICAL_MAP: dict[str, str] = {style.casefold(): style for style in HOOK_STYLES}
_MAX_CONTEXT_CHARS = 1600


class HookVariantError(RuntimeError):
    """Raised when A/B hook variant generation fails validation or returns invalid output."""


class HookVariantItem(BaseModel):
    """Strict structured schema item for one A/B hook and title variant."""

    model_config = ConfigDict(extra="forbid")

    style: HookStyle = Field(
        description="Angle style: exactly one of 'Contrarian', 'Curiosity Gap', or 'Outcome-First'."
    )
    hook_banner: str = Field(
        description="3-6 punchy words for the opening vertical video hook banner."
    )
    title: str = Field(description="High-CTR short-form SEO video title.")


class HookVariantBatch(BaseModel):
    """Top-level strict JSON schema payload returning 3 distinct A/B hook variants."""

    model_config = ConfigDict(extra="forbid")

    variants: list[HookVariantItem] = Field(
        description=(
            "Exactly 3 distinct hook variants covering 'Contrarian', "
            "'Curiosity Gap', and 'Outcome-First'."
        )
    )


def _extract_clip_context(clip: ClipCandidate) -> tuple[str, str, str]:
    """Extract normalized transcript, current title, and current hook text from ``clip``."""
    raw_transcript = " ".join((clip.transcript_text or "").split())
    if not raw_transcript and clip.words:
        raw_transcript = " ".join(
            cleaned for token in clip.words if (cleaned := " ".join(token.word.split()))
        )

    title = " ".join((clip.title or "").split())
    hook = " ".join(((clip.hook_banner or clip.hook_line) or "").split())

    if len(raw_transcript) > _MAX_CONTEXT_CHARS:
        raw_transcript = raw_transcript[:_MAX_CONTEXT_CHARS].rsplit(" ", 1)[0]

    return raw_transcript, title, hook


def _build_prompts(clip: ClipCandidate) -> tuple[str, str]:
    transcript_ctx, title_ctx, hook_ctx = _extract_clip_context(clip)
    if not (transcript_ctx or title_ctx or hook_ctx):
        raise HookVariantError(
            f"Clip {clip.clip_id!r} has no transcript, title, or hook context to generate variants."
        )

    system_prompt = (
        "You are a viral short-form video packaging strategist.\n"
        "Generate 3 distinct A/B test hook_banner + SEO title variants in one JSON object.\n"
        "Required styles (return exactly one of each):\n"
        "1. 'Contrarian' — challenges common wisdom or calls out a costly mistake.\n"
        "2. 'Curiosity Gap' — opens an irresistible knowledge loop without spoiling the payoff.\n"
        "3. 'Outcome-First' — leads with the concrete result, transformation, or proof.\n"
        "Rules:\n"
        "- Each `hook_banner` MUST be 3-6 punchy, scroll-stopping words.\n"
        "- Each `title` MUST be a crisp, searchable short-form SEO title (<= 70 chars).\n"
        "- Stay strictly grounded in the clip's actual content; never fabricate facts."
    )

    lines = [
        f"Clip Duration: {clip.duration:.1f}s",
        f"Current Title: {title_ctx or 'None'}",
        f"Current Hook Banner: {hook_ctx or 'None'}",
    ]
    if clip.breakdown is not None and clip.breakdown.rationale:
        lines.append(f"Clip Angle: {' '.join(clip.breakdown.rationale.split())}")
    lines.append(f"Transcript: {transcript_ctx or 'N/A'}")
    return system_prompt, "\n".join(lines)


def _validate_and_normalize_variants(raw_output: object) -> list[dict[str, str]]:
    """Validate exactly 3 distinct canonical variants and return plain string dicts."""
    if raw_output is None:
        raise HookVariantError("Hook variant generator returned None.")

    if isinstance(raw_output, HookVariantBatch):
        batch = raw_output
    else:
        try:
            batch = HookVariantBatch.model_validate(raw_output)
        except ValidationError as exc:
            raise HookVariantError(f"Invalid structured hook variant payload: {exc}") from exc

    if len(batch.variants) != 3:
        raise HookVariantError(
            f"Expected exactly 3 hook variants, got {len(batch.variants)}."
        )

    by_style: dict[str, dict[str, str]] = {}
    for item in batch.variants:
        style_key = _STYLE_CANONICAL_MAP.get(item.style.strip().casefold())
        if style_key is None:
            raise HookVariantError(f"Unsupported hook variant style: {item.style!r}")
        if style_key in by_style:
            raise HookVariantError(f"Duplicate hook variant style returned: {style_key!r}")

        hook_banner = " ".join(item.hook_banner.split())
        title = " ".join(item.title.split())
        if not hook_banner:
            raise HookVariantError(f"Empty hook_banner returned for style {style_key!r}.")
        if not title:
            raise HookVariantError(f"Empty title returned for style {style_key!r}.")

        by_style[style_key] = {
            "style": style_key,
            "hook_banner": hook_banner,
            "title": title,
        }

    missing = [style for style in HOOK_STYLES if style not in by_style]
    if missing:
        raise HookVariantError(f"Missing required hook variant styles: {missing}")

    return [by_style[style] for style in HOOK_STYLES]


def generate_hook_variants(
    clip: ClipCandidate,
    *,
    settings: AppSettings | None = None,
    provider: LLMProvider | None = None,
) -> list[dict[str, str]]:
    """Generate 3 distinct A/B hook banner + title variants via ``get_llm_provider``."""
    system_prompt, user_prompt = _build_prompts(clip)

    cfg = settings if settings is not None else (load_settings() if provider is None else None)
    active_provider = provider if provider is not None else get_llm_provider(cfg)

    try:
        raw_output = active_provider.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=HookVariantBatch,
        )
    except (LLMConfigError, LLMProviderError, HookVariantError):
        raise
    except Exception as exc:
        raise HookVariantError(f"Hook variant generation failed: {exc}") from exc

    return _validate_and_normalize_variants(raw_output)


__all__ = [
    "HOOK_STYLES",
    "HookStyle",
    "HookVariantBatch",
    "HookVariantError",
    "HookVariantItem",
    "generate_hook_variants",
]
