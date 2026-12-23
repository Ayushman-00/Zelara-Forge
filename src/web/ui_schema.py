"""Declarative Studio UI schema — single source of truth for options, conflicts & recipes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.ass_builder import DEFAULT_PRESETS_DIR, list_brand_presets
from src.config import AppSettings

API_MODES: tuple[str, ...] = ("groq", "gemini", "both")

SUPPORTED_LANGUAGES: tuple[str, ...] = (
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

CLIP_LENGTH_PRESETS: tuple[dict[str, Any], ...] = (
    {"value": "all", "label": "All Options", "min_duration_sec": None, "max_duration_sec": None},
    {"value": "short", "label": "< 30s", "min_duration_sec": 5.0, "max_duration_sec": 30.0},
    {"value": "30-60", "label": "30–60s", "min_duration_sec": 30.0, "max_duration_sec": 60.0},
    {"value": "60-90", "label": "60–90s", "min_duration_sec": 60.0, "max_duration_sec": 90.0},
    {"value": "90-180", "label": "90–180s", "min_duration_sec": 90.0, "max_duration_sec": 180.0},
)

GENRE_CHOICES: tuple[str, ...] = (
    "Auto",
    "Podcast",
    "Comedy",
    "Education",
    "Gaming",
    "Tech",
    "Fitness",
    "Finance",
    "Storytelling",
    "News",
    "Music / Dance",
)


def build_ui_schema(
    settings: AppSettings,
    *,
    presets_dir: Path | None = None,
    max_parallel_jobs: int = 1,
) -> dict[str, Any]:
    """Build the declarative ``GET /api/ui-schema`` payload from live ``AppSettings``."""
    resolved_presets_dir = Path(presets_dir) if presets_dir is not None else DEFAULT_PRESETS_DIR
    available_presets = list_brand_presets(resolved_presets_dir)
    default_preset = "spotlight" if "spotlight" in available_presets else (
        available_presets[0] if available_presets else "spotlight"
    )

    has_groq_key = bool(settings.groq_api_key.strip())
    has_pixabay_key = bool(settings.pixabay_api_key.strip())
    has_gemini_key = bool(settings.gemini_api_key.strip())
    mastering_mode = settings.audio.mastering_mode
    vision_model = settings.multimodal.vision_model
    default_music_vol = round(min(0.5, max(0.0, float(settings.render.music_volume))), 2)

    capabilities: dict[str, Any] = {
        "has_groq_key": has_groq_key,
        "has_pixabay_key": has_pixabay_key,
        "has_gemini_key": has_gemini_key,
        "groq_configured": has_groq_key,
        "gemini_configured": has_gemini_key,
        "audio_mastering_mode": mastering_mode,
        "vision_model": vision_model,
        "max_parallel_jobs": max_parallel_jobs,
    }

    groups: list[dict[str, Any]] = [
        {
            "id": "essential",
            "label": "Essential",
            "hint": "Framing, captions and cut pacing",
            "collapsible": False,
        },
        {
            "id": "finishing_fx",
            "label": "Finishing FX",
            "hint": "Visual polish, zoom and overlays",
            "collapsible": True,
        },
        {
            "id": "audio",
            "label": "Audio & Music",
            "hint": "Music beds, voiceover and bleeps",
            "collapsible": True,
        },
        {
            "id": "export",
            "label": "Export Specs",
            "hint": "Resolution, fps and collection folder",
            "collapsible": True,
        },
    ]

    options: list[dict[str, Any]] = [
        # Essential
        {
            "key": "aspect_ratio",
            "group": "essential",
            "label": "Aspect Ratio",
            "hint": "Target vertical, square or widescreen canvas",
            "default": "9:16",
            "type": "enum",
            "choices": [
                {"value": "9:16", "label": "9:16"},
                {"value": "1:1", "label": "1:1"},
                {"value": "4:5", "label": "4:5"},
                {"value": "16:9", "label": "16:9"},
            ],
            "conflicts": [],
        },
        {
            "key": "layout_mode",
            "group": "essential",
            "label": "Reframe Layout",
            "hint": "Speaker crop or split framing",
            "default": "auto",
            "type": "enum",
            "choices": [
                {"value": "auto", "label": "Auto"},
                {"value": "fit_blur_bg", "label": "Fit · Blur BG"},
                {"value": "single", "label": "Single"},
                {"value": "split", "label": "Split"},
                {"value": "screenshare", "label": "PiP"},
                {"value": "retention_split", "label": "Retention"},
            ],
            "conflicts": [],
        },
        {
            "key": "jump_cuts_enabled",
            "group": "essential",
            "label": "Jump-Cuts",
            "hint": "Trim dead air pauses automatically",
            "default": bool(settings.highlight.jump_cuts_enabled),
            "type": "boolean",
            "choices": None,
            "conflicts": [
                {
                    "when": "custom_audio_mode == 'replace' && has_custom_audio",
                    "effect": "lock_false",
                    "reason": "Locked while replacing audio",
                }
            ],
        },
        {
            "key": "captions_enabled",
            "group": "essential",
            "label": "Captions",
            "hint": "Burn animated word-pop subtitles",
            "default": bool(settings.captions.enabled),
            "type": "boolean",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "preset",
            "group": "essential",
            "label": "Caption Style",
            "hint": "Typography and highlight swatch preset",
            "default": default_preset,
            "type": "enum",
            "choices": [
                {"value": name, "label": name.replace("_", " ").replace("-", " ").title()}
                for name in available_presets
            ],
            "conflicts": [
                {
                    "when": "!captions_enabled",
                    "effect": "dim",
                    "reason": "Turn on captions to preview",
                }
            ],
        },
        {
            "key": "vision_curation_mode",
            "group": "essential",
            "label": "Vision Mode",
            "hint": "How voiceless videos pick highlights",
            "default": "auto",
            "type": "enum",
            "choices": [
                {"value": "auto", "label": "Auto"},
                {"value": "offline_motion", "label": "Offline Motion"},
                {
                    "value": "gemini_vision",
                    "label": "Gemini Vision",
                    "note": "Free-tier Gemini may log prompts",
                },
            ],
            "conflicts": [
                {
                    "when": "!has_gemini_key",
                    "choice": "gemini_vision",
                    "effect": "disable_choice",
                    "reason": "Add GEMINI_API_KEY in .env",
                }
            ],
        },
        # Finishing FX (6)
        {
            "key": "broll_enabled",
            "group": "finishing_fx",
            "label": "Stock B-Roll",
            "hint": "Overlay contextual stock footage cues",
            "default": bool(settings.broll.enabled and has_pixabay_key),
            "type": "boolean",
            "choices": None,
            "conflicts": [
                {
                    "when": "!has_pixabay_key",
                    "effect": "disable",
                    "reason": "Add PIXABAY_API_KEY in .env",
                }
            ],
        },
        {
            "key": "punch_zoom_enabled",
            "group": "finishing_fx",
            "label": "Punch Zoom",
            "hint": "Subtle emphasis zoom on beats",
            "default": False,
            "type": "boolean",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "color_polish_enabled",
            "group": "finishing_fx",
            "label": "Color Polish",
            "hint": "Balanced contrast and saturation lift",
            "default": False,
            "type": "boolean",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "progress_bar_enabled",
            "group": "finishing_fx",
            "label": "Progress Bar",
            "hint": "Thin retention bar across bottom",
            "default": False,
            "type": "boolean",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "seamless_loop_enabled",
            "group": "finishing_fx",
            "label": "Seamless Loop",
            "hint": "Soft crossfade from end to start",
            "default": False,
            "type": "boolean",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "micro_sfx_enabled",
            "group": "finishing_fx",
            "label": "Micro SFX",
            "hint": "Subtle whoosh accents on cuts",
            "default": False,
            "type": "boolean",
            "choices": None,
            "conflicts": [],
        },
        # Audio & Music
        {
            "key": "audio_mode",
            "group": "audio",
            "label": "Audio Mode",
            "hint": "Keep original or layer tracks",
            "default": "original",
            "type": "enum",
            "choices": [
                {"value": "original", "label": "Original"},
                {"value": "music", "label": "+ Music"},
                {"value": "replace", "label": "Replace Audio"},
                {"value": "mix", "label": "Mix Voiceover"},
            ],
            "conflicts": [],
        },
        {
            "key": "music_file",
            "group": "audio",
            "label": "Music Track",
            "hint": "Background bed with auto-ducking",
            "default": None,
            "type": "asset",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "music_volume",
            "group": "audio",
            "label": "Music Volume",
            "hint": "Relative level under spoken voice",
            "default": default_music_vol,
            "type": "number",
            "min": 0.0,
            "max": 0.5,
            "step": 0.01,
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "custom_audio_mode",
            "group": "audio",
            "label": "Custom Audio Mode",
            "hint": "Replace track or mix voiceover",
            "default": "replace",
            "type": "enum",
            "choices": [
                {"value": "replace", "label": "Replace Audio"},
                {"value": "mix", "label": "Mix Voiceover"},
            ],
            "conflicts": [],
        },
        {
            "key": "custom_audio_volume",
            "group": "audio",
            "label": "Custom Audio Volume",
            "hint": "Gain multiplier for imported track",
            "default": 1.0,
            "type": "number",
            "min": 0.0,
            "max": 2.0,
            "step": 0.05,
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "profanity_bleep_enabled",
            "group": "audio",
            "label": "Profanity Bleep",
            "hint": "Mask flagged words automatically",
            "default": False,
            "type": "boolean",
            "choices": None,
            "conflicts": [],
        },
        # Export Specs
        {
            "key": "export_quality",
            "group": "export",
            "label": "Export Quality",
            "hint": "Output resolution and frame rate",
            "default": "1080p30",
            "type": "enum",
            "choices": [
                {"value": "1080p30", "label": "1080p30"},
                {"value": "1080p60", "label": "1080p60"},
                {"value": "4k30", "label": "4K30"},
            ],
            "conflicts": [],
        },
        {
            "key": "intro_clip",
            "group": "export",
            "label": "Intro Clip",
            "hint": "Optional branded bumper before clip",
            "default": None,
            "type": "asset",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "outro_clip",
            "group": "export",
            "label": "Outro Clip",
            "hint": "Optional branded bumper after clip",
            "default": None,
            "type": "asset",
            "choices": None,
            "conflicts": [],
        },
        {
            "key": "collection",
            "group": "export",
            "label": "Collection",
            "hint": "Output folder for rendered clips",
            "default": "default",
            "type": "collection",
            "choices": None,
            "conflicts": [],
        },
    ]

    recipes: list[dict[str, Any]] = [
        {
            "id": "podcast_clean",
            "label": "Podcast Clean",
            "hint": "Crisp cuts, clean captions, calm",
            "values": {
                "aspect_ratio": "9:16",
                "layout_mode": "auto",
                "jump_cuts_enabled": True,
                "captions_enabled": True,
                "broll_enabled": False,
                "punch_zoom_enabled": False,
                "color_polish_enabled": True,
                "progress_bar_enabled": False,
                "seamless_loop_enabled": False,
                "micro_sfx_enabled": False,
                "profanity_bleep_enabled": False,
                "export_quality": "1080p30",
            },
        },
        {
            "id": "fast_viral",
            "label": "Fast Viral",
            "hint": "Punchy zoom, SFX and retention bar",
            "values": {
                "aspect_ratio": "9:16",
                "layout_mode": "auto",
                "jump_cuts_enabled": True,
                "captions_enabled": True,
                "broll_enabled": has_pixabay_key,
                "punch_zoom_enabled": True,
                "color_polish_enabled": True,
                "progress_bar_enabled": True,
                "seamless_loop_enabled": True,
                "micro_sfx_enabled": True,
                "profanity_bleep_enabled": False,
                "export_quality": "1080p60",
            },
        },
        {
            "id": "silent_voiceover",
            "label": "Silent / Voiceover",
            "hint": "Locked timing for replaced audio",
            "values": {
                "aspect_ratio": "9:16",
                "layout_mode": "single",
                "jump_cuts_enabled": False,
                "captions_enabled": True,
                "broll_enabled": False,
                "punch_zoom_enabled": False,
                "color_polish_enabled": True,
                "progress_bar_enabled": True,
                "seamless_loop_enabled": False,
                "micro_sfx_enabled": False,
                "custom_audio_mode": "replace",
                "export_quality": "1080p30",
            },
        },
        {
            "id": "minimal",
            "label": "Minimal",
            "hint": "Clean vertical crop, no FX",
            "values": {
                "aspect_ratio": "9:16",
                "layout_mode": "single",
                "jump_cuts_enabled": False,
                "captions_enabled": False,
                "broll_enabled": False,
                "punch_zoom_enabled": False,
                "color_polish_enabled": False,
                "progress_bar_enabled": False,
                "seamless_loop_enabled": False,
                "micro_sfx_enabled": False,
                "profanity_bleep_enabled": False,
                "export_quality": "1080p30",
            },
        },
    ]

    return {
        "version": "1.0",
        "capabilities": capabilities,
        "groups": groups,
        "options": options,
        "recipes": recipes,
        "supported_languages": list(SUPPORTED_LANGUAGES),
        "api_modes": list(API_MODES),
        "clip_length_presets": [dict(preset) for preset in CLIP_LENGTH_PRESETS],
        "genres": list(GENRE_CHOICES),
    }


__all__ = [
    "API_MODES",
    "CLIP_LENGTH_PRESETS",
    "GENRE_CHOICES",
    "SUPPORTED_LANGUAGES",
    "build_ui_schema",
]
