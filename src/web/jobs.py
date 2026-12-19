"""Persistent job state, immutable domain updates, and worker queues for Zelara Forge Studio."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

import src.hw_encoder as hw_encoder_mod
import src.pipeline as pipeline_mod
import src.transcribe as transcribe_mod
from src.ass_builder import (
    DEFAULT_PRESETS_DIR,
    build_ass_document,
    build_srt_document,
    load_brand_preset,
)
from src.config import AppSettings, load_settings
from src.contracts import (
    AnalyzeResult,
    AspectRatio,
    BrandKit,
    BRollCue,
    ClipCandidate,
    CurationMode,
    CustomAudioMode,
    ExportQuality,
    HeatmapPeak,
    KeepInterval,
    LayoutRegion,
    MultimodalMode,
    RenderRequest,
    RenderResult,
    ScreensharePiPMetadata,
    SplitScreenMetadata,
    Transcript,
    ViralityBreakdown,
    VocalPeak,
    WordToken,
)
from src.cover_extractor import (
    DEFAULT_COVER_MAX_SAMPLES,
    DEFAULT_COVER_SAMPLE_FPS,
    CoverExtractionResult,
    extract_cover_frame,
)
from src.curator import compute_target_clip_count
from src.fcpxml_export import build_fcpxml_document
from src.ffmpeg_utils import clamp_crop_x, ensure_even
from src.ingest import is_remote_url
from src.jumpcut import detect_keep_intervals
from src.reframer import (
    compute_retention_split_dimensions,
    resolve_aspect_dimensions,
)
from src.timeline import TimelineMapper
from src.translator import (
    apply_translation_to_clip,
    normalize_target_language,
    revert_clip_translation,
    translate_clip,
)

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_BRAND_NAME_RE = re.compile(r"[^a-z0-9_-]+")
_VALID_LAYOUT_MODES = frozenset({"auto", "single", "split", "screenshare", "retention_split"})
_VALID_ASPECT_RATIOS = frozenset({"9:16", "1:1", "4:5"})
_VALID_EXPORT_QUALITIES = frozenset({"1080p30", "1080p60", "4k30"})
_VALID_RENDER_STATUSES = frozenset({"idle", "queued", "rendering", "rendered", "failed"})
_VALID_UPLOAD_STATUSES = frozenset({"idle", "uploading", "uploaded", "failed"})
_VALID_CUSTOM_AUDIO_MODES = frozenset({"replace", "mix"})
_VALID_MULTIMODAL_MODES = frozenset({"auto", "always", "off"})
_VALID_CURATION_MODES = frozenset(
    {"speech", "multimodal_vision", "visual_motion", "imported_audio"}
)
ALLOWED_MUSIC_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".ogg"})
ALLOWED_IMPORTED_AUDIO_EXTENSIONS = transcribe_mod.SUPPORTED_IMPORTED_AUDIO_EXTENSIONS
ALLOWED_BACKGROUND_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v"})
ALLOWED_COOKIE_BROWSERS = frozenset(
    {"chrome", "edge", "firefox", "brave", "safari", "opera", "chromium", "vivaldi"}
)
_MAX_CLIP_MUSIC_VOLUME = 0.5
_MAX_CUSTOM_AUDIO_VOLUME = 2.0
_MIN_SILENCE_GAP_SEC = 0.001
_MIN_KEEP_INTERVAL_SEC = 1e-9
_DEFAULT_JUMP_CUT_MIN_SILENCE_SEC = 0.50
_DEFAULT_JUMP_CUT_PADDING_SEC = 0.12


class JobNotFoundError(KeyError):
    """Raised when a requested job ID does not exist in memory or on disk."""


class ClipNotFoundError(KeyError):
    """Raised when a requested clip ID does not exist inside a job."""


class JobValidationError(ValueError):
    """Raised when a job or clip operation violates input or state constraints."""


class NoRenderedClipsError(JobValidationError):
    """Raised when batch export is requested for a job without selected rendered clips."""


def resolve_max_parallel_jobs(settings: AppSettings | None = None) -> int:
    """Resolve simultaneous batch render workers from ``render.max_parallel_jobs``."""
    cfg = settings if settings is not None else load_settings()
    raw = cfg.render.max_parallel_jobs
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        selection = hw_encoder_mod.probe_h264_encoder(
            render_config=cfg.render,
            settings=cfg,
        )
        return 2 if selection.is_hardware else 1
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise JobValidationError(
            f"render.max_parallel_jobs must be 'auto' or an integer >= 1, got {raw!r}"
        )
    return max(1, min(3, int(raw)))


def normalize_max_clips(raw: Any) -> int | None:
    """Validate optional ``max_clips`` override (``None`` / ``'auto'`` or int >= 1)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise JobValidationError("max_clips must be a positive integer or null.")
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if not cleaned or cleaned == "auto":
            return None
        try:
            parsed = int(cleaned)
        except ValueError as exc:
            raise JobValidationError(
                f"max_clips must be a positive integer or 'auto', got {raw!r}"
            ) from exc
        if parsed <= 0:
            raise JobValidationError(f"max_clips must be >= 1, got {parsed}")
        return parsed
    if isinstance(raw, int):
        if raw <= 0:
            raise JobValidationError(f"max_clips must be >= 1, got {raw}")
        return raw
    raise JobValidationError(f"max_clips must be a positive integer or null, got {raw!r}")


def _normalize_optional_float_bound(
    raw: Any,
    *,
    field_name: str,
    allow_zero: bool,
) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise JobValidationError(f"{field_name} must be a finite number or null.")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        raw_val: Any = cleaned
    else:
        raw_val = raw
    try:
        val = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise JobValidationError(f"{field_name} must be a valid number, got {raw!r}") from exc
    if not math.isfinite(val):
        raise JobValidationError(f"{field_name} must be finite, got {raw!r}")
    if allow_zero and val < 0.0:
        raise JobValidationError(f"{field_name} must be >= 0, got {val}")
    if not allow_zero and val <= 0.0:
        raise JobValidationError(f"{field_name} must be > 0, got {val}")
    return val


def normalize_analyze_window(
    start_raw: Any,
    end_raw: Any,
) -> tuple[float | None, float | None]:
    """Validate optional ``analyze_start_sec`` and ``analyze_end_sec`` bounds."""
    start_val = _normalize_optional_float_bound(
        start_raw, field_name="analyze_start_sec", allow_zero=True
    )
    end_val = _normalize_optional_float_bound(
        end_raw, field_name="analyze_end_sec", allow_zero=False
    )
    if start_val is not None and end_val is not None and end_val <= start_val:
        raise JobValidationError(
            f"analyze_end_sec ({end_val}) must be greater than analyze_start_sec ({start_val})."
        )
    return start_val, end_val


def normalize_custom_vocabulary(raw: Any) -> list[str]:
    """Normalize optional ``custom_vocabulary`` comma string or string sequence."""
    if raw is None:
        return []
    items: list[str] = []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        parsed_json: Any = None
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed_json = json.loads(stripped)
            except json.JSONDecodeError:
                parsed_json = None
        if isinstance(parsed_json, list):
            return normalize_custom_vocabulary(parsed_json)
        for part in re.split(r"[,\n]+", stripped):
            cleaned = " ".join(part.split())
            if cleaned:
                items.append(cleaned)
    elif isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, str):
                raise JobValidationError("custom_vocabulary entries must be strings.")
            for part in re.split(r"[,\n]+", entry):
                cleaned = " ".join(part.split())
                if cleaned:
                    items.append(cleaned)
    else:
        raise JobValidationError(
            "custom_vocabulary must be a list of strings or comma-separated string."
        )

    deduped: list[str] = []
    seen: set[str] = set()
    for term in items:
        if term not in seen:
            seen.add(term)
            deduped.append(term)
    return deduped


def _normalize_hook_variants(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, (list, tuple)):
        return []
    variants: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        style = str(item.get("style") or "").strip()
        hook_banner = str(item.get("hook_banner") or "").strip()
        title = str(item.get("title") or "").strip()
        if style or hook_banner or title:
            variants.append(
                {
                    "style": style,
                    "hook_banner": hook_banner,
                    "title": title,
                }
            )
    return variants


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sanitize_id(raw: str, default: str = "item") -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw).strip("._-")
    return cleaned[:80] or default


def sanitize_filename(filename: str | None, default: str = "upload.mp4") -> str:
    """Sanitize an uploaded filename to a safe basename without path traversal."""
    raw = Path(filename or "").name.strip()
    if not raw:
        return default
    stem = _SAFE_ID_RE.sub("_", Path(raw).stem).strip("._-") or "upload"
    suffix = re.sub(r"[^A-Za-z0-9.]+", "", Path(raw).suffix)[:16]
    if suffix and not suffix.startswith("."):
        suffix = f".{suffix}"
    return f"{stem[:80]}{suffix or '.mp4'}"


def sanitize_brand_kit_name(name: str) -> str:
    """Validate and sanitize a BrandKit preset name against path traversal."""
    raw = str(name or "").strip()
    if not raw or "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw:
        raise JobValidationError("Invalid brand kit name.")
    cleaned = _SAFE_BRAND_NAME_RE.sub("_", raw.lower()).strip("_-")
    if not cleaned:
        raise JobValidationError("Brand kit name must contain alphanumeric characters.")
    return cleaned[:64]


def _is_safe_job_id(job_id: str) -> bool:
    return bool(job_id) and "/" not in job_id and "\\" not in job_id and ".." not in job_id


def normalize_cookies_from_browser(raw: Any) -> str | None:
    """Validate and normalize optional ``cookies_from_browser`` browser selector."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise JobValidationError("cookies_from_browser must be a string or null.")
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "none":
        return None
    if cleaned not in ALLOWED_COOKIE_BROWSERS:
        allowed = ", ".join(sorted(ALLOWED_COOKIE_BROWSERS))
        raise JobValidationError(
            f"Unsupported cookies_from_browser {raw!r}; expected one of: {allowed}."
        )
    return cleaned


def sanitize_music_upload_filename(filename: str | None) -> str:
    """Sanitize an uploaded music filename strictly to a safe basename."""
    raw_input = str(filename or "")
    if "\x00" in raw_input or "%00" in raw_input:
        raise JobValidationError("Music filename contains null bytes.")
    base = raw_input.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not base or base in {".", ".."}:
        raise JobValidationError("Music filename is required.")
    if base.startswith(".") and "." not in base[1:]:
        raise JobValidationError("Music filename must have a valid file stem and extension.")
    suffix = Path(base).suffix.lower()
    if suffix not in ALLOWED_MUSIC_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_MUSIC_EXTENSIONS))
        raise JobValidationError(
            f"Unsupported music file extension {suffix!r}; allowed: {allowed}."
        )
    stem = _SAFE_ID_RE.sub("_", Path(base).stem).strip("._-")
    if not stem:
        raise JobValidationError("Music filename must contain alphanumeric characters.")
    return f"{stem[:80]}{suffix}"


def validate_music_filename(raw: Any, *, music_dir: Path) -> str | None:
    """Validate a per-clip ``music_file`` value against path traversal and extension allowlist."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise JobValidationError("music_file must be a string or null.")
    cleaned = raw.strip()
    if not cleaned:
        return None
    if (
        "\x00" in cleaned
        or "%00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
    ):
        raise JobValidationError("Invalid music_file path.")
    if Path(cleaned).name != cleaned or cleaned in {".", ".."}:
        raise JobValidationError("Invalid music_file filename.")
    if cleaned.startswith(".") and "." not in cleaned[1:]:
        raise JobValidationError("Invalid music_file filename.")
    suffix = Path(cleaned).suffix.lower()
    if suffix not in ALLOWED_MUSIC_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_MUSIC_EXTENSIONS))
        raise JobValidationError(
            f"Unsupported music_file extension {suffix!r}; allowed: {allowed}."
        )
    music_root = music_dir.resolve()
    resolved = (music_root / cleaned).resolve()
    if resolved.parent != music_root or resolved == music_root:
        raise JobValidationError("music_file must stay inside the configured music directory.")
    return cleaned


def _sanitize_library_upload_filename(
    filename: str | None,
    *,
    allowed_extensions: frozenset[str],
    kind_label: str,
) -> str:
    raw_input = str(filename or "")
    if "\x00" in raw_input or "%00" in raw_input:
        raise JobValidationError(f"{kind_label} filename contains null bytes.")
    base = raw_input.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not base or base in {".", ".."}:
        raise JobValidationError(f"{kind_label} filename is required.")
    if base.startswith(".") and "." not in base[1:]:
        raise JobValidationError(
            f"{kind_label} filename must have a valid file stem and extension."
        )
    suffix = Path(base).suffix.lower()
    if suffix not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise JobValidationError(
            f"Unsupported {kind_label.lower()} file extension {suffix!r}; allowed: {allowed}."
        )
    stem = _SAFE_ID_RE.sub("_", Path(base).stem).strip("._-")
    if not stem:
        raise JobValidationError(f"{kind_label} filename must contain alphanumeric characters.")
    return f"{stem[:80]}{suffix}"


def _validate_library_filename(
    raw: Any,
    *,
    root_dir: Path,
    allowed_extensions: frozenset[str],
    field_name: str,
) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise JobValidationError(f"{field_name} must be a string or null.")
    cleaned = raw.strip()
    if not cleaned:
        return None
    if (
        "\x00" in cleaned
        or "%00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
    ):
        raise JobValidationError(f"Invalid {field_name} path.")
    if Path(cleaned).name != cleaned or cleaned in {".", ".."}:
        raise JobValidationError(f"Invalid {field_name} filename.")
    if cleaned.startswith(".") and "." not in cleaned[1:]:
        raise JobValidationError(f"Invalid {field_name} filename.")
    suffix = Path(cleaned).suffix.lower()
    if suffix not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise JobValidationError(
            f"Unsupported {field_name} extension {suffix!r}; allowed: {allowed}."
        )
    root_resolved = root_dir.resolve()
    resolved = (root_resolved / cleaned).resolve()
    if resolved.parent != root_resolved or resolved == root_resolved:
        raise JobValidationError(f"{field_name} must stay inside its configured directory.")
    return cleaned


def sanitize_background_upload_filename(filename: str | None) -> str:
    """Sanitize an uploaded retention background video filename strictly to a safe basename."""
    return _sanitize_library_upload_filename(
        filename,
        allowed_extensions=ALLOWED_BACKGROUND_EXTENSIONS,
        kind_label="Background",
    )


def validate_background_filename(raw: Any, *, backgrounds_dir: Path) -> str | None:
    """Validate ``retention_background`` against path traversal and video extension allowlist."""
    return _validate_library_filename(
        raw,
        root_dir=backgrounds_dir,
        allowed_extensions=ALLOWED_BACKGROUND_EXTENSIONS,
        field_name="retention_background",
    )


def sanitize_imported_audio_filename(filename: str | None) -> str:
    """Sanitize an uploaded clip/job imported audio filename strictly to a safe basename."""
    return _sanitize_library_upload_filename(
        filename,
        allowed_extensions=ALLOWED_IMPORTED_AUDIO_EXTENSIONS,
        kind_label="Imported audio",
    )


def normalize_custom_audio_mode(
    raw: Any,
    *,
    default: CustomAudioMode = "replace",
) -> CustomAudioMode:
    """Validate and normalize ``custom_audio_mode`` (``'replace'`` or ``'mix'``)."""
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise JobValidationError("custom_audio_mode must be 'replace' or 'mix'.")
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned not in _VALID_CUSTOM_AUDIO_MODES:
        raise JobValidationError(
            f"Invalid custom_audio_mode {raw!r}; expected 'replace' or 'mix'."
        )
    return cleaned  # type: ignore[return-value]


def normalize_custom_audio_volume(
    raw: Any,
    *,
    default: float = 1.0,
) -> float:
    """Validate and normalize ``custom_audio_volume`` inside ``[0.0, 2.0]``."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise JobValidationError("custom_audio_volume must be a number between 0.0 and 2.0.")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return default
        raw_val: Any = cleaned
    else:
        raw_val = raw
    try:
        vol = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise JobValidationError(
            "custom_audio_volume must be a number between 0.0 and 2.0."
        ) from exc
    if not math.isfinite(vol) or vol < 0.0 or vol > _MAX_CUSTOM_AUDIO_VOLUME:
        raise JobValidationError("custom_audio_volume must be between 0.0 and 2.0.")
    return vol


def normalize_multimodal_mode(raw: Any) -> MultimodalMode | None:
    """Validate optional ``multimodal_mode`` (``'auto'``, ``'always'``, or ``'off'``)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise JobValidationError("multimodal_mode must be 'auto', 'always', 'off', or null.")
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if cleaned not in _VALID_MULTIMODAL_MODES:
        allowed = ", ".join(sorted(_VALID_MULTIMODAL_MODES))
        raise JobValidationError(
            f"Unsupported multimodal_mode {raw!r}; expected one of: {allowed}."
        )
    return cleaned  # type: ignore[return-value]


def _is_safe_disk_library_filename(raw: Any, allowed_extensions: frozenset[str]) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if (
        cleaned
        and "\x00" not in cleaned
        and "/" not in cleaned
        and "\\" not in cleaned
        and ".." not in cleaned
        and Path(cleaned).name == cleaned
        and Path(cleaned).suffix.lower() in allowed_extensions
    ):
        return cleaned
    return None


class ClipRenderResultInfo(BaseModel):
    """Canonical serialized render metadata attached to a rendered clip."""

    model_config = ConfigDict(frozen=True)

    output_path: str
    duration_sec: float = Field(default=0.0, ge=0.0)
    encoder_used: str = ""
    file_size_bytes: int = Field(default=0, ge=0)
    video_url: str = ""
    cover_image_path: str | None = None


class ClipUIState(BaseModel):
    """Mutable-via-copy UI, rendering, and publishing state for one clip."""

    model_config = ConfigDict(frozen=True)

    selected: bool = False
    preset: str = "spotlight"
    layout_mode: Literal["auto", "single", "split", "screenshare", "retention_split"] = "auto"
    aspect_ratio: AspectRatio = "9:16"
    retention_background: str | None = None
    jump_cuts_enabled: bool = True
    broll_enabled: bool = True
    captions_enabled: bool = True
    punch_zoom_enabled: bool = False
    profanity_bleep_enabled: bool = False
    micro_sfx_enabled: bool = False
    color_polish_enabled: bool = False
    progress_bar_enabled: bool = False
    seamless_loop_enabled: bool = False
    export_quality: ExportQuality = "1080p30"
    hook_variants: list[dict[str, str]] = Field(default_factory=list)
    translated_language: str | None = None
    cover_image_path: str | None = None
    music_file: str | None = None
    music_volume: float = Field(default=0.22, ge=0.0, le=_MAX_CLIP_MUSIC_VOLUME)
    custom_audio_path: str | None = None
    custom_audio_name: str | None = None
    custom_audio_mode: CustomAudioMode = "replace"
    custom_audio_volume: float = Field(default=1.0, ge=0.0, le=_MAX_CUSTOM_AUDIO_VOLUME)
    custom_audio_duration_sec: float | None = Field(default=None, ge=0.0)
    curation_mode: CurationMode = "speech"
    needs_rerender: bool = False
    render_status: Literal["idle", "queued", "rendering", "rendered", "failed"] = "idle"
    render_progress: int = Field(default=0, ge=0, le=100)
    render_error: str | None = None
    render_result: ClipRenderResultInfo | None = None
    upload_status: Literal["idle", "uploading", "uploaded", "failed"] = "idle"
    upload_result: dict[str, Any] | None = None


def _resolve_effective_keeps(
    clip: ClipCandidate,
    words: Sequence[WordToken],
    *,
    min_silence_sec: float,
    breath_buffer_sec: float,
) -> list[KeepInterval]:
    """Resolve sorted, clamped source-time keep intervals for one clip."""
    if clip.end <= clip.start:
        return []

    if clip.keep_intervals:
        clamped: list[tuple[float, float]] = []
        for interval in clip.keep_intervals:
            seg_start = max(clip.start, float(interval.start))
            seg_end = min(clip.end, float(interval.end))
            if seg_end - seg_start > _MIN_KEEP_INTERVAL_SEC:
                clamped.append((seg_start, seg_end))
        if clamped:
            clamped.sort()
            merged: list[tuple[float, float]] = []
            for seg_start, seg_end in clamped:
                if not merged or seg_start > merged[-1][1] + _MIN_KEEP_INTERVAL_SEC:
                    merged.append((seg_start, seg_end))
                else:
                    prev_start, prev_end = merged[-1]
                    merged[-1] = (prev_start, max(prev_end, seg_end))
            resolved = [
                KeepInterval(start=round(s, 9), end=round(e, 9))
                for s, e in merged
                if round(e, 9) > round(s, 9)
            ]
            if resolved:
                return resolved

    if words:
        detected = detect_keep_intervals(
            words,
            clip_start=clip.start,
            clip_end=clip.end,
            min_silence_sec=min_silence_sec,
            breath_buffer_sec=breath_buffer_sec,
        )
        if detected:
            return detected

    return [KeepInterval(start=clip.start, end=clip.end)]


def _derive_silence_gaps(
    clip_start: float,
    clip_end: float,
    effective_keeps: Sequence[KeepInterval],
    *,
    min_gap_sec: float = _MIN_SILENCE_GAP_SEC,
) -> list[dict[str, float]]:
    """Return complement silence gaps (> min_gap_sec) inside [clip_start, clip_end]."""
    if clip_end <= clip_start:
        return []
    if not effective_keeps:
        if clip_end - clip_start > min_gap_sec:
            return [{"start": float(clip_start), "end": float(clip_end)}]
        return []

    gaps: list[dict[str, float]] = []
    first_start = float(effective_keeps[0].start)
    if first_start - clip_start > min_gap_sec:
        gaps.append({"start": float(clip_start), "end": first_start})

    for prev, curr in zip(effective_keeps, effective_keeps[1:], strict=False):
        prev_end = float(prev.end)
        curr_start = float(curr.start)
        if curr_start - prev_end > min_gap_sec:
            gaps.append({"start": prev_end, "end": curr_start})

    last_end = float(effective_keeps[-1].end)
    if clip_end - last_end > min_gap_sec:
        gaps.append({"start": last_end, "end": float(clip_end)})
    return gaps


class JobRecord(BaseModel):
    """Immutable snapshot of a pipeline job persisted under ``<logs>/jobs/<job_id>.json``."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    status: Literal["queued", "running", "ready", "failed"] = "queued"
    stage: str = "ingest"
    progress: int = Field(default=0, ge=0, le=100)
    message: str = ""
    error: str | None = None
    source_url: str = ""
    source_path: str = ""
    audio_path: str = ""
    title: str = ""
    duration_sec: float = Field(default=0.0, ge=0.0)
    custom_prompt: str | None = None
    cookies_from_browser: str | None = None
    max_clips: int | None = None
    analyze_start_sec: float | None = None
    analyze_end_sec: float | None = None
    analyzed_duration_sec: float | None = None
    custom_vocabulary: list[str] = Field(default_factory=list)
    has_voice: bool = True
    curation_mode: CurationMode = "speech"
    imported_audio_path: str | None = None
    imported_audio_duration_sec: float | None = Field(default=None, ge=0.0)
    created_at: str = Field(default_factory=_utc_now_iso)
    transcript: Transcript = Field(default_factory=Transcript)
    heatmap_peaks: list[HeatmapPeak] = Field(default_factory=list)
    vocal_peaks: list[VocalPeak] = Field(default_factory=list)
    candidates: list[ClipCandidate] = Field(default_factory=list)
    clip_states: dict[str, ClipUIState] = Field(default_factory=dict)
    max_parallel_jobs: int = Field(default=1, ge=1, exclude=True)
    jump_cut_min_silence_sec: float = Field(
        default=_DEFAULT_JUMP_CUT_MIN_SILENCE_SEC,
        gt=0.0,
        exclude=True,
    )
    jump_cut_padding_sec: float = Field(
        default=_DEFAULT_JUMP_CUT_PADDING_SEC,
        ge=0.0,
        exclude=True,
    )
    default_music_volume: float = Field(
        default=0.22,
        ge=0.0,
        le=_MAX_CLIP_MUSIC_VOLUME,
        exclude=True,
    )

    def sorted_candidates(self) -> list[ClipCandidate]:
        """Return candidates sorted descending by virality_score, then start/end."""
        return sorted(
            self.candidates,
            key=lambda c: (-c.virality_score, c.start, c.end),
        )

    def render_counts(self) -> tuple[int, int, int]:
        """Return ``(active_parallel_renders, queued_renders, rendered_count)``."""
        active = 0
        queued = 0
        rendered = 0
        for cand in self.candidates:
            st = self.clip_states.get(cand.clip_id, ClipUIState()).render_status
            if st == "rendering":
                active += 1
            elif st == "queued":
                queued += 1
            elif st == "rendered":
                rendered += 1
        return active, queued, rendered

    def to_analyze_result(self) -> AnalyzeResult:
        """Convert this job into an immutable ``AnalyzeResult`` for ``render_selected``."""
        return AnalyzeResult(
            job_id=self.job_id,
            source_url=self.source_url,
            source_path=self.source_path,
            audio_path=self.audio_path,
            title=self.title,
            duration_sec=self.duration_sec,
            analyze_start_sec=self.analyze_start_sec,
            analyze_end_sec=self.analyze_end_sec,
            analyzed_duration_sec=self.analyzed_duration_sec,
            transcript=self.transcript,
            heatmap_peaks=self.heatmap_peaks,
            vocal_peaks=self.vocal_peaks,
            candidates=self.candidates,
            has_voice=self.has_voice,
            curation_mode=self.curation_mode,
            imported_audio_path=self.imported_audio_path,
            imported_audio_duration_sec=self.imported_audio_duration_sec,
        )

    def clip_to_dict(
        self,
        clip: ClipCandidate,
        *,
        min_silence_sec: float | None = None,
        breath_buffer_sec: float | None = None,
    ) -> dict[str, Any]:
        """Serialize one ``ClipCandidate`` + its UI state into the canonical Clip JSON shape."""
        has_explicit_state = clip.clip_id in self.clip_states
        state = self.clip_states.get(
            clip.clip_id,
            ClipUIState(
                music_volume=self.default_music_volume,
                aspect_ratio=clip.aspect_ratio,
                retention_background=clip.retention_background,
                punch_zoom_enabled=clip.punch_zoom_enabled,
                profanity_bleep_enabled=clip.profanity_bleep_enabled,
                micro_sfx_enabled=clip.micro_sfx_enabled,
                color_polish_enabled=clip.color_polish_enabled,
                progress_bar_enabled=clip.progress_bar_enabled,
                seamless_loop_enabled=clip.seamless_loop_enabled,
                export_quality=clip.export_quality,
                custom_audio_path=clip.custom_audio_path,
                custom_audio_name=clip.custom_audio_name,
                custom_audio_mode=clip.custom_audio_mode,
                custom_audio_volume=clip.custom_audio_volume,
                curation_mode=clip.curation_mode,
            ),
        )
        resolved_audio_path = (
            state.custom_audio_path if has_explicit_state else clip.custom_audio_path
        )
        resolved_audio_name = (
            state.custom_audio_name if has_explicit_state else clip.custom_audio_name
        )
        if resolved_audio_path and not resolved_audio_name:
            resolved_audio_name = Path(resolved_audio_path).name or None
        resolved_audio_mode = state.custom_audio_mode
        resolved_audio_volume = state.custom_audio_volume
        resolved_audio_duration = state.custom_audio_duration_sec
        resolved_curation_mode = (
            state.curation_mode
            if (has_explicit_state and state.curation_mode != "speech")
            else (clip.curation_mode if clip.curation_mode != "speech" else self.curation_mode)
        )

        words = list(clip.words)
        if (
            not words
            and not resolved_audio_path
            and clip.start_word_idx is not None
            and clip.end_word_idx is not None
            and 0 <= clip.start_word_idx <= clip.end_word_idx < len(self.transcript.words)
        ):
            words = list(self.transcript.words[clip.start_word_idx : clip.end_word_idx + 1])
        transcript_text = clip.transcript_text or " ".join(w.word for w in words)

        resolved_min_silence = (
            self.jump_cut_min_silence_sec if min_silence_sec is None else float(min_silence_sec)
        )
        resolved_breath_buffer = (
            self.jump_cut_padding_sec if breath_buffer_sec is None else float(breath_buffer_sec)
        )
        if resolved_audio_path:
            effective_keeps = (
                [KeepInterval(start=clip.start, end=clip.end)]
                if clip.end > clip.start
                else []
            )
        else:
            effective_keeps = _resolve_effective_keeps(
                clip,
                words,
                min_silence_sec=resolved_min_silence,
                breath_buffer_sec=resolved_breath_buffer,
            )
        silence_gaps = _derive_silence_gaps(clip.start, clip.end, effective_keeps)

        render_result_dict: dict[str, Any] | None = None
        if state.render_result is not None:
            video_url = (
                state.render_result.video_url
                or f"/api/jobs/{self.job_id}/clips/{clip.clip_id}/video"
            )
            render_result_dict = {
                "output_path": state.render_result.output_path,
                "duration_sec": state.render_result.duration_sec,
                "encoder_used": state.render_result.encoder_used,
                "file_size_bytes": state.render_result.file_size_bytes,
                "video_url": video_url,
                "cover_image_path": state.render_result.cover_image_path,
            }

        resolved_cover = state.cover_image_path or clip.cover_image_path
        resolved_translated_lang = (
            state.translated_language
            if state.translated_language is not None
            else clip.translated_language
        )
        resolved_hook_variants = (
            [dict(v) for v in state.hook_variants]
            if state.hook_variants
            else [dict(v) for v in clip.hook_variants]
        )

        return {
            "clip_id": clip.clip_id,
            "start": clip.start,
            "end": clip.end,
            "duration": round(clip.end - clip.start, 6),
            "start_word_idx": clip.start_word_idx,
            "end_word_idx": clip.end_word_idx,
            "virality_score": clip.virality_score,
            "breakdown": clip.breakdown.model_dump() if clip.breakdown is not None else None,
            "title": clip.title,
            "description": clip.description,
            "hashtags": list(clip.hashtags),
            "hook_banner": clip.hook_banner or clip.hook_line,
            "emphasis_words": list(clip.emphasis_words),
            "transcript_text": transcript_text,
            "words": [w.model_dump() for w in words],
            "broll_cues": [c.model_dump() for c in clip.broll_cues],
            "keep_intervals": [
                {"start": round(k.start, 6), "end": round(k.end, 6)} for k in effective_keeps
            ],
            "silence_gaps": [
                {"start": round(g["start"], 6), "end": round(g["end"], 6)} for g in silence_gaps
            ],
            "selected": state.selected,
            "preset": state.preset,
            "layout_mode": state.layout_mode,
            "aspect_ratio": state.aspect_ratio,
            "retention_background": state.retention_background,
            "jump_cuts_enabled": state.jump_cuts_enabled,
            "broll_enabled": state.broll_enabled,
            "captions_enabled": state.captions_enabled,
            "punch_zoom_enabled": state.punch_zoom_enabled,
            "profanity_bleep_enabled": state.profanity_bleep_enabled,
            "micro_sfx_enabled": state.micro_sfx_enabled,
            "color_polish_enabled": state.color_polish_enabled,
            "progress_bar_enabled": state.progress_bar_enabled,
            "seamless_loop_enabled": state.seamless_loop_enabled,
            "export_quality": state.export_quality,
            "hook_variants": resolved_hook_variants,
            "translated_language": resolved_translated_lang,
            "original_words": [w.model_dump() for w in clip.original_words],
            "original_title": clip.original_title,
            "original_hook_banner": clip.original_hook_banner,
            "cover_image_path": resolved_cover,
            "cover_url": (
                f"/api/jobs/{self.job_id}/clips/{clip.clip_id}/cover"
                if resolved_cover
                else None
            ),
            "music_file": state.music_file,
            "music_volume": state.music_volume,
            "custom_audio_path": resolved_audio_path,
            "custom_audio_name": resolved_audio_name,
            "custom_audio_mode": resolved_audio_mode,
            "custom_audio_volume": resolved_audio_volume,
            "custom_audio_duration_sec": resolved_audio_duration,
            "custom_audio_url": (
                f"/api/jobs/{self.job_id}/clips/{clip.clip_id}/audio"
                if resolved_audio_path
                else None
            ),
            "custom_audio_words": [w.model_dump() for w in clip.custom_audio_words],
            "curation_mode": resolved_curation_mode,
            "needs_rerender": state.needs_rerender,
            "dirty": state.needs_rerender,
            "render_status": state.render_status,
            "render_progress": state.render_progress,
            "render_error": state.render_error,
            "render_result": render_result_dict,
            "upload_status": state.upload_status,
            "upload_result": dict(state.upload_result) if state.upload_result is not None else None,
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize full job into the canonical Job JSON schema."""
        active_parallel_renders, queued_renders, _ = self.render_counts()
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
            "source_url": self.source_url,
            "source_path": self.source_path,
            "title": self.title,
            "duration_sec": self.duration_sec,
            "custom_prompt": self.custom_prompt,
            "cookies_from_browser": self.cookies_from_browser,
            "max_clips": self.max_clips,
            "analyze_start_sec": self.analyze_start_sec,
            "analyze_end_sec": self.analyze_end_sec,
            "analyzed_duration_sec": self.analyzed_duration_sec,
            "custom_vocabulary": list(self.custom_vocabulary),
            "has_voice": self.has_voice,
            "curation_mode": self.curation_mode,
            "imported_audio_path": self.imported_audio_path,
            "imported_audio_duration_sec": self.imported_audio_duration_sec,
            "active_parallel_renders": active_parallel_renders,
            "queued_renders": queued_renders,
            "max_parallel_jobs": self.max_parallel_jobs,
            "created_at": self.created_at,
            "transcript": {
                "source_id": self.transcript.source_id,
                "language": self.transcript.language,
                "duration_sec": self.transcript.duration_sec,
                "text": self.transcript.text,
                "words": [w.model_dump() for w in self.transcript.words],
            },
            "clips": [self.clip_to_dict(c) for c in self.sorted_candidates()],
        }

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize compact summary for ``GET /api/jobs`` listings."""
        active_parallel_renders, queued_renders, rendered_count = self.render_counts()
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
            "source_url": self.source_url,
            "source_path": self.source_path,
            "title": self.title,
            "duration_sec": self.duration_sec,
            "custom_prompt": self.custom_prompt,
            "max_clips": self.max_clips,
            "analyze_start_sec": self.analyze_start_sec,
            "analyze_end_sec": self.analyze_end_sec,
            "analyzed_duration_sec": self.analyzed_duration_sec,
            "custom_vocabulary": list(self.custom_vocabulary),
            "has_voice": self.has_voice,
            "curation_mode": self.curation_mode,
            "imported_audio_path": self.imported_audio_path,
            "imported_audio_duration_sec": self.imported_audio_duration_sec,
            "clips_count": len(self.candidates),
            "rendered_count": rendered_count,
            "active_parallel_renders": active_parallel_renders,
            "queued_renders": queued_renders,
            "max_parallel_jobs": self.max_parallel_jobs,
            "created_at": self.created_at,
        }

    def to_disk_dict(self) -> dict[str, Any]:
        """Serialize canonical job JSON plus internal pipeline fields needed across restarts."""
        payload = self.to_public_dict()
        payload["audio_path"] = self.audio_path
        if self.heatmap_peaks:
            payload["heatmap_peaks"] = [p.model_dump() for p in self.heatmap_peaks]
        if self.vocal_peaks:
            payload["vocal_peaks"] = [p.model_dump() for p in self.vocal_peaks]
        return payload

    @classmethod
    def from_disk_dict(
        cls,
        data: dict[str, Any],
        *,
        settings: AppSettings | None = None,
    ) -> JobRecord:
        """Hydrate a ``JobRecord`` from canonical or persisted JSON on disk."""
        job_id = str(data.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("Job JSON missing 'job_id'")

        raw_transcript = data.get("transcript") or {}
        t_words = [
            WordToken.model_validate(w) for w in (raw_transcript.get("words") or [])
        ]
        t_text = str(raw_transcript.get("text") or "")
        if not t_text and t_words:
            t_text = " ".join(w.word for w in t_words)
        transcript = Transcript(
            source_id=str(raw_transcript.get("source_id") or ""),
            language=str(raw_transcript.get("language") or "en"),
            duration_sec=float(
                raw_transcript.get("duration_sec") or data.get("duration_sec") or 0.0
            ),
            words=t_words,
            text=t_text,
        )

        default_jump_cuts = settings.highlight.jump_cuts_enabled if settings is not None else True
        default_broll = settings.broll.enabled if settings is not None else True
        default_captions = settings.captions.enabled if settings is not None else True
        default_music_volume = (
            min(_MAX_CLIP_MUSIC_VOLUME, max(0.0, float(settings.render.music_volume)))
            if settings is not None
            else 0.22
        )

        has_voice = bool(data.get("has_voice", True))
        raw_job_curation = str(data.get("curation_mode") or "speech").strip()
        job_curation_mode: CurationMode = (
            raw_job_curation  # type: ignore[assignment]
            if raw_job_curation in _VALID_CURATION_MODES
            else "speech"
        )
        raw_imported_audio = data.get("imported_audio_path")
        imported_audio_path = (
            str(raw_imported_audio).strip() or None
            if raw_imported_audio is not None
            else None
        )
        raw_imported_dur = data.get("imported_audio_duration_sec")
        try:
            imported_audio_duration_sec = (
                float(raw_imported_dur)
                if raw_imported_dur is not None
                and not isinstance(raw_imported_dur, bool)
                and math.isfinite(float(raw_imported_dur))
                and float(raw_imported_dur) >= 0.0
                else None
            )
        except (TypeError, ValueError):
            imported_audio_duration_sec = None

        candidates: list[ClipCandidate] = []
        clip_states: dict[str, ClipUIState] = {}

        for raw_clip in data.get("clips") or []:
            clip_id = str(raw_clip.get("clip_id") or "").strip()
            if not clip_id:
                continue

            raw_clip_audio_path = raw_clip.get("custom_audio_path")
            custom_audio_path = (
                str(raw_clip_audio_path).strip() or None
                if raw_clip_audio_path is not None
                else None
            )
            raw_clip_audio_name = raw_clip.get("custom_audio_name")
            custom_audio_name = (
                str(raw_clip_audio_name).strip() or None
                if raw_clip_audio_name is not None
                else None
            )
            if custom_audio_path and not custom_audio_name:
                custom_audio_name = Path(custom_audio_path).name or None
            raw_clip_audio_mode = (
                str(raw_clip.get("custom_audio_mode") or "replace").strip().lower()
            )
            custom_audio_mode: CustomAudioMode = (
                raw_clip_audio_mode  # type: ignore[assignment]
                if raw_clip_audio_mode in _VALID_CUSTOM_AUDIO_MODES
                else "replace"
            )
            raw_clip_audio_vol = raw_clip.get("custom_audio_volume")
            custom_audio_volume = 1.0
            if raw_clip_audio_vol is not None and not isinstance(raw_clip_audio_vol, bool):
                try:
                    parsed_audio_vol = float(raw_clip_audio_vol)
                    if math.isfinite(parsed_audio_vol):
                        custom_audio_volume = min(
                            _MAX_CUSTOM_AUDIO_VOLUME, max(0.0, parsed_audio_vol)
                        )
                except (TypeError, ValueError):
                    pass
            raw_clip_audio_dur = raw_clip.get("custom_audio_duration_sec")
            try:
                custom_audio_duration_sec = (
                    float(raw_clip_audio_dur)
                    if raw_clip_audio_dur is not None
                    and not isinstance(raw_clip_audio_dur, bool)
                    and math.isfinite(float(raw_clip_audio_dur))
                    and float(raw_clip_audio_dur) >= 0.0
                    else None
                )
            except (TypeError, ValueError):
                custom_audio_duration_sec = None
            custom_audio_words = [
                WordToken.model_validate(w) for w in (raw_clip.get("custom_audio_words") or [])
            ]
            raw_clip_curation = str(raw_clip.get("curation_mode") or job_curation_mode).strip()
            clip_curation_mode: CurationMode = (
                raw_clip_curation  # type: ignore[assignment]
                if raw_clip_curation in _VALID_CURATION_MODES
                else "speech"
            )

            raw_breakdown = raw_clip.get("breakdown")
            breakdown = (
                ViralityBreakdown.model_validate(raw_breakdown)
                if isinstance(raw_breakdown, dict)
                else None
            )
            c_words = [WordToken.model_validate(w) for w in (raw_clip.get("words") or [])]
            start_idx = raw_clip.get("start_word_idx")
            end_idx = raw_clip.get("end_word_idx")
            if (
                not c_words
                and not custom_audio_path
                and start_idx is not None
                and end_idx is not None
                and 0 <= int(start_idx) <= int(end_idx) < len(t_words)
            ):
                c_words = list(t_words[int(start_idx) : int(end_idx) + 1])

            c_text = str(raw_clip.get("transcript_text") or "")
            if not c_text and c_words:
                c_text = " ".join(w.word for w in c_words)

            broll_cues = [BRollCue.model_validate(c) for c in (raw_clip.get("broll_cues") or [])]
            keep_intervals = [
                KeepInterval.model_validate(k) for k in (raw_clip.get("keep_intervals") or [])
            ]
            hook_banner = str(raw_clip.get("hook_banner") or raw_clip.get("hook_line") or "")
            hook_line = str(raw_clip.get("hook_line") or hook_banner)

            raw_aspect = str(raw_clip.get("aspect_ratio") or "9:16").strip()
            aspect_ratio: AspectRatio = (
                raw_aspect  # type: ignore[assignment]
                if raw_aspect in _VALID_ASPECT_RATIOS
                else "9:16"
            )
            retention_background = _is_safe_disk_library_filename(
                raw_clip.get("retention_background"), ALLOWED_BACKGROUND_EXTENSIONS
            )
            punch_zoom_enabled = bool(raw_clip.get("punch_zoom_enabled", False))
            profanity_bleep_enabled = bool(raw_clip.get("profanity_bleep_enabled", False))
            micro_sfx_enabled = bool(raw_clip.get("micro_sfx_enabled", False))
            color_polish_enabled = bool(raw_clip.get("color_polish_enabled", False))
            progress_bar_enabled = bool(raw_clip.get("progress_bar_enabled", False))
            seamless_loop_enabled = bool(raw_clip.get("seamless_loop_enabled", False))
            raw_quality = str(raw_clip.get("export_quality") or "1080p30").strip()
            export_quality: ExportQuality = (
                raw_quality  # type: ignore[assignment]
                if raw_quality in _VALID_EXPORT_QUALITIES
                else "1080p30"
            )
            hook_variants = _normalize_hook_variants(raw_clip.get("hook_variants"))
            raw_translated_lang = raw_clip.get("translated_language")
            translated_language = (
                str(raw_translated_lang).strip() or None
                if raw_translated_lang is not None
                else None
            )
            original_words = [
                WordToken.model_validate(w) for w in (raw_clip.get("original_words") or [])
            ]
            raw_orig_title = raw_clip.get("original_title")
            original_title = str(raw_orig_title) if raw_orig_title is not None else None
            raw_orig_hook = raw_clip.get("original_hook_banner")
            original_hook_banner = str(raw_orig_hook) if raw_orig_hook is not None else None

            raw_rr = raw_clip.get("render_result")
            render_result: ClipRenderResultInfo | None = None
            if isinstance(raw_rr, dict) and raw_rr.get("output_path"):
                out_path = str(raw_rr["output_path"])
                file_size = int(raw_rr.get("file_size_bytes") or 0)
                if file_size <= 0 and Path(out_path).is_file():
                    file_size = Path(out_path).stat().st_size
                rr_cover = raw_rr.get("cover_image_path")
                render_result = ClipRenderResultInfo(
                    output_path=out_path,
                    duration_sec=float(raw_rr.get("duration_sec") or 0.0),
                    encoder_used=str(raw_rr.get("encoder_used") or ""),
                    file_size_bytes=file_size,
                    video_url=(
                        str(raw_rr.get("video_url") or "")
                        or f"/api/jobs/{job_id}/clips/{clip_id}/video"
                    ),
                    cover_image_path=str(rr_cover) if rr_cover else None,
                )

            raw_cover = raw_clip.get("cover_image_path") or (
                render_result.cover_image_path if render_result is not None else None
            )
            cover_image_path = str(raw_cover).strip() or None if raw_cover is not None else None

            candidate = ClipCandidate(
                clip_id=clip_id,
                start=float(raw_clip.get("start") or 0.0),
                end=float(raw_clip.get("end") or 0.0),
                start_word_idx=int(start_idx) if start_idx is not None else None,
                end_word_idx=int(end_idx) if end_idx is not None else None,
                hook_line=hook_line,
                hook_banner=hook_banner,
                hook_type=str(raw_clip.get("hook_type") or ""),
                payoff_type=str(raw_clip.get("payoff_type") or ""),
                title=str(raw_clip.get("title") or ""),
                description=str(raw_clip.get("description") or ""),
                hashtags=[str(h) for h in (raw_clip.get("hashtags") or [])],
                emphasis_words=[str(e) for e in (raw_clip.get("emphasis_words") or [])],
                virality_score=float(raw_clip.get("virality_score") or 0.0),
                breakdown=breakdown,
                broll_cues=broll_cues,
                keep_intervals=keep_intervals,
                transcript_text=c_text,
                words=c_words,
                aspect_ratio=aspect_ratio,
                retention_background=retention_background,
                punch_zoom_enabled=punch_zoom_enabled,
                profanity_bleep_enabled=profanity_bleep_enabled,
                micro_sfx_enabled=micro_sfx_enabled,
                color_polish_enabled=color_polish_enabled,
                progress_bar_enabled=progress_bar_enabled,
                seamless_loop_enabled=seamless_loop_enabled,
                export_quality=export_quality,
                hook_variants=tuple(dict(v) for v in hook_variants),
                translated_language=translated_language,
                original_words=original_words,
                original_title=original_title,
                original_hook_banner=original_hook_banner,
                cover_image_path=cover_image_path,
                custom_audio_path=custom_audio_path,
                custom_audio_name=custom_audio_name,
                custom_audio_mode=custom_audio_mode,
                custom_audio_volume=custom_audio_volume,
                custom_audio_words=custom_audio_words,
                curation_mode=clip_curation_mode,
            )
            candidates.append(candidate)

            layout_mode = str(raw_clip.get("layout_mode") or "auto")
            if layout_mode not in _VALID_LAYOUT_MODES:
                layout_mode = "auto"
            render_status = str(raw_clip.get("render_status") or "idle")
            if render_status not in _VALID_RENDER_STATUSES:
                render_status = "idle"
            upload_status = str(raw_clip.get("upload_status") or "idle")
            if upload_status not in _VALID_UPLOAD_STATUSES:
                upload_status = "idle"

            raw_ur = raw_clip.get("upload_result")
            raw_needs_rerender = raw_clip.get("needs_rerender")
            needs_rerender = bool(
                raw_needs_rerender
                if raw_needs_rerender is not None
                else raw_clip.get("dirty", False)
            )
            music_file = _is_safe_disk_library_filename(
                raw_clip.get("music_file"), ALLOWED_MUSIC_EXTENSIONS
            )
            raw_music_vol = raw_clip.get("music_volume")
            music_volume = default_music_volume
            if raw_music_vol is not None and not isinstance(raw_music_vol, bool):
                try:
                    parsed_vol = float(raw_music_vol)
                    if math.isfinite(parsed_vol):
                        music_volume = min(_MAX_CLIP_MUSIC_VOLUME, max(0.0, parsed_vol))
                except (TypeError, ValueError):
                    pass

            clip_states[clip_id] = ClipUIState(
                selected=bool(raw_clip.get("selected", False)),
                preset=str(raw_clip.get("preset") or "spotlight"),
                layout_mode=layout_mode,  # type: ignore[arg-type]
                aspect_ratio=aspect_ratio,
                retention_background=retention_background,
                jump_cuts_enabled=bool(raw_clip.get("jump_cuts_enabled", default_jump_cuts)),
                broll_enabled=bool(raw_clip.get("broll_enabled", default_broll)),
                captions_enabled=bool(raw_clip.get("captions_enabled", default_captions)),
                punch_zoom_enabled=punch_zoom_enabled,
                profanity_bleep_enabled=profanity_bleep_enabled,
                micro_sfx_enabled=micro_sfx_enabled,
                color_polish_enabled=color_polish_enabled,
                progress_bar_enabled=progress_bar_enabled,
                seamless_loop_enabled=seamless_loop_enabled,
                export_quality=export_quality,
                hook_variants=[dict(v) for v in hook_variants],
                translated_language=translated_language,
                cover_image_path=cover_image_path,
                music_file=music_file,
                music_volume=music_volume,
                custom_audio_path=custom_audio_path,
                custom_audio_name=custom_audio_name,
                custom_audio_mode=custom_audio_mode,
                custom_audio_volume=custom_audio_volume,
                custom_audio_duration_sec=custom_audio_duration_sec,
                curation_mode=clip_curation_mode,
                needs_rerender=needs_rerender,
                render_status=render_status,  # type: ignore[arg-type]
                render_progress=int(raw_clip.get("render_progress") or 0),
                render_error=raw_clip.get("render_error"),
                render_result=render_result,
                upload_status=upload_status,  # type: ignore[arg-type]
                upload_result=dict(raw_ur) if isinstance(raw_ur, dict) else None,
            )

        candidates.sort(key=lambda c: (-c.virality_score, c.start, c.end))

        raw_status = str(data.get("status") or "ready")
        status: Literal["queued", "running", "ready", "failed"] = (
            raw_status  # type: ignore[assignment]
            if raw_status in {"queued", "running", "ready", "failed"}
            else "ready"
        )
        heatmap_peaks = [
            HeatmapPeak.model_validate(p) for p in (data.get("heatmap_peaks") or [])
        ]
        vocal_peaks = [VocalPeak.model_validate(p) for p in (data.get("vocal_peaks") or [])]
        try:
            cookies_from_browser = normalize_cookies_from_browser(data.get("cookies_from_browser"))
        except JobValidationError:
            cookies_from_browser = None
        try:
            max_clips = normalize_max_clips(data.get("max_clips"))
        except JobValidationError:
            max_clips = None
        try:
            analyze_start_sec, analyze_end_sec = normalize_analyze_window(
                data.get("analyze_start_sec"),
                data.get("analyze_end_sec"),
            )
        except JobValidationError:
            analyze_start_sec, analyze_end_sec = None, None
        raw_analyzed_dur = data.get("analyzed_duration_sec")
        try:
            analyzed_duration_sec = (
                float(raw_analyzed_dur)
                if raw_analyzed_dur is not None and float(raw_analyzed_dur) >= 0.0
                else None
            )
        except (TypeError, ValueError):
            analyzed_duration_sec = None
        try:
            custom_vocabulary = normalize_custom_vocabulary(data.get("custom_vocabulary"))
        except JobValidationError:
            custom_vocabulary = []

        return cls(
            job_id=job_id,
            status=status,
            stage=str(data.get("stage") or ("ready" if status == "ready" else "ingest")),
            progress=int(data.get("progress") if data.get("progress") is not None else 100),
            message=str(data.get("message") or ""),
            error=data.get("error"),
            source_url=str(data.get("source_url") or ""),
            source_path=str(data.get("source_path") or ""),
            audio_path=str(data.get("audio_path") or ""),
            title=str(data.get("title") or ""),
            duration_sec=float(data.get("duration_sec") or transcript.duration_sec or 0.0),
            custom_prompt=data.get("custom_prompt"),
            cookies_from_browser=cookies_from_browser,
            max_clips=max_clips,
            analyze_start_sec=analyze_start_sec,
            analyze_end_sec=analyze_end_sec,
            analyzed_duration_sec=analyzed_duration_sec,
            custom_vocabulary=custom_vocabulary,
            has_voice=has_voice,
            curation_mode=job_curation_mode,
            imported_audio_path=imported_audio_path,
            imported_audio_duration_sec=imported_audio_duration_sec,
            created_at=str(data.get("created_at") or _utc_now_iso()),
            transcript=transcript,
            heatmap_peaks=heatmap_peaks,
            vocal_peaks=vocal_peaks,
            candidates=candidates,
            clip_states=clip_states,
            jump_cut_min_silence_sec=(
                settings.highlight.jump_cut_min_silence_sec
                if settings is not None
                else _DEFAULT_JUMP_CUT_MIN_SILENCE_SEC
            ),
            jump_cut_padding_sec=(
                settings.highlight.jump_cut_padding_sec
                if settings is not None
                else _DEFAULT_JUMP_CUT_PADDING_SEC
            ),
            default_music_volume=default_music_volume,
        )


def _build_split_fallback(
    source_w: int,
    source_h: int,
    target_w: int,
    target_h: int,
) -> SplitScreenMetadata:
    """Synthesize a clean 2-panel vertical split when user forces ``layout_mode='split'``."""
    top_h = ensure_even(target_h / 2.0, minimum=2)
    bot_h = max(2, target_h - top_h)
    aspect = target_w / top_h
    crop_h = ensure_even(source_h, minimum=2)
    crop_w = ensure_even(crop_h * aspect, minimum=2)
    if crop_w > source_w:
        crop_w = ensure_even(source_w, minimum=2)
        crop_h = ensure_even(crop_w / aspect, minimum=2)

    left_x = clamp_crop_x(source_w * 0.25 - crop_w / 2.0, source_w, crop_w)
    right_x = clamp_crop_x(source_w * 0.75 - crop_w / 2.0, source_w, crop_w)
    src_y = clamp_crop_x(source_h * 0.5 - crop_h / 2.0, source_h, crop_h)

    top_region = LayoutRegion(
        role="top_speaker",
        speaker_id=0,
        x=left_x / source_w,
        y=src_y / source_h,
        width=max(1e-6, min(1.0, crop_w / source_w)),
        height=max(1e-6, min(1.0, crop_h / source_h)),
        src_x=left_x,
        src_y=src_y,
        src_w=crop_w,
        src_h=crop_h,
        dst_x=0,
        dst_y=0,
        dst_w=target_w,
        dst_h=top_h,
    )
    bottom_region = LayoutRegion(
        role="bottom_speaker",
        speaker_id=1,
        x=right_x / source_w,
        y=src_y / source_h,
        width=max(1e-6, min(1.0, crop_w / source_w)),
        height=max(1e-6, min(1.0, crop_h / source_h)),
        src_x=right_x,
        src_y=src_y,
        src_w=crop_w,
        src_h=crop_h,
        dst_x=0,
        dst_y=top_h,
        dst_w=target_w,
        dst_h=bot_h,
    )
    return SplitScreenMetadata(
        top_region=top_region,
        bottom_region=bottom_region,
        speaker_separation=0.5,
        co_active=True,
    )


def _build_pip_fallback(
    source_w: int,
    source_h: int,
    target_w: int,
    target_h: int,
) -> ScreensharePiPMetadata:
    """Synthesize screenshare + corner PiP framing when ``layout_mode='screenshare'``."""
    src_even_w = ensure_even(source_w, minimum=2)
    src_even_h = ensure_even(source_h, minimum=2)
    bg_region = LayoutRegion(
        role="background",
        speaker_id=None,
        x=0.0,
        y=0.0,
        width=1.0,
        height=1.0,
        src_x=0,
        src_y=0,
        src_w=src_even_w,
        src_h=src_even_h,
        dst_x=0,
        dst_y=0,
        dst_w=target_w,
        dst_h=target_h,
    )
    pip_dst_w = ensure_even(target_w * 0.30, minimum=2)
    pip_dst_h = ensure_even(pip_dst_w * 4.0 / 3.0, minimum=2)
    margin_x = max(16, int(round(target_w * 0.04)))
    safe_bottom_pad = max(120, int(round(target_h * 0.24)))
    pip_dst_x = max(0, target_w - pip_dst_w - margin_x)
    pip_dst_y = max(0, target_h - pip_dst_h - safe_bottom_pad)

    crop_h = ensure_even(source_h * 0.32, minimum=2)
    crop_w = ensure_even(crop_h * (pip_dst_w / pip_dst_h), minimum=2)
    crop_w = min(src_even_w, crop_w)
    src_x = clamp_crop_x(source_w * 0.85 - crop_w / 2.0, source_w, crop_w)
    src_y = clamp_crop_x(source_h * 0.80 - crop_h / 2.0, source_h, crop_h)

    face_region = LayoutRegion(
        role="pip_face",
        speaker_id=0,
        x=src_x / source_w,
        y=src_y / source_h,
        width=max(1e-6, min(1.0, crop_w / source_w)),
        height=max(1e-6, min(1.0, crop_h / source_h)),
        src_x=src_x,
        src_y=src_y,
        src_w=crop_w,
        src_h=crop_h,
        dst_x=pip_dst_x,
        dst_y=pip_dst_y,
        dst_w=pip_dst_w,
        dst_h=pip_dst_h,
    )
    return ScreensharePiPMetadata(
        background_region=bg_region,
        face_region=face_region,
        corner="bottom_right",
    )


def apply_forced_layout_mode(
    request: RenderRequest,
    layout_mode: Literal["auto", "single", "split", "screenshare", "retention_split"],
) -> RenderRequest:
    """Return a copy of ``RenderRequest`` enforcing a non-auto UI ``layout_mode``."""
    if layout_mode == "auto" or request.layout_plan is None:
        return request

    plan = request.layout_plan
    if layout_mode == "single":
        updated_plan = plan.model_copy(
            update={
                "mode": "single",
                "layout_mode": "single_crop",
                "split_metadata": None,
                "pip_metadata": None,
            }
        )
        return request.model_copy(update={"layout_plan": updated_plan})

    if layout_mode == "retention_split":
        ret_bg = (
            request.retention_background
            or plan.retention_background
            or request.clip.retention_background
        )
        (top_w, top_h), _ = compute_retention_split_dimensions(
            plan.target_width,
            plan.target_height,
        )
        raw_scaled_w = (plan.source_width * top_h) / plan.source_height
        scaled_w = ensure_even(raw_scaled_w, minimum=2) if raw_scaled_w >= top_w else top_w
        updated_plan = plan.model_copy(
            update={
                "mode": "retention_split",
                "layout_mode": "retention_split",
                "retention_background": ret_bg,
                "scaled_width": scaled_w,
                "crop_width": top_w,
                "split_metadata": None,
                "pip_metadata": None,
            }
        )
        return request.model_copy(
            update={
                "layout_plan": updated_plan,
                "retention_background": ret_bg,
            }
        )

    if layout_mode == "split":
        split_meta = plan.split_metadata or next(
            (seg.split_metadata for seg in plan.segments if seg.split_metadata is not None),
            None,
        )
        if split_meta is None:
            split_meta = _build_split_fallback(
                plan.source_width,
                plan.source_height,
                plan.target_width,
                plan.target_height,
            )
        updated_plan = plan.model_copy(
            update={
                "mode": "split",
                "layout_mode": "split_vertical_2speaker",
                "split_metadata": split_meta,
                "pip_metadata": None,
            }
        )
        return request.model_copy(update={"layout_plan": updated_plan})

    pip_meta = plan.pip_metadata or next(
        (seg.pip_metadata for seg in plan.segments if seg.pip_metadata is not None),
        None,
    )
    if pip_meta is None:
        pip_meta = _build_pip_fallback(
            plan.source_width,
            plan.source_height,
            plan.target_width,
            plan.target_height,
        )
    updated_plan = plan.model_copy(
        update={
            "mode": "wide",
            "layout_mode": "screenshare_pip",
            "pip_metadata": pip_meta,
            "split_metadata": None,
        }
    )
    return request.model_copy(update={"layout_plan": updated_plan})


def _normalize_hashtags(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = [part.strip() for part in re.split(r"[\s,]+", raw) if part.strip()]
    elif isinstance(raw, Sequence):
        items = [str(part).strip() for part in raw if str(part).strip()]
    else:
        raise JobValidationError("hashtags must be a list of strings or whitespace/comma string.")
    normalized: list[str] = []
    for item in items:
        cleaned = item.lstrip("#").strip()
        if cleaned:
            normalized.append(f"#{cleaned}")
    return normalized


def _parse_word_edits(updates: dict[str, Any]) -> list[tuple[int, str]]:
    """Extract validated ``[(word_index, cleaned_word_text), ...]`` from PATCH body."""
    edits: list[tuple[int, str]] = []
    has_idx = updates.get("word_index") is not None
    has_text = updates.get("word_text") is not None
    if has_idx != has_text:
        raise JobValidationError("word_index and word_text must both be provided.")
    if has_idx and has_text:
        idx = int(updates["word_index"])
        text = " ".join(str(updates["word_text"]).split())
        if not text:
            raise JobValidationError("word_text must not be empty.")
        edits.append((idx, text))

    raw_batch = updates.get("word_edits")
    if raw_batch is not None:
        if isinstance(raw_batch, dict):
            for k, v in raw_batch.items():
                text = " ".join(str(v).split())
                if not text:
                    raise JobValidationError("word_text in word_edits must not be empty.")
                edits.append((int(k), text))
        elif isinstance(raw_batch, list):
            for item in raw_batch:
                if not isinstance(item, dict):
                    raise JobValidationError("Each item in word_edits must be an object.")
                raw_idx = item.get("word_index", item.get("index"))
                raw_word = item.get("word_text", item.get("word"))
                if raw_idx is None or raw_word is None:
                    raise JobValidationError(
                        "word_edits entries require word_index and word_text."
                    )
                text = " ".join(str(raw_word).split())
                if not text:
                    raise JobValidationError("word_text in word_edits must not be empty.")
                edits.append((int(raw_idx), text))
        else:
            raise JobValidationError("word_edits must be a list or mapping.")
    return edits


def _is_clip_rendered(state: ClipUIState) -> bool:
    """Return True when a clip already has a completed render or stored MP4."""
    return state.render_status == "rendered" or state.render_result is not None


class JobManager:
    """Thread-safe job store, SSE pub/sub broker, and background analysis/render workers."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        presets_dir: Path | None = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.jobs_dir = self.settings.resolve_path(self.settings.paths.logs) / "jobs"
        self.downloads_dir = self.settings.resolve_path(self.settings.paths.downloads)
        self.presets_dir = Path(presets_dir) if presets_dir is not None else DEFAULT_PRESETS_DIR

        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._subscribers: dict[
            str, set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]]]
        ] = {}
        self.max_parallel_jobs = resolve_max_parallel_jobs(self.settings)
        self._analyze_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="zelara-analyze"
        )
        self._render_executor = ThreadPoolExecutor(
            max_workers=self.max_parallel_jobs, thread_name_prefix="zelara-render"
        )
        self._render_batch_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="zelara-render-batch"
        )
        self._closed = False

    def shutdown(self) -> None:
        """Signal SSE listeners and stop background executors."""
        with self._lock:
            self._closed = True
            all_subs = [
                sub
                for sub_set in self._subscribers.values()
                for sub in list(sub_set)
            ]
        for loop, queue in all_subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, None)
            except RuntimeError:
                pass
        self._analyze_executor.shutdown(wait=False, cancel_futures=True)
        self._render_batch_executor.shutdown(wait=False, cancel_futures=True)
        self._render_executor.shutdown(wait=False, cancel_futures=True)

    def subscribe(
        self,
        job_id: str,
        loop: asyncio.AbstractEventLoop,
    ) -> asyncio.Queue[dict[str, Any] | None]:
        """Register an asyncio queue for SSE events on ``job_id``."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, set()).add((loop, queue))
        return queue

    def unsubscribe(
        self,
        job_id: str,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[dict[str, Any] | None],
    ) -> None:
        """Remove an SSE subscriber queue."""
        with self._lock:
            subs = self._subscribers.get(job_id)
            if subs is not None:
                subs.discard((loop, queue))
                if not subs:
                    self._subscribers.pop(job_id, None)

    def _publish(self, job_id: str, event: str, data: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, ()))
        if not subs:
            return
        payload = {"event": event, "data": data}
        for loop, queue in subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, payload)
            except RuntimeError:
                pass

    def _job_file_path(self, job_id: str) -> Path:
        if not _is_safe_job_id(job_id):
            raise JobNotFoundError(f"Invalid job_id: {job_id!r}")
        return self.jobs_dir / f"{job_id}.json"

    def _persist_job(self, record: JobRecord) -> None:
        with self._lock:
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            target = self._job_file_path(record.job_id)
            serialized = json.dumps(record.to_disk_dict(), indent=2)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{record.job_id}.",
                suffix=".tmp",
                dir=self.jobs_dir,
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(serialized)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

            last_exc: PermissionError | None = None
            for attempt in range(4):
                try:
                    os.replace(tmp_path, target)
                    last_exc = None
                    break
                except PermissionError as exc:
                    last_exc = exc
                    if attempt < 3:
                        time.sleep(0.01 * (attempt + 1))
            if last_exc is not None:
                tmp_path.unlink(missing_ok=True)
                raise last_exc

    def _load_job_from_disk(self, job_id: str) -> JobRecord | None:
        if not _is_safe_job_id(job_id):
            return None
        path = self.jobs_dir / f"{job_id}.json"
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read job file %s: %s", path, exc)
            return None
        if not isinstance(raw, dict):
            return None
        raw.setdefault("job_id", job_id)
        loaded = JobRecord.from_disk_dict(raw, settings=self.settings)
        return loaded.model_copy(update={"max_parallel_jobs": self.max_parallel_jobs})

    def get_job(self, job_id: str) -> JobRecord:
        """Return ``JobRecord`` from memory or load it from ``<logs>/jobs/<job_id>.json``."""
        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is not None:
                return existing
            loaded = self._load_job_from_disk(job_id)
            if loaded is None:
                raise JobNotFoundError(f"Job not found: {job_id}")
            self._jobs[job_id] = loaded
            return loaded

    def list_jobs(self) -> list[dict[str, Any]]:
        """List newest-first summaries for all in-memory and persisted jobs."""
        with self._lock:
            if self.jobs_dir.is_dir():
                for path in self.jobs_dir.glob("*.json"):
                    jid = path.stem
                    if jid not in self._jobs and _is_safe_job_id(jid):
                        loaded = self._load_job_from_disk(jid)
                        if loaded is not None:
                            self._jobs[jid] = loaded
            records = list(self._jobs.values())

        records.sort(key=lambda r: (r.created_at, r.job_id), reverse=True)
        return [r.to_summary_dict() for r in records]

    @property
    def music_dir(self) -> Path:
        """Return configured music directory path."""
        return self.settings.resolve_path(self.settings.paths.music)

    @property
    def backgrounds_dir(self) -> Path:
        """Return configured retention split-screen backgrounds directory path."""
        return self.settings.resolve_path(self.settings.paths.backgrounds)

    def _default_music_volume(self) -> float:
        return min(_MAX_CLIP_MUSIC_VOLUME, max(0.0, float(self.settings.render.music_volume)))

    def _default_clip_ui_state(self, clip: ClipCandidate | None = None) -> ClipUIState:
        return ClipUIState(
            selected=False,
            preset="spotlight",
            layout_mode="auto",
            aspect_ratio=clip.aspect_ratio if clip is not None else "9:16",
            retention_background=clip.retention_background if clip is not None else None,
            jump_cuts_enabled=self.settings.highlight.jump_cuts_enabled,
            broll_enabled=self.settings.broll.enabled,
            captions_enabled=self.settings.captions.enabled,
            punch_zoom_enabled=clip.punch_zoom_enabled if clip is not None else False,
            profanity_bleep_enabled=clip.profanity_bleep_enabled if clip is not None else False,
            micro_sfx_enabled=clip.micro_sfx_enabled if clip is not None else False,
            color_polish_enabled=clip.color_polish_enabled if clip is not None else False,
            progress_bar_enabled=clip.progress_bar_enabled if clip is not None else False,
            seamless_loop_enabled=clip.seamless_loop_enabled if clip is not None else False,
            export_quality=clip.export_quality if clip is not None else "1080p30",
            hook_variants=[dict(v) for v in clip.hook_variants] if clip is not None else [],
            translated_language=clip.translated_language if clip is not None else None,
            cover_image_path=clip.cover_image_path if clip is not None else None,
            music_file=None,
            music_volume=self._default_music_volume(),
            custom_audio_path=clip.custom_audio_path if clip is not None else None,
            custom_audio_name=clip.custom_audio_name if clip is not None else None,
            custom_audio_mode=clip.custom_audio_mode if clip is not None else "replace",
            custom_audio_volume=clip.custom_audio_volume if clip is not None else 1.0,
            curation_mode=clip.curation_mode if clip is not None else "speech",
        )

    def _effective_job_settings(self, record: JobRecord) -> AppSettings:
        if record.cookies_from_browser:
            effective_ingest = self.settings.ingest.model_copy(
                update={"cookies_from_browser": record.cookies_from_browser}
            )
            return self.settings.model_copy(update={"ingest": effective_ingest})
        return self.settings

    def create_analyze_job(
        self,
        *,
        job_id: str | None = None,
        source: str,
        source_url: str = "",
        source_path: str = "",
        title: str = "",
        custom_prompt: str | None = None,
        cookies_from_browser: str | None = None,
        max_clips: int | None = None,
        analyze_start_sec: float | None = None,
        analyze_end_sec: float | None = None,
        custom_vocabulary: Sequence[str] | str | None = None,
        imported_audio_path: str | Path | None = None,
        custom_audio_mode: CustomAudioMode = "replace",
        custom_audio_volume: float = 1.0,
        multimodal_mode: MultimodalMode | None = None,
    ) -> JobRecord:
        """Create a persisted job record and enqueue background analysis."""
        resolved_id = _sanitize_id(job_id, "job") if job_id else f"job-{uuid4().hex[:12]}"
        cleaned_prompt = (custom_prompt or "").strip() or None
        normalized_cookies = normalize_cookies_from_browser(cookies_from_browser)
        normalized_max_clips = normalize_max_clips(max_clips)
        normalized_start, normalized_end = normalize_analyze_window(
            analyze_start_sec,
            analyze_end_sec,
        )
        normalized_vocab = normalize_custom_vocabulary(custom_vocabulary)
        normalized_audio_mode = normalize_custom_audio_mode(custom_audio_mode)
        normalized_audio_volume = normalize_custom_audio_volume(custom_audio_volume)
        normalized_multimodal_mode = normalize_multimodal_mode(multimodal_mode)

        resolved_imported_audio: str | None = None
        if imported_audio_path is not None:
            cleaned_imported = str(imported_audio_path).strip()
            if cleaned_imported:
                audio_cand = Path(cleaned_imported)
                if audio_cand.suffix.lower() not in ALLOWED_IMPORTED_AUDIO_EXTENSIONS:
                    allowed = ", ".join(sorted(ALLOWED_IMPORTED_AUDIO_EXTENSIONS))
                    raise JobValidationError(
                        f"Unsupported imported audio format {audio_cand.suffix!r}; "
                        f"expected one of: {allowed}."
                    )
                if not audio_cand.is_file():
                    raise JobValidationError(f"Imported audio file not found: {audio_cand}")
                resolved_imported_audio = str(audio_cand.resolve())

        resolved_url = source_url
        resolved_path = source_path
        if not resolved_url and not resolved_path:
            if is_remote_url(source):
                resolved_url = source
            else:
                resolved_path = source

        record = JobRecord(
            job_id=resolved_id,
            status="queued",
            stage="ingest",
            progress=5,
            message="Queued for audio-first ingestion...",
            source_url=resolved_url,
            source_path=resolved_path,
            title=title,
            custom_prompt=cleaned_prompt,
            cookies_from_browser=normalized_cookies,
            max_clips=normalized_max_clips,
            analyze_start_sec=normalized_start,
            analyze_end_sec=normalized_end,
            custom_vocabulary=normalized_vocab,
            imported_audio_path=resolved_imported_audio,
            max_parallel_jobs=self.max_parallel_jobs,
            jump_cut_min_silence_sec=self.settings.highlight.jump_cut_min_silence_sec,
            jump_cut_padding_sec=self.settings.highlight.jump_cut_padding_sec,
            default_music_volume=self._default_music_volume(),
        )
        with self._lock:
            self._jobs[resolved_id] = record
            self._persist_job(record)

        self._analyze_executor.submit(
            self._run_analyze_job,
            resolved_id,
            source,
            cleaned_prompt,
            resolved_imported_audio,
            normalized_audio_mode,
            normalized_audio_volume,
            normalized_multimodal_mode,
        )
        return record

    def _update_job(self, job_id: str, **updates: Any) -> JobRecord:
        with self._lock:
            current = self.get_job(job_id)
            updated = current.model_copy(update=updates)
            self._jobs[job_id] = updated
            self._persist_job(updated)
            return updated

    def _emit_stage(self, record: JobRecord, *, include_job: bool = False) -> None:
        payload: dict[str, Any] = {
            "job_id": record.job_id,
            "status": record.status,
            "stage": record.stage,
            "progress": record.progress,
            "message": record.message,
            "error": record.error,
        }
        if include_job:
            payload["job"] = record.to_public_dict()
        self._publish(record.job_id, "stage", payload)

    def _run_analyze_job(
        self,
        job_id: str,
        source: str,
        custom_prompt: str | None,
        imported_audio_path: str | None = None,
        custom_audio_mode: CustomAudioMode = "replace",
        custom_audio_volume: float = 1.0,
        multimodal_mode: MultimodalMode | None = None,
    ) -> None:
        if self._closed:
            return
        try:
            running = self._update_job(
                job_id,
                status="running",
                stage="ingest",
                progress=15,
                message="Extracting 16kHz audio and signals...",
                error=None,
            )
            self._emit_stage(running)

            work_dir = self.downloads_dir / job_id
            effective_settings = self._effective_job_settings(running)
            analyze_kwargs: dict[str, Any] = {
                "custom_prompt": custom_prompt,
                "settings": effective_settings,
                "job_id": job_id,
                "work_dir": work_dir,
            }
            if running.max_clips is not None:
                analyze_kwargs["max_clips"] = running.max_clips
            if running.analyze_start_sec is not None:
                analyze_kwargs["analyze_start_sec"] = running.analyze_start_sec
            if running.analyze_end_sec is not None:
                analyze_kwargs["analyze_end_sec"] = running.analyze_end_sec
            if running.custom_vocabulary:
                analyze_kwargs["custom_vocabulary"] = tuple(running.custom_vocabulary)
            if imported_audio_path:
                analyze_kwargs["imported_audio_path"] = imported_audio_path
            if custom_audio_mode != "replace":
                analyze_kwargs["custom_audio_mode"] = custom_audio_mode
            if abs(custom_audio_volume - 1.0) > 1e-9:
                analyze_kwargs["custom_audio_volume"] = custom_audio_volume
            if multimodal_mode is not None:
                analyze_kwargs["multimodal_mode"] = multimodal_mode
            result: AnalyzeResult = pipeline_mod.analyze(source, **analyze_kwargs)
            if self._closed:
                return

            whisper_stage = self._update_job(
                job_id,
                status="running",
                stage="groq_whisper",
                progress=55,
                message=(
                    "Transcribed audio with Groq whisper-large-v3-turbo"
                    if result.has_voice or result.imported_audio_path
                    else "Detected voiceless source; prepared 360p visual proxy"
                ),
            )
            self._emit_stage(whisper_stage)

            virality_stage = self._update_job(
                job_id,
                status="running",
                stage="virality_ai",
                progress=85,
                message=(
                    "Curated visual shorts via multimodal vision"
                    if result.curation_mode in {"multimodal_vision", "visual_motion"}
                    else "Scored story-arc highlights and virality breakdowns"
                ),
            )
            self._emit_stage(virality_stage)

            sorted_candidates = sorted(
                result.candidates,
                key=lambda c: (-c.virality_score, c.start, c.end),
            )
            default_ui = self._default_clip_ui_state()
            dur_for_scale = (
                result.analyzed_duration_sec
                if result.analyzed_duration_sec is not None and result.analyzed_duration_sec > 0.0
                else (result.duration_sec or result.transcript.duration_sec or 0.0)
            )
            try:
                safe_dur = max(0.0, float(dur_for_scale))
            except (TypeError, ValueError):
                safe_dur = 0.0
            _, default_preselect = compute_target_clip_count(
                safe_dur,
                override=running.max_clips,
            )

            with self._lock:
                current = self.get_job(job_id)
                clip_states: dict[str, ClipUIState] = {}
                for idx, cand in enumerate(sorted_candidates):
                    existing_state = current.clip_states.get(cand.clip_id)
                    if existing_state is not None:
                        clip_states[cand.clip_id] = existing_state
                    else:
                        cand_curation = (
                            cand.curation_mode
                            if cand.curation_mode != "speech"
                            else result.curation_mode
                        )
                        cand_audio_dur = (
                            result.imported_audio_duration_sec
                            if cand.custom_audio_path
                            else None
                        )
                        clip_states[cand.clip_id] = default_ui.model_copy(
                            update={
                                "selected": idx < default_preselect,
                                "aspect_ratio": cand.aspect_ratio,
                                "retention_background": cand.retention_background,
                                "punch_zoom_enabled": cand.punch_zoom_enabled,
                                "profanity_bleep_enabled": cand.profanity_bleep_enabled,
                                "micro_sfx_enabled": cand.micro_sfx_enabled,
                                "color_polish_enabled": cand.color_polish_enabled,
                                "progress_bar_enabled": cand.progress_bar_enabled,
                                "seamless_loop_enabled": cand.seamless_loop_enabled,
                                "export_quality": cand.export_quality,
                                "hook_variants": [dict(v) for v in cand.hook_variants],
                                "custom_audio_path": cand.custom_audio_path,
                                "custom_audio_name": cand.custom_audio_name,
                                "custom_audio_mode": cand.custom_audio_mode,
                                "custom_audio_volume": cand.custom_audio_volume,
                                "custom_audio_duration_sec": cand_audio_dur,
                                "curation_mode": cand_curation,
                            }
                        )
                ready_record = current.model_copy(
                    update={
                        "status": "ready",
                        "stage": "ready",
                        "progress": 100,
                        "message": f"Ready with {len(sorted_candidates)} viral clip(s)",
                        "error": None,
                        "source_url": result.source_url or current.source_url,
                        "source_path": result.source_path or current.source_path,
                        "audio_path": result.audio_path,
                        "title": result.title or current.title,
                        "duration_sec": result.duration_sec or result.transcript.duration_sec,
                        "analyze_start_sec": (
                            result.analyze_start_sec
                            if result.analyze_start_sec is not None
                            else current.analyze_start_sec
                        ),
                        "analyze_end_sec": (
                            result.analyze_end_sec
                            if result.analyze_end_sec is not None
                            else current.analyze_end_sec
                        ),
                        "analyzed_duration_sec": result.analyzed_duration_sec,
                        "has_voice": result.has_voice,
                        "curation_mode": result.curation_mode,
                        "imported_audio_path": (
                            result.imported_audio_path or current.imported_audio_path
                        ),
                        "imported_audio_duration_sec": result.imported_audio_duration_sec,
                        "transcript": result.transcript,
                        "heatmap_peaks": list(result.heatmap_peaks),
                        "vocal_peaks": list(result.vocal_peaks),
                        "candidates": sorted_candidates,
                        "clip_states": clip_states,
                    }
                )
                self._jobs[job_id] = ready_record
                self._persist_job(ready_record)

            self._emit_stage(ready_record, include_job=True)
        except Exception as exc:
            logger.exception("Analyze job %s failed", job_id)
            try:
                failed = self._update_job(
                    job_id,
                    status="failed",
                    stage="failed",
                    progress=0,
                    error=str(exc),
                    message=f"Analysis failed: {exc}",
                )
                self._publish(
                    job_id,
                    "error",
                    {
                        "job_id": job_id,
                        "status": failed.status,
                        "stage": failed.stage,
                        "progress": failed.progress,
                        "message": failed.message,
                        "error": failed.error,
                    },
                )
            except Exception:
                logger.exception("Failed to persist failure state for %s", job_id)

    def patch_clip(
        self,
        job_id: str,
        clip_id: str,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply immutable ``.model_copy()`` edits to a clip and/or transcript words."""
        word_edits = _parse_word_edits(updates)

        with self._lock:
            record = self.get_job(job_id)
            clip_idx = next(
                (i for i, c in enumerate(record.candidates) if c.clip_id == clip_id),
                None,
            )
            if clip_idx is None:
                raise ClipNotFoundError(f"Clip {clip_id!r} not found in job {job_id!r}")

            transcript = record.transcript
            candidates = list(record.candidates)
            target_clip = candidates[clip_idx]
            ui_state = record.clip_states.get(clip_id, self._default_clip_ui_state(target_clip))
            new_states = dict(record.clip_states)
            target_render_modified = False

            # 1. Word typo edits across Transcript + affected ClipCandidates
            has_custom_audio = (
                target_clip.custom_audio_path is not None
                or ui_state.custom_audio_path is not None
            )
            if word_edits:
                if (
                    target_clip.translated_language is not None
                    or has_custom_audio
                    or not transcript.words
                ):
                    orig_c_words = target_clip.words
                    c_words = list(orig_c_words)
                    for idx, new_word in word_edits:
                        if idx < 0 or idx >= len(c_words):
                            raise JobValidationError(
                                f"word_index {idx} out of range [0, {max(0, len(c_words) - 1)}]"
                            )
                        c_words[idx] = c_words[idx].model_copy(update={"word": new_word})
                    if any(
                        old_tok.word != new_tok.word
                        for old_tok, new_tok in zip(orig_c_words, c_words, strict=True)
                    ):
                        target_clip = target_clip.model_copy(
                            update={
                                "words": c_words,
                                "transcript_text": " ".join(w.word for w in c_words),
                            }
                        )
                        candidates[clip_idx] = target_clip
                        target_render_modified = True
                else:
                    orig_t_words = transcript.words
                    t_words = list(orig_t_words)
                    for idx, new_word in word_edits:
                        if idx < 0 or idx >= len(t_words):
                            raise JobValidationError(
                                f"word_index {idx} out of range [0, {len(t_words) - 1}]"
                            )
                        t_words[idx] = t_words[idx].model_copy(update={"word": new_word})
                    changed_word_indices = {
                        i
                        for i, (old_tok, new_tok) in enumerate(
                            zip(orig_t_words, t_words, strict=True)
                        )
                        if old_tok.word != new_tok.word
                    }
                    if changed_word_indices:
                        transcript = transcript.model_copy(
                            update={
                                "words": t_words,
                                "text": " ".join(w.word for w in t_words),
                            }
                        )
                        for i, cand in enumerate(candidates):
                            if (
                                cand.translated_language is not None
                                or cand.custom_audio_path is not None
                            ):
                                continue
                            if (
                                cand.start_word_idx is not None
                                and cand.end_word_idx is not None
                                and 0 <= cand.start_word_idx <= cand.end_word_idx < len(t_words)
                            ):
                                sliced = list(
                                    t_words[cand.start_word_idx : cand.end_word_idx + 1]
                                )
                                candidates[i] = cand.model_copy(
                                    update={
                                        "words": sliced,
                                        "transcript_text": " ".join(w.word for w in sliced),
                                    }
                                )
                                if any(
                                    cand.start_word_idx <= idx <= cand.end_word_idx
                                    for idx in changed_word_indices
                                ):
                                    if cand.clip_id == clip_id:
                                        target_render_modified = True
                                    else:
                                        other_state = new_states.get(
                                            cand.clip_id, self._default_clip_ui_state(cand)
                                        )
                                        if _is_clip_rendered(other_state):
                                            new_states[cand.clip_id] = other_state.model_copy(
                                                update={"needs_rerender": True}
                                            )
                        target_clip = candidates[clip_idx]

            # 2. Word-boundary trim edits (recomputing start, end, words, transcript_text)
            clip_updates: dict[str, Any] = {}
            req_start_idx = updates.get("start_word_idx")
            req_end_idx = updates.get("end_word_idx")
            if req_start_idx is not None or req_end_idx is not None:
                if has_custom_audio:
                    local_words = list(target_clip.words)
                    if not local_words:
                        raise JobValidationError(
                            "Cannot trim by word index when attached audio has no words."
                        )
                    cur_start_idx = (
                        target_clip.start_word_idx
                        if target_clip.start_word_idx is not None
                        and 0 <= target_clip.start_word_idx < len(local_words)
                        else 0
                    )
                    cur_end_idx = (
                        target_clip.end_word_idx
                        if target_clip.end_word_idx is not None
                        and cur_start_idx <= target_clip.end_word_idx < len(local_words)
                        else len(local_words) - 1
                    )
                    new_start_idx = (
                        int(req_start_idx) if req_start_idx is not None else cur_start_idx
                    )
                    new_end_idx = int(req_end_idx) if req_end_idx is not None else cur_end_idx
                    if (
                        new_start_idx < 0
                        or new_end_idx >= len(local_words)
                        or new_end_idx < new_start_idx
                    ):
                        raise JobValidationError(
                            f"Invalid trim word range [{new_start_idx}, {new_end_idx}] "
                            f"for clip audio transcript of {len(local_words)} words."
                        )
                    trimmed_words = list(local_words[new_start_idx : new_end_idx + 1])
                    trim_changed = (
                        new_start_idx != 0
                        or new_end_idx != len(local_words) - 1
                        or trimmed_words[0].start != target_clip.start
                        or trimmed_words[-1].end != target_clip.end
                    )
                    if trim_changed:
                        clip_updates.update(
                            {
                                "start_word_idx": 0,
                                "end_word_idx": len(trimmed_words) - 1,
                                "start": trimmed_words[0].start,
                                "end": trimmed_words[-1].end,
                                "words": trimmed_words,
                                "transcript_text": " ".join(w.word for w in trimmed_words),
                                "keep_intervals": [],
                            }
                        )
                        target_render_modified = True
                else:
                    if not transcript.words:
                        raise JobValidationError(
                            "Cannot trim by word index when transcript has no words."
                        )
                    new_start_idx = (
                        int(req_start_idx)
                        if req_start_idx is not None
                        else target_clip.start_word_idx
                    )
                    new_end_idx = (
                        int(req_end_idx)
                        if req_end_idx is not None
                        else target_clip.end_word_idx
                    )
                    if new_start_idx is None or new_end_idx is None:
                        raise JobValidationError(
                            "Both start_word_idx and end_word_idx are required."
                        )
                    if (
                        new_start_idx < 0
                        or new_end_idx >= len(transcript.words)
                        or new_end_idx < new_start_idx
                    ):
                        raise JobValidationError(
                            f"Invalid trim word range [{new_start_idx}, {new_end_idx}] "
                            f"for transcript of {len(transcript.words)} words."
                        )
                    trimmed_words = list(transcript.words[new_start_idx : new_end_idx + 1])
                    trim_changed = (
                        new_start_idx != target_clip.start_word_idx
                        or new_end_idx != target_clip.end_word_idx
                        or trimmed_words[0].start != target_clip.start
                        or trimmed_words[-1].end != target_clip.end
                    )
                    if trim_changed:
                        clip_updates.update(
                            {
                                "start_word_idx": new_start_idx,
                                "end_word_idx": new_end_idx,
                                "start": trimmed_words[0].start,
                                "end": trimmed_words[-1].end,
                                "words": trimmed_words,
                                "transcript_text": " ".join(w.word for w in trimmed_words),
                                "keep_intervals": [],
                            }
                        )
                        target_render_modified = True

            # 3. Editorial metadata updates
            if updates.get("title") is not None:
                clip_updates["title"] = str(updates["title"]).strip()
            if updates.get("description") is not None:
                clip_updates["description"] = str(updates["description"]).strip()
            if updates.get("hashtags") is not None:
                clip_updates["hashtags"] = _normalize_hashtags(updates["hashtags"])
            if updates.get("hook_banner") is not None:
                banner = str(updates["hook_banner"]).strip()
                prev_banner = target_clip.hook_banner or target_clip.hook_line
                if banner != target_clip.hook_banner or banner != target_clip.hook_line:
                    clip_updates["hook_banner"] = banner
                    clip_updates["hook_line"] = banner
                if banner != prev_banner:
                    target_render_modified = True
            if updates.get("emphasis_words") is not None:
                new_emphasis = [
                    str(w).strip() for w in updates["emphasis_words"] if str(w).strip()
                ]
                if new_emphasis != list(target_clip.emphasis_words):
                    clip_updates["emphasis_words"] = new_emphasis
                    target_render_modified = True

            if clip_updates:
                target_clip = target_clip.model_copy(update=clip_updates)
                candidates[clip_idx] = target_clip

            # 4. UI / render configuration toggles
            ui_updates: dict[str, Any] = {}
            cand_ui_updates: dict[str, Any] = {}
            if updates.get("selected") is not None:
                new_selected = bool(updates["selected"])
                if new_selected != ui_state.selected:
                    ui_updates["selected"] = new_selected
            for bool_key in (
                "jump_cuts_enabled",
                "broll_enabled",
                "captions_enabled",
            ):
                if updates.get(bool_key) is not None:
                    new_val = bool(updates[bool_key])
                    if new_val != getattr(ui_state, bool_key):
                        ui_updates[bool_key] = new_val
                        target_render_modified = True
            for clip_bool_key in (
                "punch_zoom_enabled",
                "profanity_bleep_enabled",
                "micro_sfx_enabled",
                "color_polish_enabled",
                "progress_bar_enabled",
                "seamless_loop_enabled",
            ):
                if updates.get(clip_bool_key) is not None:
                    new_val = bool(updates[clip_bool_key])
                    if new_val != getattr(ui_state, clip_bool_key):
                        ui_updates[clip_bool_key] = new_val
                        cand_ui_updates[clip_bool_key] = new_val
                        target_render_modified = True
            if updates.get("export_quality") is not None:
                quality = str(updates["export_quality"]).strip()
                if quality not in _VALID_EXPORT_QUALITIES:
                    valid_qualities = sorted(_VALID_EXPORT_QUALITIES)
                    raise JobValidationError(
                        f"Invalid export_quality {quality!r}; expected one of {valid_qualities}"
                    )
                if quality != ui_state.export_quality:
                    ui_updates["export_quality"] = quality
                    cand_ui_updates["export_quality"] = quality
                    target_render_modified = True
            if updates.get("aspect_ratio") is not None:
                ratio = str(updates["aspect_ratio"]).strip()
                if ratio not in _VALID_ASPECT_RATIOS:
                    valid_ratios = sorted(_VALID_ASPECT_RATIOS)
                    raise JobValidationError(
                        f"Invalid aspect_ratio {ratio!r}; expected one of {valid_ratios}"
                    )
                if ratio != ui_state.aspect_ratio:
                    ui_updates["aspect_ratio"] = ratio
                    cand_ui_updates["aspect_ratio"] = ratio
                    target_render_modified = True
            if "retention_background" in updates:
                new_bg = validate_background_filename(
                    updates["retention_background"],
                    backgrounds_dir=self.backgrounds_dir,
                )
                if new_bg != ui_state.retention_background:
                    ui_updates["retention_background"] = new_bg
                    cand_ui_updates["retention_background"] = new_bg
                    target_render_modified = True
            if updates.get("layout_mode") is not None:
                mode = str(updates["layout_mode"]).strip()
                if mode not in _VALID_LAYOUT_MODES:
                    valid_modes = sorted(_VALID_LAYOUT_MODES)
                    raise JobValidationError(
                        f"Invalid layout_mode {mode!r}; expected one of {valid_modes}"
                    )
                if mode != ui_state.layout_mode:
                    ui_updates["layout_mode"] = mode
                    target_render_modified = True
            if updates.get("preset") is not None:
                preset_val = str(updates["preset"]).strip()
                if (
                    not preset_val
                    or "/" in preset_val
                    or "\\" in preset_val
                    or ".." in preset_val
                ):
                    raise JobValidationError("Invalid preset name.")
                if preset_val != ui_state.preset:
                    ui_updates["preset"] = preset_val
                    target_render_modified = True
            if "music_file" in updates:
                new_music_file = validate_music_filename(
                    updates["music_file"], music_dir=self.music_dir
                )
                if new_music_file != ui_state.music_file:
                    ui_updates["music_file"] = new_music_file
                    target_render_modified = True
            if "music_volume" in updates:
                raw_vol = updates["music_volume"]
                if raw_vol is None or isinstance(raw_vol, bool):
                    raise JobValidationError("music_volume must be a number between 0.0 and 0.5.")
                try:
                    vol = float(raw_vol)
                except (TypeError, ValueError) as exc:
                    raise JobValidationError(
                        "music_volume must be a number between 0.0 and 0.5."
                    ) from exc
                if not math.isfinite(vol) or vol < 0.0 or vol > _MAX_CLIP_MUSIC_VOLUME:
                    raise JobValidationError("music_volume must be between 0.0 and 0.5.")
                if abs(vol - ui_state.music_volume) > 1e-9:
                    ui_updates["music_volume"] = vol
                    target_render_modified = True
            if "custom_audio_mode" in updates:
                if updates["custom_audio_mode"] is None:
                    raise JobValidationError("custom_audio_mode must be 'replace' or 'mix'.")
                new_audio_mode = normalize_custom_audio_mode(updates["custom_audio_mode"])
                if new_audio_mode != ui_state.custom_audio_mode:
                    ui_updates["custom_audio_mode"] = new_audio_mode
                    cand_ui_updates["custom_audio_mode"] = new_audio_mode
                    target_render_modified = True
            if "custom_audio_volume" in updates:
                raw_audio_vol = updates["custom_audio_volume"]
                if raw_audio_vol is None:
                    raise JobValidationError(
                        "custom_audio_volume must be a number between 0.0 and 2.0."
                    )
                new_audio_vol = normalize_custom_audio_volume(raw_audio_vol)
                if abs(new_audio_vol - ui_state.custom_audio_volume) > 1e-9:
                    ui_updates["custom_audio_volume"] = new_audio_vol
                    cand_ui_updates["custom_audio_volume"] = new_audio_vol
                    target_render_modified = True

            if cand_ui_updates:
                target_clip = target_clip.model_copy(update=cand_ui_updates)
                candidates[clip_idx] = target_clip

            if target_render_modified and _is_clip_rendered(ui_state):
                ui_updates["needs_rerender"] = True

            if ui_updates:
                ui_state = ui_state.model_copy(update=ui_updates)

            new_states[clip_id] = ui_state

            # Rebuild via AnalyzeResult immutably so domain contracts remain frozen
            updated_analyze = record.to_analyze_result().model_copy(
                update={"transcript": transcript, "candidates": candidates}
            )
            updated_record = record.model_copy(
                update={
                    "transcript": updated_analyze.transcript,
                    "candidates": updated_analyze.candidates,
                    "clip_states": new_states,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            clip_payload = updated_record.clip_to_dict(target_clip)
            event_payload: dict[str, Any] = {
                "job_id": job_id,
                "clip_id": clip_id,
                "clip": clip_payload,
            }
            if word_edits:
                event_payload["transcript"] = updated_record.to_public_dict()["transcript"]

        self._publish(job_id, "clip_updated", event_payload)
        return clip_payload

    def queue_render(
        self,
        job_id: str,
        clip_ids: Sequence[str] | None = None,
    ) -> tuple[list[str], JobRecord]:
        """Queue specific or selected clips on the parallel render worker pool."""
        with self._lock:
            record = self.get_job(job_id)
            if record.status in {"queued", "running"} and not record.candidates:
                raise JobValidationError("Job analysis is still running.")

            by_id = {c.clip_id: c for c in record.candidates}
            if clip_ids is not None:
                target_ids: list[str] = []
                seen: set[str] = set()
                for cid in clip_ids:
                    if cid not in by_id:
                        raise JobValidationError(f"Unknown clip_id: {cid}")
                    if cid not in seen:
                        seen.add(cid)
                        target_ids.append(cid)
            else:
                target_ids = [
                    c.clip_id
                    for c in record.sorted_candidates()
                    if record.clip_states.get(c.clip_id, ClipUIState()).selected
                ]

            if not target_ids:
                raise JobValidationError("No clips selected for rendering.")

            new_states = dict(record.clip_states)
            for cid in target_ids:
                prev_state = new_states.get(cid, self._default_clip_ui_state(by_id[cid]))
                new_states[cid] = prev_state.model_copy(
                    update={
                        "render_status": "queued",
                        "render_progress": 0,
                        "render_error": None,
                    }
                )

            updated_record = record.model_copy(
                update={
                    "clip_states": new_states,
                    "max_parallel_jobs": self.max_parallel_jobs,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            active_parallel_renders, queued_renders, _ = updated_record.render_counts()
            queued_events = [
                (cid, updated_record.clip_to_dict(by_id[cid])) for cid in target_ids
            ]

        for cid, clip_dict in queued_events:
            event_payload = {
                "job_id": job_id,
                "clip_id": cid,
                "render_status": "queued",
                "render_progress": 0,
                "render_error": None,
                "render_result": clip_dict["render_result"],
                "clip": clip_dict,
                "active_parallel_renders": active_parallel_renders,
                "queued_renders": queued_renders,
                "max_parallel_jobs": self.max_parallel_jobs,
            }
            self._publish(job_id, "clip_progress", event_payload)
            self._publish(job_id, "clip_render_progress", event_payload)

        self._render_batch_executor.submit(self._run_render_batch, job_id, target_ids)
        return target_ids, updated_record

    def _update_clip_render_state_with_counts(
        self,
        job_id: str,
        clip_id: str,
        *,
        candidate_cover_path: str | None = None,
        **state_updates: Any,
    ) -> tuple[dict[str, Any], int, int]:
        with self._lock:
            record = self.get_job(job_id)
            clip_idx = next(
                (i for i, c in enumerate(record.candidates) if c.clip_id == clip_id),
                None,
            )
            if clip_idx is None:
                raise ClipNotFoundError(f"Clip {clip_id!r} not found in job {job_id!r}")
            candidates = list(record.candidates)
            clip = candidates[clip_idx]
            if candidate_cover_path is not None:
                clip = clip.model_copy(update={"cover_image_path": candidate_cover_path})
                candidates[clip_idx] = clip
            new_states = dict(record.clip_states)
            prev = new_states.get(clip_id, self._default_clip_ui_state())
            new_states[clip_id] = prev.model_copy(update=state_updates)
            updated_record = record.model_copy(
                update={
                    "candidates": candidates,
                    "clip_states": new_states,
                    "max_parallel_jobs": self.max_parallel_jobs,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            active_parallel_renders, queued_renders, _ = updated_record.render_counts()
            return (
                updated_record.clip_to_dict(clip),
                active_parallel_renders,
                queued_renders,
            )

    def _update_clip_render_state(
        self,
        job_id: str,
        clip_id: str,
        **state_updates: Any,
    ) -> dict[str, Any]:
        clip_dict, _, _ = self._update_clip_render_state_with_counts(
            job_id,
            clip_id,
            **state_updates,
        )
        return clip_dict

    def _resolve_clip_brand_kit(self, preset_name: str) -> BrandKit | str:
        try:
            return load_brand_preset(preset_name, presets_dir=self.presets_dir)
        except FileNotFoundError:
            if self.presets_dir != DEFAULT_PRESETS_DIR:
                try:
                    return load_brand_preset(preset_name, presets_dir=DEFAULT_PRESETS_DIR)
                except FileNotFoundError:
                    pass
            return preset_name

    def _resolve_media_library_file(
        self,
        filename: str | None,
        *,
        root_dir: Path,
        validator: Callable[..., str | None],
        label: str,
        **validator_kwargs: Any,
    ) -> str | None:
        cleaned = validator(filename, **validator_kwargs)
        if cleaned is None:
            return None
        resolved_root = root_dir.resolve()
        target = (resolved_root / cleaned).resolve()
        if target.parent != resolved_root or not target.is_file() or target.stat().st_size <= 0:
            raise FileNotFoundError(f"Configured {label} file not found: {cleaned}")
        return str(target)

    def _resolve_clip_music_track(self, music_file: str | None) -> str | None:
        return self._resolve_media_library_file(
            music_file,
            root_dir=self.music_dir,
            validator=validate_music_filename,
            label="background music",
            music_dir=self.music_dir,
        )

    def _resolve_clip_background_file(self, retention_background: str | None) -> str | None:
        return self._resolve_media_library_file(
            retention_background,
            root_dir=self.backgrounds_dir,
            validator=validate_background_filename,
            label="retention background",
            backgrounds_dir=self.backgrounds_dir,
        )

    def _render_single_clip(self, job_id: str, clip_id: str) -> bool:
        if self._closed:
            return False
        try:
            rendering_clip, active_renders, queued_renders = (
                self._update_clip_render_state_with_counts(
                    job_id,
                    clip_id,
                    render_status="rendering",
                    render_progress=25,
                    render_error=None,
                )
            )
            progress_payload = {
                "job_id": job_id,
                "clip_id": clip_id,
                "render_status": "rendering",
                "render_progress": 25,
                "render_error": None,
                "render_result": rendering_clip["render_result"],
                "clip": rendering_clip,
                "active_parallel_renders": active_renders,
                "queued_renders": queued_renders,
                "max_parallel_jobs": self.max_parallel_jobs,
            }
            self._publish(job_id, "clip_progress", progress_payload)
            self._publish(job_id, "clip_render_progress", progress_payload)

            with self._lock:
                record = self.get_job(job_id)
                clip_obj = next((c for c in record.candidates if c.clip_id == clip_id), None)
                clip_state = record.clip_states.get(
                    clip_id, self._default_clip_ui_state(clip_obj)
                )
                analyze_result = record.to_analyze_result()

            if not clip_state.broll_enabled:
                updated_cands = [
                    c.model_copy(update={"broll_cues": []}) if c.clip_id == clip_id else c
                    for c in analyze_result.candidates
                ]
                analyze_result = analyze_result.model_copy(
                    update={"candidates": updated_cands}
                )

            effective_settings = self._effective_job_settings(record)
            if clip_state.aspect_ratio != "9:16":
                target_w, target_h = resolve_aspect_dimensions(
                    clip_state.aspect_ratio,
                    render_config=effective_settings.render,
                )
                effective_render = effective_settings.render.model_copy(
                    update={"target_width": target_w, "target_height": target_h}
                )
                effective_settings = effective_settings.model_copy(
                    update={"render": effective_render}
                )

            resolved_music_track = self._resolve_clip_music_track(clip_state.music_file)
            resolved_retention_bg = self._resolve_clip_background_file(
                clip_state.retention_background
            )
            base_kit = self._resolve_clip_brand_kit(clip_state.preset)
            brand_kit = pipeline_mod.resolve_brand_kit(
                base_kit,
                settings=effective_settings,
                music_track=resolved_music_track,
                music_volume=clip_state.music_volume,
                override_music=True,
            )
            results = self._invoke_render_selected(
                analyze_result=analyze_result,
                clip_id=clip_id,
                brand_kit=brand_kit,
                clip_state=clip_state,
                settings=effective_settings,
                music_track=resolved_music_track,
                music_volume=clip_state.music_volume,
                retention_background=resolved_retention_bg,
            )
            if not results:
                raise RuntimeError(f"render_selected produced no output for {clip_id}")

            res: RenderResult = results[0]
            file_size = res.file_size_bytes
            if file_size <= 0 and Path(res.output_path).is_file():
                file_size = Path(res.output_path).stat().st_size

            resolved_cover = res.cover_image_path or clip_state.cover_image_path
            rr_info = ClipRenderResultInfo(
                output_path=res.output_path,
                duration_sec=res.duration_sec,
                encoder_used=res.encoder_used,
                file_size_bytes=file_size,
                video_url=f"/api/jobs/{job_id}/clips/{clip_id}/video",
                cover_image_path=resolved_cover,
            )
            done_clip, active_renders, queued_renders = (
                self._update_clip_render_state_with_counts(
                    job_id,
                    clip_id,
                    candidate_cover_path=resolved_cover if res.cover_image_path else None,
                    render_status="rendered",
                    render_progress=100,
                    render_error=None,
                    render_result=rr_info,
                    cover_image_path=resolved_cover,
                    needs_rerender=False,
                )
            )
            rendered_payload = {
                "job_id": job_id,
                "clip_id": clip_id,
                "render_status": "rendered",
                "render_progress": 100,
                "render_error": None,
                "render_result": done_clip["render_result"],
                "clip": done_clip,
                "active_parallel_renders": active_renders,
                "queued_renders": queued_renders,
                "max_parallel_jobs": self.max_parallel_jobs,
            }
            self._publish(job_id, "clip_progress", rendered_payload)
            self._publish(job_id, "clip_rendered", rendered_payload)
            return True
        except Exception as exc:
            logger.exception("Render failed for job %s clip %s", job_id, clip_id)
            try:
                failed_clip, active_renders, queued_renders = (
                    self._update_clip_render_state_with_counts(
                        job_id,
                        clip_id,
                        render_status="failed",
                        render_progress=0,
                        render_error=str(exc),
                    )
                )
                failed_payload = {
                    "job_id": job_id,
                    "clip_id": clip_id,
                    "render_status": "failed",
                    "render_progress": 0,
                    "render_error": str(exc),
                    "render_result": failed_clip["render_result"],
                    "clip": failed_clip,
                    "active_parallel_renders": active_renders,
                    "queued_renders": queued_renders,
                    "max_parallel_jobs": self.max_parallel_jobs,
                }
                self._publish(job_id, "clip_progress", failed_payload)
                self._publish(job_id, "clip_render_failed", failed_payload)
            except Exception:
                logger.exception("Failed persisting clip error for %s/%s", job_id, clip_id)
            return False

    def _run_render_batch(self, job_id: str, clip_ids: list[str]) -> None:
        if self._closed:
            return
        rendered_count = 0
        failed_count = 0

        futures = [
            self._render_executor.submit(self._render_single_clip, job_id, cid)
            for cid in clip_ids
        ]
        for fut in as_completed(futures):
            if self._closed:
                return
            try:
                if fut.result():
                    rendered_count += 1
                else:
                    failed_count += 1
            except CancelledError:
                return
            except Exception:
                logger.exception("Unexpected render future exception for job %s", job_id)
                failed_count += 1

        if self._closed:
            return
        try:
            final_job = self.get_job(job_id).to_public_dict()
        except JobNotFoundError:
            return
        self._publish(
            job_id,
            "render_complete",
            {
                "job_id": job_id,
                "clip_ids": clip_ids,
                "rendered_count": rendered_count,
                "failed_count": failed_count,
                "active_parallel_renders": final_job["active_parallel_renders"],
                "queued_renders": final_job["queued_renders"],
                "max_parallel_jobs": self.max_parallel_jobs,
                "job": final_job,
            },
        )

    def _invoke_render_selected(
        self,
        *,
        analyze_result: AnalyzeResult,
        clip_id: str,
        brand_kit: BrandKit | str,
        clip_state: ClipUIState,
        settings: AppSettings | None = None,
        music_track: str | None = None,
        music_volume: float | None = None,
        retention_background: str | None = None,
    ) -> list[RenderResult]:
        effective_settings = settings if settings is not None else self.settings
        effective_retention_bg = (
            retention_background
            if retention_background is not None
            else clip_state.retention_background
        )
        synced_candidates = [
            c.model_copy(
                update={
                    "aspect_ratio": clip_state.aspect_ratio,
                    "retention_background": effective_retention_bg,
                    "punch_zoom_enabled": clip_state.punch_zoom_enabled,
                    "profanity_bleep_enabled": clip_state.profanity_bleep_enabled,
                    "micro_sfx_enabled": clip_state.micro_sfx_enabled,
                    "color_polish_enabled": clip_state.color_polish_enabled,
                    "progress_bar_enabled": clip_state.progress_bar_enabled,
                    "seamless_loop_enabled": clip_state.seamless_loop_enabled,
                    "export_quality": clip_state.export_quality,
                    "custom_audio_path": clip_state.custom_audio_path,
                    "custom_audio_name": clip_state.custom_audio_name,
                    "custom_audio_mode": clip_state.custom_audio_mode,
                    "custom_audio_volume": clip_state.custom_audio_volume,
                    "keep_intervals": (
                        [KeepInterval(start=c.start, end=c.end)]
                        if clip_state.custom_audio_path and c.end > c.start
                        else c.keep_intervals
                    ),
                }
            )
            if c.clip_id == clip_id
            else c
            for c in analyze_result.candidates
        ]
        synced_analyze = analyze_result.model_copy(update={"candidates": synced_candidates})
        render_kwargs: dict[str, Any] = {
            "clip_ids": [clip_id],
            "brand_kit": brand_kit,
            "settings": effective_settings,
            "jump_cuts_enabled": clip_state.jump_cuts_enabled,
            "burn_captions": clip_state.captions_enabled,
            "music_track": music_track,
            "music_volume": music_volume,
            "layout_mode": clip_state.layout_mode,
            "aspect_ratio": clip_state.aspect_ratio,
            "retention_background": effective_retention_bg,
            "punch_zoom_enabled": clip_state.punch_zoom_enabled,
            "profanity_bleep_enabled": clip_state.profanity_bleep_enabled,
            "micro_sfx_enabled": clip_state.micro_sfx_enabled,
            "color_polish_enabled": clip_state.color_polish_enabled,
            "progress_bar_enabled": clip_state.progress_bar_enabled,
            "seamless_loop_enabled": clip_state.seamless_loop_enabled,
            "export_quality": clip_state.export_quality,
            "custom_audio_path": clip_state.custom_audio_path,
            "custom_audio_mode": clip_state.custom_audio_mode,
            "custom_audio_volume": clip_state.custom_audio_volume,
        }
        return pipeline_mod.render_selected(synced_analyze, **render_kwargs)

    def _resolve_clip_words_and_keeps(
        self,
        record: JobRecord,
        clip: ClipCandidate,
        state: ClipUIState,
    ) -> tuple[list[WordToken], list[KeepInterval]]:
        """Resolve source-time ``WordToken`` list and active ``KeepInterval`` segments."""
        has_custom_audio = bool(state.custom_audio_path or clip.custom_audio_path)
        clip_words = list(clip.words)
        if not has_custom_audio:
            if (
                not clip_words
                and clip.start_word_idx is not None
                and clip.end_word_idx is not None
                and 0 <= clip.start_word_idx <= clip.end_word_idx < len(record.transcript.words)
            ):
                clip_words = list(
                    record.transcript.words[clip.start_word_idx : clip.end_word_idx + 1]
                )
            if not clip_words and record.transcript.words and clip.end > clip.start:
                clip_words = [
                    w
                    for w in record.transcript.words
                    if w.end > clip.start and w.start < clip.end
                ]

        if clip.end <= clip.start:
            effective_keeps: list[KeepInterval] = []
        elif has_custom_audio:
            effective_keeps = [KeepInterval(start=clip.start, end=clip.end)]
        elif state.jump_cuts_enabled:
            effective_keeps = _resolve_effective_keeps(
                clip,
                clip_words,
                min_silence_sec=record.jump_cut_min_silence_sec,
                breath_buffer_sec=record.jump_cut_padding_sec,
            )
        else:
            effective_keeps = [KeepInterval(start=clip.start, end=clip.end)]
        return clip_words, effective_keeps

    @staticmethod
    def _clip_export_filename(record: JobRecord, clip: ClipCandidate, ext: str) -> str:
        raw_stem = clip.title or record.title or record.job_id
        safe_stem = _sanitize_id(raw_stem, "clip")
        safe_clip = _sanitize_id(clip.clip_id, "clip")
        return f"{safe_stem}_{safe_clip}.{ext.lstrip('.')}"

    def export_clip_subtitles(
        self,
        job_id: str,
        clip_id: str,
        fmt: str = "srt",
    ) -> tuple[str, str]:
        """Generate ``.srt`` or ``.ass`` subtitles for a clip using its current timeline."""
        normalized_fmt = fmt.strip().lower()
        if normalized_fmt not in {"srt", "ass"}:
            raise JobValidationError(
                f"Unsupported subtitle format {fmt!r}; expected 'srt' or 'ass'."
            )

        record, clip, state = self.get_clip_and_state(job_id, clip_id)
        clip_words, effective_keeps = self._resolve_clip_words_and_keeps(record, clip, state)
        mapper = TimelineMapper(effective_keeps) if effective_keeps else None
        clip_duration_sec = mapper.output_duration if mapper is not None else 0.0
        export_words = clip_words if effective_keeps else []

        resolved_kit = self._resolve_clip_brand_kit(state.preset)
        brand_kit = BrandKit() if isinstance(resolved_kit, str) else resolved_kit

        if normalized_fmt == "ass":
            ass_kit = brand_kit.model_copy(update={"captions_enabled": True})
            content = build_ass_document(
                export_words,
                brand_kit=ass_kit,
                clip=clip,
                emphasis_words=clip.emphasis_words,
                hook_text=clip.hook_banner or clip.hook_line,
                timeline_mapper=mapper,
                clip_duration_sec=clip_duration_sec,
                aspect_ratio=state.aspect_ratio,
            )
        else:
            content = build_srt_document(
                export_words,
                brand_kit=brand_kit,
                clip=clip,
                timeline_mapper=mapper,
            )

        return content, self._clip_export_filename(record, clip, normalized_fmt)

    def export_clip_fcpxml(
        self,
        job_id: str,
        clip_id: str,
    ) -> tuple[str, str]:
        """Generate a DaVinci Resolve / Final Cut Pro ``.fcpxml`` XML document for a clip."""
        record, clip, state = self.get_clip_and_state(job_id, clip_id)
        clip_words, effective_keeps = self._resolve_clip_words_and_keeps(record, clip, state)
        effective_settings = self._effective_job_settings(record)
        broll_cues = list(clip.broll_cues) if state.broll_enabled else []
        source_duration = (
            float(record.transcript.duration_sec)
            if record.transcript.duration_sec and record.transcript.duration_sec > 0
            else None
        )
        content = build_fcpxml_document(
            clip,
            source_path=record.source_path or "",
            source_url=record.source_url,
            keep_intervals=effective_keeps,
            words=clip_words,
            broll_cues=broll_cues,
            aspect_ratio=state.aspect_ratio,
            fps=effective_settings.render.fps,
            source_duration_sec=source_duration,
        )
        return content, self._clip_export_filename(record, clip, "fcpxml")

    def translate_clip_words(
        self,
        job_id: str,
        clip_id: str,
        *,
        target_language: str | None = None,
        revert: bool = False,
        provider: Any | None = None,
    ) -> dict[str, Any]:
        """Translate a clip's words/title/hook or revert back to the preserved original."""
        if revert:
            with self._lock:
                record, clip, prev_state = self.get_clip_and_state(job_id, clip_id)
                if clip.translated_language is None:
                    return record.clip_to_dict(clip)
                reverted_clip = revert_clip_translation(clip)
                candidates = [
                    reverted_clip if c.clip_id == clip_id else c for c in record.candidates
                ]
                new_states = dict(record.clip_states)
                ui_updates: dict[str, Any] = {"translated_language": None}
                if _is_clip_rendered(prev_state):
                    ui_updates["needs_rerender"] = True
                new_states[clip_id] = prev_state.model_copy(update=ui_updates)
                updated_analyze = record.to_analyze_result().model_copy(
                    update={"candidates": candidates}
                )
                updated_record = record.model_copy(
                    update={
                        "candidates": updated_analyze.candidates,
                        "clip_states": new_states,
                    }
                )
                self._jobs[job_id] = updated_record
                self._persist_job(updated_record)
                clip_dict = updated_record.clip_to_dict(reverted_clip)

            self._publish(
                job_id,
                "clip_updated",
                {"job_id": job_id, "clip_id": clip_id, "clip": clip_dict},
            )
            return clip_dict

        if target_language is None or not str(target_language).strip():
            raise JobValidationError("target_language is required unless revert=true.")
        canonical_lang = normalize_target_language(str(target_language))

        with self._lock:
            record, clip, prev_state = self.get_clip_and_state(job_id, clip_id)
            clip_words, _ = self._resolve_clip_words_and_keeps(record, clip, prev_state)
            effective_settings = self._effective_job_settings(record)

        if clip.translated_language is not None:
            source_words = list(clip.original_words) if clip.original_words else clip_words
            source_clip = revert_clip_translation(clip)
        else:
            source_words = clip_words
            source_clip = clip

        translation = translate_clip(
            source_clip,
            canonical_lang,
            words=source_words,
            config=effective_settings,
            provider=provider,
        )

        with self._lock:
            record, latest_clip, latest_state = self.get_clip_and_state(job_id, clip_id)
            latest_for_apply = (
                latest_clip
                if (latest_clip.translated_language is not None or latest_clip.words)
                else latest_clip.model_copy(update={"words": source_words})
            )
            translated_clip = apply_translation_to_clip(latest_for_apply, translation)
            candidates = [
                translated_clip if c.clip_id == clip_id else c for c in record.candidates
            ]
            new_states = dict(record.clip_states)
            ui_updates = {"translated_language": translated_clip.translated_language}
            if _is_clip_rendered(latest_state):
                ui_updates["needs_rerender"] = True
            new_states[clip_id] = latest_state.model_copy(update=ui_updates)
            updated_analyze = record.to_analyze_result().model_copy(
                update={"candidates": candidates}
            )
            updated_record = record.model_copy(
                update={
                    "candidates": updated_analyze.candidates,
                    "clip_states": new_states,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            clip_dict = updated_record.clip_to_dict(translated_clip)

        self._publish(
            job_id,
            "clip_updated",
            {"job_id": job_id, "clip_id": clip_id, "clip": clip_dict},
        )
        return clip_dict

    def extract_clip_cover(
        self,
        job_id: str,
        clip_id: str,
        *,
        include_hook_banner: bool = True,
        hook_text: str | None = None,
        sample_fps: float = DEFAULT_COVER_SAMPLE_FPS,
        max_samples: int = DEFAULT_COVER_MAX_SAMPLES,
    ) -> tuple[CoverExtractionResult, dict[str, Any]]:
        """Extract the highest-scoring cover ``.jpg`` frame for a clip and persist its path."""
        with self._lock:
            record, clip, prev_state = self.get_clip_and_state(job_id, clip_id)

            rendered_path = (
                Path(prev_state.render_result.output_path)
                if prev_state.render_result is not None and prev_state.render_result.output_path
                else None
            )
            if rendered_path is not None and rendered_path.is_file():
                video_path = rendered_path
                output_path = rendered_path.with_suffix(".cover.jpg")
                start_sec: float | None = 0.0
                end_sec: float | None = None
            elif record.source_path and Path(record.source_path).is_file():
                video_path = Path(record.source_path)
                cover_dir = self.jobs_dir / "covers" / _sanitize_id(job_id, "job")
                safe_clip = _sanitize_id(clip.clip_id, "clip")
                output_path = cover_dir / f"{safe_clip}.cover.jpg"
                start_sec = clip.start if clip.end > clip.start else None
                end_sec = clip.end if clip.end > clip.start else None
            else:
                raise JobValidationError(
                    "Clip has not been rendered yet and no local source video is available."
                )

            resolved_hook: str | None = None
            if include_hook_banner:
                candidate_hook = (
                    hook_text
                    if hook_text is not None
                    else (clip.hook_banner or clip.hook_line or clip.title)
                )
                cleaned_hook = str(candidate_hook or "").strip()
                resolved_hook = cleaned_hook or None

            resolved_kit = self._resolve_clip_brand_kit(prev_state.preset)
            brand_kit = None if isinstance(resolved_kit, str) else resolved_kit

        extraction = extract_cover_frame(
            video_path,
            output_path=output_path,
            hook_text=resolved_hook,
            start_sec=start_sec,
            end_sec=end_sec,
            sample_fps=sample_fps,
            max_samples=max_samples,
            model_path=None,
            brand_kit=brand_kit,
        )

        with self._lock:
            record, latest_clip, latest_state = self.get_clip_and_state(job_id, clip_id)
            updated_clip = latest_clip.model_copy(
                update={"cover_image_path": extraction.output_path}
            )
            candidates = [
                updated_clip if c.clip_id == clip_id else c for c in record.candidates
            ]
            state_updates: dict[str, Any] = {"cover_image_path": extraction.output_path}
            if latest_state.render_result is not None:
                state_updates["render_result"] = latest_state.render_result.model_copy(
                    update={"cover_image_path": extraction.output_path}
                )
            new_states = dict(record.clip_states)
            new_states[clip_id] = latest_state.model_copy(update=state_updates)
            updated_analyze = record.to_analyze_result().model_copy(
                update={"candidates": candidates}
            )
            updated_record = record.model_copy(
                update={
                    "candidates": updated_analyze.candidates,
                    "clip_states": new_states,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            clip_dict = updated_record.clip_to_dict(updated_clip)

        self._publish(
            job_id,
            "clip_updated",
            {"job_id": job_id, "clip_id": clip_id, "clip": clip_dict},
        )
        return extraction, clip_dict

    def get_clip_cover_path(self, job_id: str, clip_id: str) -> Path:
        """Resolve an existing extracted cover ``.jpg`` path for ``(job_id, clip_id)``."""
        _, clip, state = self.get_clip_and_state(job_id, clip_id)
        raw_path = (
            state.cover_image_path
            or (
                state.render_result.cover_image_path
                if state.render_result is not None
                else None
            )
            or clip.cover_image_path
        )
        if not raw_path:
            raise JobValidationError("Cover image has not been extracted for this clip yet.")
        cover_path = Path(raw_path)
        if not cover_path.is_file():
            raise FileNotFoundError(f"Cover image file not found: {cover_path}")
        return cover_path

    def get_clip_and_state(
        self, job_id: str, clip_id: str
    ) -> tuple[JobRecord, ClipCandidate, ClipUIState]:
        """Return ``(JobRecord, ClipCandidate, ClipUIState)`` or raise 404 errors."""
        record = self.get_job(job_id)
        clip = next((c for c in record.candidates if c.clip_id == clip_id), None)
        if clip is None:
            raise ClipNotFoundError(f"Clip {clip_id!r} not found in job {job_id!r}")
        state = record.clip_states.get(clip_id, self._default_clip_ui_state(clip))
        return record, clip, state

    def _resolve_clip_custom_vocabulary(
        self,
        record: JobRecord,
        state: ClipUIState,
        effective_settings: AppSettings,
    ) -> list[str]:
        """Combine job, BrandKit preset, and settings vocabulary terms in order."""
        combined: list[str] = []
        seen: set[str] = set()
        resolved_kit = self._resolve_clip_brand_kit(state.preset)
        kit_vocab: Sequence[str] = (
            resolved_kit.custom_vocabulary if isinstance(resolved_kit, BrandKit) else ()
        )
        for source_seq in (
            record.custom_vocabulary,
            kit_vocab,
            effective_settings.transcription.custom_vocabulary,
        ):
            for term in source_seq:
                cleaned = " ".join(str(term).split())
                if not cleaned:
                    continue
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    combined.append(cleaned)
        return combined

    def attach_clip_audio(
        self,
        job_id: str,
        clip_id: str,
        audio_path: Path | str,
        *,
        audio_name: str | None = None,
        audio_mode: CustomAudioMode = "replace",
        audio_volume: float = 1.0,
        transcription_client: Any | None = None,
    ) -> dict[str, Any]:
        """Attach an imported audio track to a clip, transcribe via Groq, and align subtitles."""
        resolved_mode = normalize_custom_audio_mode(audio_mode)
        resolved_volume = normalize_custom_audio_volume(audio_volume)
        raw_audio = str(audio_path or "").strip()
        if not raw_audio:
            raise JobValidationError("audio_path must be a non-empty file path.")
        candidate_path = Path(raw_audio)
        if candidate_path.suffix.lower() not in ALLOWED_IMPORTED_AUDIO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_IMPORTED_AUDIO_EXTENSIONS))
            raise JobValidationError(
                f"Unsupported imported audio format {candidate_path.suffix!r}; "
                f"expected one of: {allowed}."
            )
        if not candidate_path.is_file():
            raise FileNotFoundError(f"Imported audio file not found: {candidate_path}")
        resolved_path = candidate_path.resolve()
        resolved_audio_name = (
            str(audio_name).strip() or resolved_path.name
            if audio_name is not None
            else resolved_path.name
        )

        with self._lock:
            record, clip, prev_state = self.get_clip_and_state(job_id, clip_id)
            effective_settings = self._effective_job_settings(record)
            vocab = self._resolve_clip_custom_vocabulary(record, prev_state, effective_settings)

        api_key = effective_settings.groq_api_key.strip() or (
            "mock-groq-key" if transcription_client is not None else ""
        )
        audio_work_dir = (
            self.downloads_dir
            / _sanitize_id(job_id, "job")
            / "clip_audio"
            / _sanitize_id(clip_id, "clip")
        )
        imported_tx, imported_dur = transcribe_mod.transcribe_imported_audio(
            resolved_path,
            api_key,
            work_dir=audio_work_dir,
            source_id=f"{record.job_id}_{clip_id}_{resolved_path.stem}",
            settings=effective_settings,
            client=transcription_client,
            custom_vocabulary=vocab or None,
        )

        resolved_dur: float | None = None
        if (
            imported_dur is not None
            and math.isfinite(float(imported_dur))
            and float(imported_dur) > 0.0
        ):
            resolved_dur = round(float(imported_dur), 3)
        elif imported_tx.duration_sec > 0.0:
            resolved_dur = round(float(imported_tx.duration_sec), 3)

        with self._lock:
            record, latest_clip, latest_state = self.get_clip_and_state(job_id, clip_id)
            aligned_clip = pipeline_mod.align_imported_audio_words_to_clip(
                latest_clip,
                imported_tx.words,
                str(resolved_path),
                audio_name=resolved_audio_name,
                audio_mode=resolved_mode,
                audio_volume=resolved_volume,
            )
            aligned_clip = aligned_clip.model_copy(
                update={
                    "keep_intervals": [],
                    "translated_language": None,
                }
            )
            candidates = [
                aligned_clip if c.clip_id == clip_id else c for c in record.candidates
            ]
            state_updates: dict[str, Any] = {
                "custom_audio_path": aligned_clip.custom_audio_path,
                "custom_audio_name": aligned_clip.custom_audio_name,
                "custom_audio_mode": aligned_clip.custom_audio_mode,
                "custom_audio_volume": aligned_clip.custom_audio_volume,
                "custom_audio_duration_sec": resolved_dur,
                "translated_language": None,
            }
            if _is_clip_rendered(latest_state):
                state_updates["needs_rerender"] = True
            new_states = dict(record.clip_states)
            new_states[clip_id] = latest_state.model_copy(update=state_updates)
            updated_analyze = record.to_analyze_result().model_copy(
                update={"candidates": candidates}
            )
            updated_record = record.model_copy(
                update={
                    "candidates": updated_analyze.candidates,
                    "clip_states": new_states,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            clip_dict = updated_record.clip_to_dict(aligned_clip)

        self._publish(
            job_id,
            "clip_updated",
            {"job_id": job_id, "clip_id": clip_id, "clip": clip_dict},
        )
        return clip_dict

    def remove_clip_audio(self, job_id: str, clip_id: str) -> dict[str, Any]:
        """Detach imported clip audio, restore original words, and mark dirty if rendered."""
        with self._lock:
            record, clip, prev_state = self.get_clip_and_state(job_id, clip_id)
            if clip.custom_audio_path is None and prev_state.custom_audio_path is None:
                return record.clip_to_dict(clip)

            t_words = list(record.transcript.words)
            restored_words = list(clip.original_words)
            restored_start_idx: int | None = None
            restored_end_idx: int | None = None

            if t_words:
                if restored_words:
                    count = len(restored_words)
                    for i in range(len(t_words) - count + 1):
                        if all(
                            abs(t_words[i + k].start - restored_words[k].start) < 1e-4
                            and abs(t_words[i + k].end - restored_words[k].end) < 1e-4
                            for k in range(count)
                        ):
                            restored_start_idx = i
                            restored_end_idx = i + count - 1
                            restored_words = list(
                                t_words[restored_start_idx : restored_end_idx + 1]
                            )
                            break
                if restored_start_idx is None:
                    overlap_indices = [
                        i
                        for i, tw in enumerate(t_words)
                        if tw.end > clip.start and tw.start < clip.end
                    ]
                    if overlap_indices:
                        restored_start_idx = overlap_indices[0]
                        restored_end_idx = overlap_indices[-1]
                        if not restored_words:
                            restored_words = list(
                                t_words[restored_start_idx : restored_end_idx + 1]
                            )
            elif restored_words:
                restored_start_idx = 0
                restored_end_idx = len(restored_words) - 1

            restored_clip = clip.model_copy(
                update={
                    "custom_audio_path": None,
                    "custom_audio_name": None,
                    "custom_audio_mode": "replace",
                    "custom_audio_volume": 1.0,
                    "custom_audio_words": [],
                    "original_words": [],
                    "words": restored_words,
                    "start_word_idx": restored_start_idx,
                    "end_word_idx": restored_end_idx,
                    "transcript_text": " ".join(w.word for w in restored_words),
                    "keep_intervals": [],
                }
            )
            candidates = [
                restored_clip if c.clip_id == clip_id else c for c in record.candidates
            ]
            state_updates: dict[str, Any] = {
                "custom_audio_path": None,
                "custom_audio_name": None,
                "custom_audio_mode": "replace",
                "custom_audio_volume": 1.0,
                "custom_audio_duration_sec": None,
            }
            if _is_clip_rendered(prev_state):
                state_updates["needs_rerender"] = True
            new_states = dict(record.clip_states)
            new_states[clip_id] = prev_state.model_copy(update=state_updates)
            updated_analyze = record.to_analyze_result().model_copy(
                update={"candidates": candidates}
            )
            updated_record = record.model_copy(
                update={
                    "candidates": updated_analyze.candidates,
                    "clip_states": new_states,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            clip_dict = updated_record.clip_to_dict(restored_clip)

        self._publish(
            job_id,
            "clip_updated",
            {"job_id": job_id, "clip_id": clip_id, "clip": clip_dict},
        )
        return clip_dict

    def get_clip_audio_path(self, job_id: str, clip_id: str) -> Path:
        """Resolve an existing attached audio file path for ``(job_id, clip_id)``."""
        _, clip, state = self.get_clip_and_state(job_id, clip_id)
        raw_path = state.custom_audio_path or clip.custom_audio_path
        if not raw_path:
            raise JobValidationError("No imported audio track is attached to this clip.")
        audio_path = Path(raw_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Attached clip audio file not found: {audio_path}")
        return audio_path

    def get_clip_video_path(self, job_id: str, clip_id: str) -> Path:
        """Resolve an existing rendered MP4 path for ``(job_id, clip_id)``."""
        _, _, state = self.get_clip_and_state(job_id, clip_id)
        if state.render_result is None or not state.render_result.output_path:
            raise JobValidationError("Clip has not been rendered yet.")
        video_path = Path(state.render_result.output_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Rendered video file not found: {video_path}")
        return video_path

    def set_upload_state(
        self,
        job_id: str,
        clip_id: str,
        *,
        upload_status: Literal["idle", "uploading", "uploaded", "failed"],
        upload_result: dict[str, Any] | None = None,
        emit_event: bool = True,
    ) -> dict[str, Any]:
        """Persist upload status/result for a clip via immutable ``.model_copy()``."""
        with self._lock:
            record, clip, prev_state = self.get_clip_and_state(job_id, clip_id)
            new_states = dict(record.clip_states)
            new_states[clip_id] = prev_state.model_copy(
                update={
                    "upload_status": upload_status,
                    "upload_result": upload_result,
                }
            )
            updated_record = record.model_copy(update={"clip_states": new_states})
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            clip_dict = updated_record.clip_to_dict(clip)

        if emit_event:
            self._publish(
                job_id,
                "clip_updated",
                {"job_id": job_id, "clip_id": clip_id, "clip": clip_dict},
            )
        return clip_dict

    def generate_clip_hook_variants(
        self,
        job_id: str,
        clip_id: str,
        *,
        provider: Any | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Generate and persist 3 A/B hook variants for ``(job_id, clip_id)``."""
        with self._lock:
            record, clip, prev_state = self.get_clip_and_state(job_id, clip_id)
            clip_words, _ = self._resolve_clip_words_and_keeps(record, clip, prev_state)
            target_clip = clip if clip.words else clip.model_copy(update={"words": clip_words})
            effective_settings = self._effective_job_settings(record)

        from src.hook_variants import generate_hook_variants

        raw_variants = generate_hook_variants(
            target_clip,
            settings=effective_settings,
            provider=provider,
        )
        variants = _normalize_hook_variants(raw_variants)
        if not variants:
            raise JobValidationError("Hook variant generation returned no valid variants.")

        with self._lock:
            record, latest_clip, latest_state = self.get_clip_and_state(job_id, clip_id)
            updated_clip = latest_clip.model_copy(
                update={"hook_variants": tuple(dict(v) for v in variants)}
            )
            candidates = [
                updated_clip if c.clip_id == clip_id else c for c in record.candidates
            ]
            new_states = dict(record.clip_states)
            new_states[clip_id] = latest_state.model_copy(
                update={"hook_variants": [dict(v) for v in variants]}
            )
            updated_analyze = record.to_analyze_result().model_copy(
                update={"candidates": candidates}
            )
            updated_record = record.model_copy(
                update={
                    "candidates": updated_analyze.candidates,
                    "clip_states": new_states,
                    "max_parallel_jobs": self.max_parallel_jobs,
                }
            )
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            clip_dict = updated_record.clip_to_dict(updated_clip)

        self._publish(
            job_id,
            "clip_updated",
            {"job_id": job_id, "clip_id": clip_id, "clip": clip_dict},
        )
        return variants, clip_dict

    def build_export_zip(self, job_id: str) -> tuple[Path, str]:
        """Package selected rendered ``.mp4`` clips, ``.srt`` captions, and covers into a ZIP."""
        with self._lock:
            record = self.get_job(job_id)
            entries: list[tuple[ClipCandidate, ClipUIState, Path]] = []
            for clip in record.sorted_candidates():
                state = record.clip_states.get(clip.clip_id, self._default_clip_ui_state())
                if not state.selected or state.render_status != "rendered":
                    continue
                if state.render_result is None or not state.render_result.output_path:
                    continue
                mp4_path = Path(state.render_result.output_path)
                if not mp4_path.is_file():
                    continue
                entries.append((clip, state, mp4_path))

            if not entries:
                raise NoRenderedClipsError(
                    "No selected rendered clips exist for ZIP export."
                )

            subtitle_items: list[tuple[str, str, Path, Path | None]] = []
            used_stems: set[str] = set()
            for clip, state, mp4_path in entries:
                raw_stem = Path(self._clip_export_filename(record, clip, "mp4")).stem
                stem = raw_stem
                suffix_idx = 2
                while stem in used_stems:
                    stem = f"{raw_stem}_{suffix_idx}"
                    suffix_idx += 1
                used_stems.add(stem)

                srt_content, _ = self.export_clip_subtitles(job_id, clip.clip_id, fmt="srt")
                raw_cover = (
                    state.cover_image_path
                    or (
                        state.render_result.cover_image_path
                        if state.render_result is not None
                        else None
                    )
                    or clip.cover_image_path
                )
                cover_path = Path(raw_cover) if raw_cover else None
                if cover_path is not None and not cover_path.is_file():
                    cover_path = None
                subtitle_items.append((stem, srt_content, mp4_path, cover_path))

        raw_job_stem = record.title or record.job_id
        safe_job_stem = _sanitize_id(raw_job_stem, "zelara_export")
        download_filename = f"{safe_job_stem}_clips.zip"

        fd, tmp_zip_name = tempfile.mkstemp(prefix=f".{safe_job_stem}.", suffix=".zip")
        os.close(fd)
        zip_path = Path(tmp_zip_name)
        try:
            with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for stem, srt_content, mp4_path, cover_path in subtitle_items:
                    zf.write(
                        mp4_path,
                        arcname=f"{stem}.mp4",
                        compress_type=zipfile.ZIP_STORED,
                    )
                    zf.writestr(f"{stem}.srt", srt_content.encode("utf-8"))
                    if cover_path is not None:
                        zf.write(
                            cover_path,
                            arcname=f"{stem}.cover.jpg",
                            compress_type=zipfile.ZIP_STORED,
                        )
        except BaseException:
            zip_path.unlink(missing_ok=True)
            raise

        return zip_path, download_filename
