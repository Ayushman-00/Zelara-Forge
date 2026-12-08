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
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

import src.pipeline as pipeline_mod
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
    HeatmapPeak,
    KeepInterval,
    LayoutRegion,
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
_VALID_RENDER_STATUSES = frozenset({"idle", "queued", "rendering", "rendered", "failed"})
_VALID_UPLOAD_STATUSES = frozenset({"idle", "uploading", "uploaded", "failed"})
ALLOWED_MUSIC_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".ogg"})
ALLOWED_BACKGROUND_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v"})
ALLOWED_COOKIE_BROWSERS = frozenset(
    {"chrome", "edge", "firefox", "brave", "safari", "opera", "chromium", "vivaldi"}
)
_MAX_CLIP_MUSIC_VOLUME = 0.5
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
    translated_language: str | None = None
    cover_image_path: str | None = None
    music_file: str | None = None
    music_volume: float = Field(default=0.22, ge=0.0, le=_MAX_CLIP_MUSIC_VOLUME)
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
    created_at: str = Field(default_factory=_utc_now_iso)
    transcript: Transcript = Field(default_factory=Transcript)
    heatmap_peaks: list[HeatmapPeak] = Field(default_factory=list)
    vocal_peaks: list[VocalPeak] = Field(default_factory=list)
    candidates: list[ClipCandidate] = Field(default_factory=list)
    clip_states: dict[str, ClipUIState] = Field(default_factory=dict)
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

    def to_analyze_result(self) -> AnalyzeResult:
        """Convert this job into an immutable ``AnalyzeResult`` for ``render_selected``."""
        return AnalyzeResult(
            job_id=self.job_id,
            source_url=self.source_url,
            source_path=self.source_path,
            audio_path=self.audio_path,
            title=self.title,
            duration_sec=self.duration_sec,
            transcript=self.transcript,
            heatmap_peaks=self.heatmap_peaks,
            vocal_peaks=self.vocal_peaks,
            candidates=self.candidates,
        )

    def clip_to_dict(
        self,
        clip: ClipCandidate,
        *,
        min_silence_sec: float | None = None,
        breath_buffer_sec: float | None = None,
    ) -> dict[str, Any]:
        """Serialize one ``ClipCandidate`` + its UI state into the canonical Clip JSON shape."""
        state = self.clip_states.get(
            clip.clip_id,
            ClipUIState(music_volume=self.default_music_volume),
        )
        words = list(clip.words)
        if (
            not words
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
        rendered_count = sum(
            1
            for c in self.candidates
            if self.clip_states.get(c.clip_id, ClipUIState()).render_status == "rendered"
        )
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
            "clips_count": len(self.candidates),
            "rendered_count": rendered_count,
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

        candidates: list[ClipCandidate] = []
        clip_states: dict[str, ClipUIState] = {}

        for raw_clip in data.get("clips") or []:
            clip_id = str(raw_clip.get("clip_id") or "").strip()
            if not clip_id:
                continue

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
                translated_language=translated_language,
                original_words=original_words,
                original_title=original_title,
                original_hook_banner=original_hook_banner,
                cover_image_path=cover_image_path,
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
                translated_language=translated_language,
                cover_image_path=cover_image_path,
                music_file=music_file,
                music_volume=music_volume,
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
        self._analyze_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="zelara-analyze"
        )
        self._render_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="zelara-render"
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
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        target = self._job_file_path(record.job_id)
        serialized = json.dumps(record.to_disk_dict(), indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{record.job_id}.", dir=self.jobs_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        os.replace(tmp_path, target)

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
        return JobRecord.from_disk_dict(raw, settings=self.settings)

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

    def _default_clip_ui_state(self) -> ClipUIState:
        return ClipUIState(
            selected=False,
            preset="spotlight",
            layout_mode="auto",
            aspect_ratio="9:16",
            retention_background=None,
            jump_cuts_enabled=self.settings.highlight.jump_cuts_enabled,
            broll_enabled=self.settings.broll.enabled,
            captions_enabled=self.settings.captions.enabled,
            punch_zoom_enabled=False,
            profanity_bleep_enabled=False,
            translated_language=None,
            cover_image_path=None,
            music_file=None,
            music_volume=self._default_music_volume(),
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
    ) -> JobRecord:
        """Create a persisted job record and enqueue background analysis."""
        resolved_id = _sanitize_id(job_id, "job") if job_id else f"job-{uuid4().hex[:12]}"
        cleaned_prompt = (custom_prompt or "").strip() or None
        normalized_cookies = normalize_cookies_from_browser(cookies_from_browser)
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
            result: AnalyzeResult = pipeline_mod.analyze(
                source,
                custom_prompt=custom_prompt,
                settings=effective_settings,
                job_id=job_id,
                work_dir=work_dir,
            )
            if self._closed:
                return

            whisper_stage = self._update_job(
                job_id,
                status="running",
                stage="groq_whisper",
                progress=55,
                message="Transcribed audio with Groq whisper-large-v3-turbo",
            )
            self._emit_stage(whisper_stage)

            virality_stage = self._update_job(
                job_id,
                status="running",
                stage="virality_ai",
                progress=85,
                message="Scored story-arc highlights and virality breakdowns",
            )
            self._emit_stage(virality_stage)

            sorted_candidates = sorted(
                result.candidates,
                key=lambda c: (-c.virality_score, c.start, c.end),
            )
            default_ui = self._default_clip_ui_state()
            with self._lock:
                current = self.get_job(job_id)
                clip_states = {
                    c.clip_id: current.clip_states.get(c.clip_id, default_ui)
                    for c in sorted_candidates
                }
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
            ui_state = record.clip_states.get(clip_id, self._default_clip_ui_state())
            new_states = dict(record.clip_states)
            target_render_modified = False

            # 1. Word typo edits across Transcript + affected ClipCandidates
            if word_edits:
                if target_clip.translated_language is not None or not transcript.words:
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
                            if cand.translated_language is not None:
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
                                            cand.clip_id, self._default_clip_ui_state()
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
                if not transcript.words:
                    raise JobValidationError(
                        "Cannot trim by word index when transcript has no words."
                    )
                new_start_idx = (
                    int(req_start_idx) if req_start_idx is not None else target_clip.start_word_idx
                )
                new_end_idx = (
                    int(req_end_idx) if req_end_idx is not None else target_clip.end_word_idx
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
            for clip_bool_key in ("punch_zoom_enabled", "profanity_bleep_enabled"):
                if updates.get(clip_bool_key) is not None:
                    new_val = bool(updates[clip_bool_key])
                    if new_val != getattr(ui_state, clip_bool_key):
                        ui_updates[clip_bool_key] = new_val
                        cand_ui_updates[clip_bool_key] = new_val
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
        """Queue specific or selected clips on the ``concurrency=1`` render worker."""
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
                prev_state = new_states.get(cid, self._default_clip_ui_state())
                new_states[cid] = prev_state.model_copy(
                    update={
                        "render_status": "queued",
                        "render_progress": 0,
                        "render_error": None,
                    }
                )

            updated_record = record.model_copy(update={"clip_states": new_states})
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)

            queued_events = [
                (cid, updated_record.clip_to_dict(by_id[cid])) for cid in target_ids
            ]

        for cid, clip_dict in queued_events:
            self._publish(
                job_id,
                "clip_progress",
                {
                    "job_id": job_id,
                    "clip_id": cid,
                    "render_status": "queued",
                    "render_progress": 0,
                    "render_error": None,
                    "render_result": clip_dict["render_result"],
                    "clip": clip_dict,
                },
            )

        self._render_executor.submit(self._run_render_batch, job_id, target_ids)
        return target_ids, updated_record

    def _update_clip_render_state(
        self,
        job_id: str,
        clip_id: str,
        **state_updates: Any,
    ) -> dict[str, Any]:
        with self._lock:
            record = self.get_job(job_id)
            clip = next((c for c in record.candidates if c.clip_id == clip_id), None)
            if clip is None:
                raise ClipNotFoundError(f"Clip {clip_id!r} not found in job {job_id!r}")
            new_states = dict(record.clip_states)
            prev = new_states.get(clip_id, self._default_clip_ui_state())
            new_states[clip_id] = prev.model_copy(update=state_updates)
            updated_record = record.model_copy(update={"clip_states": new_states})
            self._jobs[job_id] = updated_record
            self._persist_job(updated_record)
            return updated_record.clip_to_dict(clip)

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

    def _run_render_batch(self, job_id: str, clip_ids: list[str]) -> None:
        rendered_count = 0
        failed_count = 0

        for clip_id in clip_ids:
            if self._closed:
                return
            try:
                rendering_clip = self._update_clip_render_state(
                    job_id,
                    clip_id,
                    render_status="rendering",
                    render_progress=25,
                    render_error=None,
                )
                self._publish(
                    job_id,
                    "clip_progress",
                    {
                        "job_id": job_id,
                        "clip_id": clip_id,
                        "render_status": "rendering",
                        "render_progress": 25,
                        "render_error": None,
                        "render_result": rendering_clip["render_result"],
                        "clip": rendering_clip,
                    },
                )

                with self._lock:
                    record = self.get_job(job_id)
                    clip_state = record.clip_states.get(clip_id, self._default_clip_ui_state())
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
                if res.cover_image_path:
                    with self._lock:
                        cur_rec = self.get_job(job_id)
                        cur_cands = [
                            c.model_copy(update={"cover_image_path": resolved_cover})
                            if c.clip_id == clip_id
                            else c
                            for c in cur_rec.candidates
                        ]
                        self._jobs[job_id] = cur_rec.model_copy(update={"candidates": cur_cands})
                done_clip = self._update_clip_render_state(
                    job_id,
                    clip_id,
                    render_status="rendered",
                    render_progress=100,
                    render_error=None,
                    render_result=rr_info,
                    cover_image_path=resolved_cover,
                    needs_rerender=False,
                )
                rendered_count += 1
                self._publish(
                    job_id,
                    "clip_progress",
                    {
                        "job_id": job_id,
                        "clip_id": clip_id,
                        "render_status": "rendered",
                        "render_progress": 100,
                        "render_error": None,
                        "render_result": done_clip["render_result"],
                        "clip": done_clip,
                    },
                )
            except Exception as exc:
                logger.exception("Render failed for job %s clip %s", job_id, clip_id)
                failed_count += 1
                try:
                    failed_clip = self._update_clip_render_state(
                        job_id,
                        clip_id,
                        render_status="failed",
                        render_progress=0,
                        render_error=str(exc),
                    )
                    self._publish(
                        job_id,
                        "clip_progress",
                        {
                            "job_id": job_id,
                            "clip_id": clip_id,
                            "render_status": "failed",
                            "render_progress": 0,
                            "render_error": str(exc),
                            "render_result": failed_clip["render_result"],
                            "clip": failed_clip,
                        },
                    )
                except Exception:
                    logger.exception("Failed persisting clip error for %s/%s", job_id, clip_id)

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
        }

        has_v22_overrides = (
            clip_state.layout_mode != "auto"
            or clip_state.aspect_ratio != "9:16"
            or effective_retention_bg is not None
            or clip_state.punch_zoom_enabled
            or clip_state.profanity_bleep_enabled
        )
        if not has_v22_overrides:
            return pipeline_mod.render_selected(synced_analyze, **render_kwargs)

        orig_build_layout = pipeline_mod.build_layout_plan
        orig_render_clip = pipeline_mod.render_clip

        def _build_layout_with_v22(
            vision_res: Any,
            *,
            clip_id: str = "",
            **kwargs: Any,
        ) -> Any:
            return orig_build_layout(
                vision_res,
                clip_id=clip_id,
                aspect_ratio=clip_state.aspect_ratio,
                layout_mode=clip_state.layout_mode,
                retention_background=effective_retention_bg,
                **kwargs,
            )

        def _render_clip_with_v22(request: RenderRequest, **kwargs: Any) -> RenderResult:
            enriched = request.model_copy(
                update={
                    "aspect_ratio": clip_state.aspect_ratio,
                    "retention_background": effective_retention_bg,
                    "punch_zoom_enabled": clip_state.punch_zoom_enabled,
                    "profanity_bleep_enabled": clip_state.profanity_bleep_enabled,
                }
            )
            adjusted = apply_forced_layout_mode(enriched, clip_state.layout_mode)
            return orig_render_clip(adjusted, **kwargs)

        pipeline_mod.build_layout_plan = _build_layout_with_v22
        pipeline_mod.render_clip = _render_clip_with_v22
        try:
            return pipeline_mod.render_selected(synced_analyze, **render_kwargs)
        finally:
            pipeline_mod.build_layout_plan = orig_build_layout
            pipeline_mod.render_clip = orig_render_clip

    def _resolve_clip_words_and_keeps(
        self,
        record: JobRecord,
        clip: ClipCandidate,
        state: ClipUIState,
    ) -> tuple[list[WordToken], list[KeepInterval]]:
        """Resolve source-time ``WordToken`` list and active ``KeepInterval`` segments."""
        clip_words = list(clip.words)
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
        state = record.clip_states.get(clip_id, self._default_clip_ui_state())
        return record, clip, state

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
