"""Single-pass FFmpeg filter_complex Short renderer.

Collapses jump-cuts (``trim``/``atrim`` + ``concat``), dynamic ``sendcmd`` or
split/PiP/retention-split framing, pattern-interrupt punch-in zooms, Pixabay
B-roll overlays, multi-aspect & Devanagari-safe ``.ass`` word-pop captions +
hook banner, Brand Kit watermarks, broadcast voice mastering, auto-profanity
bleeping, music ducking, and optional intro/outro concatenation into one
FFmpeg invocation driven by ``-filter_complex_script``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import string
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.ass_builder import (
    FontConfig,
    resolve_aspect_dimensions,
    resolve_font_config,
    write_ass_file,
)
from src.config import PROJECT_ROOT, AppSettings, load_settings
from src.contracts import (
    AspectRatio,
    BrandKit,
    BRollCue,
    KeepInterval,
    LayoutPlan,
    RenderRequest,
    RenderResult,
    WordToken,
)
from src.ffmpeg_utils import (
    compute_scaled_width,
    ensure_even,
    escape_ffmpeg_filter_path,
    resolve_ffmpeg_binary,
    resolve_ffprobe_binary,
)
from src.hw_encoder import EncoderSelection, probe_h264_encoder
from src.jumpcut import detect_keep_intervals
from src.reframer import (
    build_crop_filter_chain,
    build_layout_filter_complex,
    compute_retention_split_dimensions,
    write_sendcmd_script,
)
from src.timeline import TimelineMapper

logger = logging.getLogger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MIN_INTERVAL_SEC = 1e-3
_OPAQUE_ALPHA_THRESHOLD = 0.999
_STRIP_PUNCT_CHARS = string.punctuation + "“”‘’—–…¡¿।॥"
_MAX_PUNCH_ZOOM_INTERVALS = 24
_DEFAULT_PUNCH_HOLD_SEC = 0.85
_DEFAULT_PUNCH_COOLDOWN_SEC = 2.0
_DEFAULT_PERIODIC_PUNCH_INTERVAL_SEC = 7.0
_DEFAULT_PERIODIC_PUNCH_HOLD_SEC = 1.0

PROFANITY_WORDS: frozenset[str] = frozenset(
    {
        "asshole",
        "assholes",
        "bastard",
        "bastards",
        "behenchod",
        "bhenchod",
        "bhosdike",
        "bitch",
        "bitches",
        "bitching",
        "bullshit",
        "chutiya",
        "chutiye",
        "cock",
        "cocksucker",
        "cunt",
        "cunts",
        "damn",
        "dick",
        "dickhead",
        "dicks",
        "fuck",
        "fucked",
        "fucker",
        "fuckers",
        "fucking",
        "fucks",
        "gaandu",
        "gandu",
        "goddamn",
        "harami",
        "kamina",
        "kamine",
        "madarchod",
        "motherfucker",
        "motherfuckers",
        "piss",
        "pissed",
        "pussy",
        "randi",
        "shit",
        "shits",
        "shitty",
        "slut",
        "whore",
    }
)


class RenderError(RuntimeError):
    """Raised when media probing or single-pass FFmpeg rendering fails."""


class _FrozenRenderModel(BaseModel):
    """Base immutable Pydantic v2 model for renderer metadata."""

    model_config = ConfigDict(frozen=True)


class MediaProbeInfo(_FrozenRenderModel):
    """Probed stream presence, dimensions, and duration for a media file."""

    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    has_video: bool = False
    has_audio: bool = False


class FiltergraphBuildResult(_FrozenRenderModel):
    """Complete single-pass FFmpeg filtergraph and auxiliary input arguments."""

    filter_complex: str
    extra_input_args: list[str] = Field(default_factory=list)
    video_output_label: str = "vout"
    audio_output_label: str = "aout"
    output_duration: float = Field(ge=0.0)
    broll_cues_applied: list[BRollCue] = Field(default_factory=list)
    music_path: str | None = None
    watermark_path: str | None = None
    captions_path: str | None = None
    sendcmd_path: str | None = None
    retention_background_path: str | None = None
    punch_zoom_intervals: list[tuple[float, float]] = Field(default_factory=list)
    profanity_bleep_intervals: list[tuple[float, float]] = Field(default_factory=list)
    intro_path: str | None = None
    outro_path: str | None = None


def _sanitize_filename_part(raw: str, default: str = "clip") -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", raw).strip("._-")
    return cleaned[:80] or default


def _parse_positive_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _parse_finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _extract_stream_rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags")
    if isinstance(tags, dict):
        rot = _parse_finite_float(tags.get("rotate"))
        if rot is not None:
            return int(round(rot)) % 360
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in side_data:
            if isinstance(entry, dict) and "rotation" in entry:
                rot = _parse_finite_float(entry.get("rotation"))
                if rot is not None:
                    return int(round(rot)) % 360
    return 0


def probe_media_streams(
    media_path: Path | str,
    *,
    ffprobe_bin: str | None = None,
) -> MediaProbeInfo:
    """Probe video dimensions, duration, and audio availability via ``ffprobe``."""
    path = Path(media_path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")

    binary = resolve_ffprobe_binary(explicit=ffprobe_bin)
    cmd = [
        binary,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,duration,side_data_list:stream_tags=rotate:format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required executable not found: {binary}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or f"exit status {proc.returncode}"
        raise RenderError(f"ffprobe failed for {path}: {detail}")

    try:
        payload = json.loads((proc.stdout or "").strip() or "{}")
    except json.JSONDecodeError as exc:
        raise RenderError(f"ffprobe returned invalid JSON for {path}: {exc}") from exc

    streams = payload.get("streams") if isinstance(payload, dict) else None
    if not isinstance(streams, list):
        raise RenderError(f"Invalid ffprobe stream metadata for {path}")

    width = 0
    height = 0
    has_video = False
    has_audio = False
    stream_durations: list[float] = []

    for stream in streams:
        if not isinstance(stream, dict):
            continue
        codec_type = str(stream.get("codec_type") or "").strip().lower()
        dur = _parse_finite_float(stream.get("duration"))
        if dur is not None and dur > 0.0:
            stream_durations.append(dur)

        if codec_type == "video" and not has_video:
            has_video = True
            w = _parse_positive_int(stream.get("width"))
            h = _parse_positive_int(stream.get("height"))
            if _extract_stream_rotation(stream) in {90, 270}:
                w, h = h, w
            width, height = w, h
        elif codec_type == "audio":
            has_audio = True

    if not has_video:
        raise RenderError(f"No video stream found in {path}")

    fmt = payload.get("format") if isinstance(payload, dict) else None
    fmt_dur = _parse_finite_float(fmt.get("duration")) if isinstance(fmt, dict) else None
    duration = (
        fmt_dur
        if fmt_dur is not None and fmt_dur > 0.0
        else (max(stream_durations) if stream_durations else 0.0)
    )
    return MediaProbeInfo(
        width=width,
        height=height,
        duration_sec=max(0.0, duration),
        has_video=has_video,
        has_audio=has_audio,
    )


def _probe_output_duration_safe(
    output_path: Path,
    fallback_duration: float,
    *,
    ffprobe_bin: str | None = None,
) -> float:
    """Probe rendered output duration via ``ffprobe``, falling back to ``fallback_duration``."""
    try:
        info = probe_media_streams(output_path, ffprobe_bin=ffprobe_bin)
        if info.duration_sec > 0.0:
            return info.duration_sec
    except (RenderError, FileNotFoundError, OSError, ValueError):
        pass
    return max(0.0, float(fallback_duration))


def resolve_music_path(
    brand_kit: BrandKit,
    *,
    settings: AppSettings | None = None,
) -> Path | None:
    """Resolve ``brand_kit.music_track`` to an existing audio file, or return None."""
    raw = (brand_kit.music_track or "").strip()
    if not raw:
        return None

    candidate = Path(raw)
    search_candidates: list[Path] = [candidate]
    if not candidate.is_absolute():
        search_candidates.append(PROJECT_ROOT / candidate)
        music_dir = (
            settings.resolve_path(settings.paths.music)
            if settings is not None
            else (PROJECT_ROOT / "music")
        )
        search_candidates.append(music_dir / candidate)
        search_candidates.append(music_dir / candidate.name)

    for path in search_candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path.resolve()

    logger.warning("Configured music track not found on disk: %s", raw)
    return None


def resolve_watermark_path(brand_kit: BrandKit) -> Path | None:
    """Resolve ``brand_kit.watermark_path`` to an existing image file, or return None."""
    raw = (brand_kit.watermark_path or "").strip()
    if not raw:
        return None

    candidate = Path(raw)
    if candidate.is_file() and candidate.stat().st_size > 0:
        return candidate.resolve()
    if not candidate.is_absolute():
        rel = PROJECT_ROOT / candidate
        if rel.is_file() and rel.stat().st_size > 0:
            return rel.resolve()

    logger.warning("Configured watermark image not found on disk: %s", raw)
    return None


def resolve_background_path(
    retention_background: str | None,
    *,
    settings: AppSettings | None = None,
) -> Path | None:
    """Resolve ``retention_background`` to an existing video file in ``paths.backgrounds``."""
    raw = (retention_background or "").strip()
    if not raw:
        return None

    candidate = Path(raw)
    if candidate.is_absolute():
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.resolve()
        raise FileNotFoundError(f"Retention background video not found: {raw}")

    if "\x00" in raw or ".." in candidate.parts:
        raise ValueError(f"Invalid retention background path: {raw!r}")

    bg_dir = (
        settings.resolve_path(settings.paths.backgrounds)
        if settings is not None
        else (PROJECT_ROOT / "backgrounds")
    )
    search_candidates: list[Path] = [
        bg_dir / candidate,
        bg_dir / candidate.name,
        PROJECT_ROOT / candidate,
        candidate,
    ]
    for path in search_candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path.resolve()

    raise FileNotFoundError(f"Retention background video not found: {raw}")


def resolve_brand_clip_path(
    clip_path: str | None,
    *,
    settings: AppSettings | None = None,
) -> Path | None:
    """Resolve an optional BrandKit intro/outro clip path on disk, or return None."""
    raw = (clip_path or "").strip()
    if not raw:
        return None

    candidate = Path(raw)
    search_candidates: list[Path] = [candidate]
    if not candidate.is_absolute():
        search_candidates.append(PROJECT_ROOT / candidate)
        search_candidates.append(PROJECT_ROOT / "assets" / candidate)
        if settings is not None:
            search_candidates.append(settings.resolve_path(settings.paths.backgrounds) / candidate)
            search_candidates.append(settings.resolve_path(settings.paths.downloads) / candidate)

    for path in search_candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path.resolve()

    logger.warning("Configured BrandKit intro/outro clip not found on disk: %s", raw)
    return None


def _strip_word_token(word: str) -> str:
    return word.strip(_STRIP_PUNCT_CHARS).casefold()


def extract_profanity_intervals(
    words: Sequence[WordToken],
    mapper: TimelineMapper,
    *,
    profanity_set: frozenset[str] = PROFANITY_WORDS,
) -> list[tuple[float, float]]:
    """Return merged post-jump-cut ``(start, end)`` spans for exact profanity token matches."""
    raw_spans: list[tuple[float, float]] = []
    for token in words:
        cleaned = _strip_word_token(token.word)
        if not cleaned or cleaned not in profanity_set:
            continue
        mapped = mapper.map_interval(token.start, token.end)
        if mapped is None:
            continue
        out_s = max(0.0, round(mapped[0], 6))
        out_e = min(mapper.output_duration, round(mapped[1], 6))
        if out_e - out_s > _MIN_INTERVAL_SEC:
            raw_spans.append((out_s, out_e))

    if not raw_spans:
        return []

    raw_spans.sort()
    merged: list[tuple[float, float]] = []
    for start, end in raw_spans:
        if not merged or start > merged[-1][1] + 0.08:
            merged.append((start, end))
        else:
            prev_s, prev_e = merged[-1]
            merged[-1] = (prev_s, max(prev_e, end))
    return merged


def compute_punch_zoom_intervals(
    words: Sequence[WordToken],
    emphasis_words: Sequence[str],
    mapper: TimelineMapper,
    *,
    hold_sec: float = _DEFAULT_PUNCH_HOLD_SEC,
    cooldown_sec: float = _DEFAULT_PUNCH_COOLDOWN_SEC,
    periodic_interval_sec: float = _DEFAULT_PERIODIC_PUNCH_INTERVAL_SEC,
    periodic_hold_sec: float = _DEFAULT_PERIODIC_PUNCH_HOLD_SEC,
) -> list[tuple[float, float]]:
    """Compute post-jump-cut punch-in zoom holds from emphasis words or 7s cadence."""
    duration = mapper.output_duration
    if duration <= 0.25:
        return []

    emphasis_set: set[str] = set()
    for item in emphasis_words:
        for part in str(item).split():
            cleaned = _strip_word_token(part)
            if cleaned:
                emphasis_set.add(cleaned)

    intervals: list[tuple[float, float]] = []
    if emphasis_set and words:
        mapped_words = mapper.map_words(words)
        for token in mapped_words:
            cleaned = _strip_word_token(token.word)
            if not cleaned or cleaned not in emphasis_set:
                continue
            start = max(0.0, round(token.start, 6))
            end = min(duration, round(max(token.end, token.start + hold_sec), 6))
            if end - start < 0.20:
                continue
            if intervals:
                prev_s, prev_e = intervals[-1]
                if start <= prev_e + 0.35:
                    merged_e = min(duration, round(max(prev_e, end), 6), round(prev_s + 1.5, 6))
                    intervals[-1] = (prev_s, merged_e)
                    continue
                if start < prev_e + cooldown_sec:
                    continue
            intervals.append((start, end))
            if len(intervals) >= _MAX_PUNCH_ZOOM_INTERVALS:
                break

    if not intervals:
        cursor = periodic_interval_sec
        while cursor < duration - 0.15 and len(intervals) < _MAX_PUNCH_ZOOM_INTERVALS:
            end = min(duration, round(cursor + periodic_hold_sec, 6))
            if end - cursor >= 0.25:
                intervals.append((round(cursor, 6), end))
            cursor += periodic_interval_sec

        if not intervals and duration >= 1.5:
            start = round(max(0.25, (duration - periodic_hold_sec) / 2.0), 6)
            end = round(min(duration, start + periodic_hold_sec), 6)
            if end - start >= 0.25:
                intervals.append((start, end))

    return intervals


def escape_ffmpeg_drawtext_text(text: str) -> str:
    """Escape literal text inside single-quoted FFmpeg ``drawtext=text='...'`` options."""
    cleaned = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    return cleaned.replace("\\", "\\\\").replace(":", r"\:").replace("'", r"'\\\''")


def resolve_keep_intervals(
    request: RenderRequest,
    *,
    source_duration: float | None = None,
    settings: AppSettings | None = None,
) -> list[KeepInterval]:
    """Resolve non-empty source-clip ``KeepInterval`` spans for a ``RenderRequest``."""
    jump_cuts_enabled = (
        request.jump_cuts_enabled
        if "jump_cuts_enabled" in request.model_fields_set or settings is None
        else settings.highlight.jump_cuts_enabled
    )

    if request.keep_intervals:
        raw_intervals = list(request.keep_intervals)
    elif jump_cuts_enabled and request.clip.keep_intervals:
        raw_intervals = list(request.clip.keep_intervals)
    else:
        source_words = request.words if request.words else request.clip.words
        clip_start = request.clip.start
        fallback_end = (
            source_duration if source_duration is not None and source_duration > 0.0 else None
        )
        clip_end = request.clip.end if request.clip.end > request.clip.start else fallback_end

        detected: list[KeepInterval] = []
        if jump_cuts_enabled and source_words:
            kwargs: dict[str, Any] = {
                "clip_start": clip_start,
                "clip_end": clip_end,
            }
            if settings is not None:
                kwargs["min_silence_sec"] = settings.highlight.jump_cut_min_silence_sec
                kwargs["breath_buffer_sec"] = settings.highlight.jump_cut_padding_sec
            detected = detect_keep_intervals(source_words, **kwargs)

        if detected:
            raw_intervals = detected
        elif request.clip.end > request.clip.start:
            raw_intervals = [KeepInterval(start=request.clip.start, end=request.clip.end)]
        elif source_duration is not None and source_duration > 0.0:
            raw_intervals = [KeepInterval(start=0.0, end=source_duration)]
        else:
            raise RenderError(
                "Unable to determine keep_intervals: clip span is empty and source duration is 0."
            )

    if source_duration is not None and source_duration > 0.0:
        in_bounds = [
            seg for seg in raw_intervals if seg.start < source_duration - _MIN_INTERVAL_SEC
        ]
        if in_bounds:
            raw_intervals = in_bounds

    mapper = TimelineMapper(raw_intervals)
    kept = list(mapper.kept_intervals)
    if not kept or mapper.output_duration <= 0.0:
        raise RenderError("Resolved keep_intervals produce zero output duration.")
    return kept


def _resolve_aspect_ratio_from_request(request: RenderRequest) -> AspectRatio:
    if "aspect_ratio" in request.model_fields_set:
        return request.aspect_ratio
    if "aspect_ratio" in request.clip.model_fields_set or request.clip.aspect_ratio != "9:16":
        return request.clip.aspect_ratio
    if request.layout_plan is not None and (
        "aspect_ratio" in request.layout_plan.model_fields_set
        or request.layout_plan.aspect_ratio != "9:16"
    ):
        return request.layout_plan.aspect_ratio
    return request.aspect_ratio


def _resolve_retention_bg_from_request(request: RenderRequest) -> str | None:
    if "retention_background" in request.model_fields_set:
        cleaned = (request.retention_background or "").strip()
        return cleaned or None
    clip_bg = (request.clip.retention_background or "").strip()
    if clip_bg:
        return clip_bg
    if request.layout_plan is not None:
        plan_bg = (request.layout_plan.retention_background or "").strip()
        if plan_bg:
            return plan_bg
    return None


def _resolve_bool_from_request(request: RenderRequest, field_name: str) -> bool:
    if field_name in request.model_fields_set:
        return bool(getattr(request, field_name))
    return bool(getattr(request.clip, field_name))


def _resolve_frame_aspect(target_width: int, target_height: int) -> AspectRatio:
    if target_width == target_height:
        return "1:1"
    if target_width * 5 == target_height * 4:
        return "4:5"
    return "9:16"


def _uses_sendcmd_crop(
    layout_plan: LayoutPlan | None,
    *,
    target_width: int,
    target_height: int,
    sendcmd_path: Path | str | None,
    aspect_ratio: AspectRatio | None = None,
) -> bool:
    if layout_plan is None or sendcmd_path is None:
        return False
    if _is_special_layout(layout_plan):
        return False
    if not layout_plan.keyframes:
        return False
    eff_ratio = aspect_ratio or layout_plan.aspect_ratio
    scaled_w = layout_plan.scaled_width or compute_scaled_width(
        layout_plan.source_width,
        layout_plan.source_height,
        target_height,
    )
    if layout_plan.crop_width is not None:
        crop_w = layout_plan.crop_width
    elif eff_ratio == "9:16" and target_height == 1920:
        crop_w = 1080
    else:
        crop_w = target_width
    return scaled_w >= crop_w and target_width > 0


def _is_special_layout(layout_plan: LayoutPlan | None) -> bool:
    if layout_plan is None:
        return False
    is_split = (
        layout_plan.split_metadata is not None
        and layout_plan.layout_mode in ("split_vertical_2speaker", None)
    )
    is_pip = (
        layout_plan.pip_metadata is not None
        and layout_plan.layout_mode in ("screenshare_pip", None)
    )
    return is_split or is_pip


def _is_retention_split_plan(layout_plan: LayoutPlan | None) -> bool:
    return layout_plan is not None and (
        layout_plan.layout_mode == "retention_split" or layout_plan.mode == "retention_split"
    )


def _normalize_layout_plan_for_render(
    layout_plan: LayoutPlan | None,
    *,
    target_width: int,
    target_height: int,
    aspect_ratio: AspectRatio,
    is_retention_split: bool,
    retention_background: str | None,
) -> LayoutPlan | None:
    if layout_plan is None:
        return None

    needs_retention_update = is_retention_split and not _is_retention_split_plan(layout_plan)
    needs_dim_update = (
        layout_plan.target_width != target_width
        or layout_plan.target_height != target_height
        or layout_plan.aspect_ratio != aspect_ratio
    )
    if not needs_retention_update and not needs_dim_update:
        return layout_plan

    if is_retention_split:
        (frame_w, frame_h), _ = compute_retention_split_dimensions(target_width, target_height)
    else:
        frame_w, frame_h = target_width, target_height

    scaled_w = compute_scaled_width(layout_plan.source_width, layout_plan.source_height, frame_h)
    cleared_kfs = [kf.model_copy(update={"crop_x": None}) for kf in layout_plan.keyframes]
    updates: dict[str, Any] = {
        "target_width": target_width,
        "target_height": target_height,
        "aspect_ratio": aspect_ratio,
        "scaled_width": scaled_w,
        "crop_width": frame_w,
        "keyframes": cleared_kfs,
    }
    if is_retention_split:
        updates["layout_mode"] = "retention_split"
        updates["mode"] = "retention_split"
        updates["retention_background"] = retention_background
    return layout_plan.model_copy(update=updates)


def _build_special_layout_rescaled(
    layout_plan: LayoutPlan,
    *,
    target_width: int,
    target_height: int,
) -> str:
    """Build split/PiP framing safely even when target dimensions differ from plan."""
    if layout_plan.split_metadata is not None and layout_plan.layout_mode in (
        "split_vertical_2speaker",
        None,
    ):
        meta = layout_plan.split_metadata
        if (
            meta.top_region.dst_w == target_width
            and meta.top_region.dst_h + meta.bottom_region.dst_h == target_height
        ):
            effective = (
                layout_plan
                if layout_plan.layout_mode is not None
                else layout_plan.model_copy(update={"layout_mode": "split_vertical_2speaker"})
            )
            return build_layout_filter_complex(
                effective,
                input_label="vcut",
                output_label="vframed",
            )
        top_h = max(2, (target_height // 2) & ~1)
        bot_h = max(2, target_height - top_h)
        top = meta.top_region
        bot = meta.bottom_region
        return (
            f"[vcut]split=2[vtop_src][vbot_src];"
            f"[vtop_src]crop=w={top.src_w}:h={top.src_h}:x={top.src_x}:y={top.src_y},"
            f"scale={target_width}:{top_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={target_width}:{top_h}[vtop];"
            f"[vbot_src]crop=w={bot.src_w}:h={bot.src_h}:x={bot.src_x}:y={bot.src_y},"
            f"scale={target_width}:{bot_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={target_width}:{bot_h}[vbot];"
            f"[vtop][vbot]vstack=inputs=2[vframed]"
        )

    assert layout_plan.pip_metadata is not None
    meta = layout_plan.pip_metadata
    if (
        meta.background_region.dst_w == target_width
        and meta.background_region.dst_h == target_height
    ):
        effective = (
            layout_plan
            if layout_plan.layout_mode is not None
            else layout_plan.model_copy(update={"layout_mode": "screenshare_pip"})
        )
        return build_layout_filter_complex(
            effective,
            input_label="vcut",
            output_label="vframed",
        )
    bg = meta.background_region
    face = meta.face_region
    pip_w = ensure_even(target_width * 0.30, minimum=2)
    pip_h = ensure_even(pip_w * 4.0 / 3.0, minimum=2)
    margin_x = max(16, int(round(target_width * 0.04)))
    safe_bottom_pad = max(90, int(round(target_height * 0.20)))
    pip_x = margin_x if "left" in meta.corner else max(0, target_width - pip_w - margin_x)
    pip_y = max(0, target_height - pip_h - safe_bottom_pad)
    return (
        f"[vcut]split=2[vbg_src][vpip_src];"
        f"[vbg_src]crop=w={bg.src_w}:h={bg.src_h}:x={bg.src_x}:y={bg.src_y},"
        f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
        f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/3:color=black[vbg];"
        f"[vpip_src]crop=w={face.src_w}:h={face.src_h}:x={face.src_x}:y={face.src_y},"
        f"scale={pip_w}:{pip_h}:flags=lanczos[vpip];"
        f"[vbg][vpip]overlay=x={pip_x}:y={pip_y}[vframed]"
    )


def _build_retention_split_framing(
    *,
    bg_input_idx: int,
    target_width: int,
    target_height: int,
    output_duration: float,
    fps: int,
    layout_plan: LayoutPlan | None,
    sendcmd_path: Path | str | None,
    aspect_ratio: AspectRatio,
) -> list[str]:
    """Build single-pass top-speaker + looping bottom-background ``vstack`` framing."""
    (top_w, top_h), (bot_w, bot_h) = compute_retention_split_dimensions(target_width, target_height)
    steps: list[str] = []

    if (
        layout_plan is not None
        and layout_plan.keyframes
        and not _is_special_layout(layout_plan)
        and _uses_sendcmd_crop(
            layout_plan,
            target_width=top_w,
            target_height=top_h,
            sendcmd_path=sendcmd_path,
            aspect_ratio=aspect_ratio,
        )
    ):
        assert sendcmd_path is not None
        steps.append(
            build_crop_filter_chain(
                sendcmd_path,
                target_width=top_w,
                target_height=top_h,
                aspect_ratio=aspect_ratio,
                source_width=layout_plan.source_width,
                source_height=layout_plan.source_height,
                input_label="vcut",
                output_label="vtop_crop",
            )
        )
        steps.append(
            f"[vtop_crop]scale={top_w}:{top_h}:flags=lanczos,setsar=1,"
            f"fps={fps},setpts=PTS-STARTPTS[vtop_split]"
        )
    else:
        steps.append(
            f"[vcut]scale={top_w}:{top_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={top_w}:{top_h},setsar=1,fps={fps},setpts=PTS-STARTPTS[vtop_split]"
        )

    steps.append(
        f"[{bg_input_idx}:v]trim=duration={output_duration:.6f},setpts=PTS-STARTPTS,"
        f"fps={fps},scale={bot_w}:{bot_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={bot_w}:{bot_h},setsar=1[vbot_split]"
    )
    steps.append("[vtop_split][vbot_split]vstack=inputs=2:shortest=1[vframed]")
    return steps


def _build_framing_stage(
    layout_plan: LayoutPlan | None,
    *,
    target_width: int,
    target_height: int,
    sendcmd_path: Path | str | None,
    aspect_ratio: AspectRatio = "9:16",
) -> str:
    """Build ``[vcut] -> [vframed]`` framing filter chain for the chosen layout mode."""
    if layout_plan is not None and _is_special_layout(layout_plan):
        return _build_special_layout_rescaled(
            layout_plan,
            target_width=target_width,
            target_height=target_height,
        )

    if layout_plan is not None and layout_plan.keyframes and not _is_special_layout(layout_plan):
        if _uses_sendcmd_crop(
            layout_plan,
            target_width=target_width,
            target_height=target_height,
            sendcmd_path=sendcmd_path,
            aspect_ratio=aspect_ratio,
        ):
            assert sendcmd_path is not None
            return build_crop_filter_chain(
                sendcmd_path,
                target_width=target_width,
                target_height=target_height,
                aspect_ratio=aspect_ratio,
                source_width=layout_plan.source_width,
                source_height=layout_plan.source_height,
                input_label="vcut",
                output_label="vframed",
            )

    return (
        f"[vcut]scale={target_width}:{target_height}:force_original_aspect_ratio=increase:"
        f"flags=lanczos,crop={target_width}:{target_height}[vframed]"
    )


def _filter_overlapping_broll(
    cues: Sequence[BRollCue],
    mapper: TimelineMapper,
) -> list[tuple[BRollCue, Path, float, float]]:
    """Keep B-roll cues with existing local assets overlapping ``mapper``."""
    selected: list[tuple[BRollCue, Path, float, float]] = []
    for cue in cues:
        raw_path = (cue.asset_path or "").strip()
        if not raw_path:
            continue
        asset_path = Path(raw_path)
        if not asset_path.is_file() or asset_path.stat().st_size <= 0:
            continue
        mapped = mapper.map_interval(cue.start, cue.end)
        if mapped is None:
            continue
        out_s, out_e = mapped
        if out_e - out_s <= _MIN_INTERVAL_SEC:
            continue
        selected.append((cue, asset_path, out_s, out_e))
    return selected


def _build_watermark_filters(
    *,
    curr_v: str,
    next_input_idx: int,
    brand_kit: BrandKit,
    watermark_file: Path | None,
    font_config: FontConfig | None,
    output_label: str = "vout",
) -> tuple[list[str], list[str], int]:
    """Build optional top-right image or drawtext watermark filter steps."""
    filters: list[str] = []
    extra_args: list[str] = []
    opacity = max(0.0, min(1.0, float(brand_kit.watermark_opacity)))

    if watermark_file is not None:
        wm_idx = next_input_idx
        next_input_idx += 1
        extra_args.extend(["-i", str(watermark_file)])
        if opacity < _OPAQUE_ALPHA_THRESHOLD:
            filters.append(f"[{wm_idx}:v]format=rgba,colorchannelmixer=aa={opacity:.3f}[vwm]")
            filters.append(f"[{curr_v}][vwm]overlay=W-w-40:40[{output_label}]")
        else:
            filters.append(f"[{curr_v}][{wm_idx}:v]overlay=W-w-40:40[{output_label}]")
        return filters, extra_args, next_input_idx

    raw_text = (brand_kit.watermark_text or "").strip()
    if raw_text:
        escaped_text = escape_ffmpeg_drawtext_text(raw_text)
        font_opt = ""
        if (
            font_config is not None
            and font_config.font_file is not None
            and Path(font_config.font_file).is_file()
        ):
            font_opt = f"fontfile={escape_ffmpeg_filter_path(font_config.font_file)}:"
        elif font_config is not None and font_config.resolved_font:
            font_opt = f"font='{escape_ffmpeg_drawtext_text(font_config.resolved_font)}':"

        filters.append(
            f"[{curr_v}]drawtext={font_opt}text='{escaped_text}':expansion=none:"
            f"fontsize=36:fontcolor=white@{opacity:.3f}:x=w-tw-40:y=40[{output_label}]"
        )
    return filters, extra_args, next_input_idx


def _build_audio_filters(
    *,
    has_audio: bool,
    output_duration: float,
    next_input_idx: int,
    music_file: Path | None,
    music_volume: float,
    duck_threshold: float,
    duck_ratio: float,
    profanity_intervals: Sequence[tuple[float, float]] = (),
    output_label: str = "aout",
) -> tuple[list[str], list[str], int]:
    """Build broadcast voice mastering, optional profanity bleeping, and music ducking."""
    filters: list[str] = []
    extra_args: list[str] = []
    bleep_expr = "+".join(f"between(t,{s:.6f},{e:.6f})" for s, e in profanity_intervals)

    if music_file is not None:
        music_idx = next_input_idx
        next_input_idx += 1
        extra_args.extend(["-stream_loop", "-1", "-i", str(music_file)])
        music_chain = (
            f"[{music_idx}:a]atrim=start=0:end={output_duration:.6f},"
            f"asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={music_volume:.3f}"
        )
        if not has_audio:
            filters.append(f"{music_chain}[{output_label}]")
            return filters, extra_args, next_input_idx

        filters.append(
            "[acut]aformat=sample_rates=48000:channel_layouts=stereo,"
            "highpass=f=80,afftdn=nf=-25,"
            "acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[avoice]"
        )
        if bleep_expr:
            filters.append(
                "[avoice]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
                "asetnsamples=n=1024:p=0,asplit=2[av_sc][av_pre]"
            )
            filters.append(f"[av_pre]volume=0:enable='{bleep_expr}':eval=frame[av_muted]")
            filters.append(
                f"sine=frequency=1000:sample_rate=48000:duration={output_duration:.6f},"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume='if({bleep_expr},0.20,0)':eval=frame[ableep]"
            )
            filters.append("[av_muted][ableep]amix=inputs=2:duration=first:normalize=0[av_mix]")
        else:
            filters.append("[avoice]asplit=2[av_sc][av_mix]")

        filters.append(f"{music_chain}[amusic]")
        filters.append(
            f"[amusic][av_sc]sidechaincompress=threshold={duck_threshold:g}:"
            f"ratio={duck_ratio:g}:attack=20:release=250[aducked]"
        )
        if bleep_expr:
            filters.append(
                f"[av_mix][aducked]amix=inputs=2:duration=first:normalize=0[{output_label}]"
            )
        else:
            filters.append(
                f"[av_mix][aducked]amix=inputs=2:duration=first:dropout_transition=2[{output_label}]"
            )
        return filters, extra_args, next_input_idx

    if has_audio:
        filters.append(
            "[acut]aformat=sample_rates=48000:channel_layouts=stereo,"
            "highpass=f=80,afftdn=nf=-25,"
            "acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[avoice]"
        )
        if bleep_expr:
            filters.append(
                f"[avoice]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
                f"asetnsamples=n=1024:p=0,volume=0:enable='{bleep_expr}':eval=frame[av_muted]"
            )
            filters.append(
                f"sine=frequency=1000:sample_rate=48000:duration={output_duration:.6f},"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume='if({bleep_expr},0.20,0)':eval=frame[ableep]"
            )
            filters.append(
                f"[av_muted][ableep]amix=inputs=2:duration=first:normalize=0[{output_label}]"
            )
        else:
            filters.append(f"[avoice]anull[{output_label}]")
    else:
        filters.append(
            f"anullsrc=channel_layout=stereo:sample_rate=48000,"
            f"atrim=duration={output_duration:.6f}[{output_label}]"
        )
    return filters, extra_args, next_input_idx


def _append_concat_segment_filters(
    *,
    prefix: str,
    input_idx: int,
    info: MediaProbeInfo | None,
    target_width: int,
    target_height: int,
    fps: int,
    filters: list[str],
) -> tuple[str, float]:
    """Normalize an intro/outro clip (synthesizing silent 48kHz stereo if needed)."""
    v_label = f"v{prefix}_norm"
    a_label = f"a{prefix}_norm"
    filters.append(
        f"[{input_idx}:v]scale={target_width}:{target_height}:"
        f"force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1,fps={fps},format=yuv420p,setpts=PTS-STARTPTS[{v_label}]"
    )
    has_audio = info.has_audio if info is not None else True
    dur = max(0.0, float(info.duration_sec)) if info is not None else 0.0
    if has_audio:
        filters.append(
            f"[{input_idx}:a]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS[{a_label}]"
        )
    else:
        if dur <= 0.0:
            raise RenderError(f"Silent {prefix} clip has zero duration; cannot synthesize audio.")
        filters.append(
            f"anullsrc=channel_layout=stereo:sample_rate=48000,"
            f"atrim=duration={dur:.6f},asetpts=PTS-STARTPTS[{a_label}]"
        )
    return f"[{v_label}][{a_label}]", dur


def _resolve_fg_retention_bg_path(
    retention_background_path: Path | str | None,
    layout_plan: LayoutPlan | None,
    *,
    settings: AppSettings | None,
) -> Path | None:
    if retention_background_path is not None:
        raw = str(retention_background_path).strip()
        if raw:
            return resolve_background_path(raw, settings=settings)
    if layout_plan is not None and (layout_plan.retention_background or "").strip():
        return resolve_background_path(layout_plan.retention_background, settings=settings)
    return None


def build_single_pass_filtergraph(
    *,
    keep_intervals: Sequence[KeepInterval],
    timeline_mapper: TimelineMapper | None = None,
    target_width: int | None = None,
    target_height: int | None = None,
    aspect_ratio: AspectRatio | None = None,
    fps: int = 30,
    has_audio: bool = True,
    layout_plan: LayoutPlan | None = None,
    sendcmd_path: Path | str | None = None,
    broll_cues: Sequence[BRollCue] = (),
    captions_path: Path | str | None = None,
    font_config: FontConfig | None = None,
    brand_kit: BrandKit | None = None,
    music_path: Path | str | None = None,
    music_volume: float | None = None,
    duck_threshold: float = 0.03,
    duck_ratio: float = 6.0,
    retention_background_path: Path | str | None = None,
    punch_zoom_enabled: bool = False,
    profanity_bleep_enabled: bool = False,
    words: Sequence[WordToken] = (),
    emphasis_words: Sequence[str] = (),
    intro_path: Path | str | None = None,
    intro_info: MediaProbeInfo | None = None,
    outro_path: Path | str | None = None,
    outro_info: MediaProbeInfo | None = None,
    settings: AppSettings | None = None,
) -> FiltergraphBuildResult:
    """Assemble the complete single-pass FFmpeg ``filter_complex`` graph and extra inputs."""
    mapper = timeline_mapper if timeline_mapper is not None else TimelineMapper(keep_intervals)
    kept = list(mapper.kept_intervals)
    if not kept or mapper.output_duration <= 0.0:
        raise ValueError("keep_intervals must contain at least one positive-duration interval.")

    if target_width is not None and target_height is not None:
        eff_w = ensure_even(target_width, minimum=2)
        eff_h = ensure_even(target_height, minimum=2)
        eff_ratio = aspect_ratio or _resolve_frame_aspect(eff_w, eff_h)
    elif aspect_ratio is not None:
        eff_w, eff_h = resolve_aspect_dimensions(aspect_ratio)
        eff_ratio = aspect_ratio
    elif layout_plan is not None:
        eff_w = ensure_even(layout_plan.target_width, minimum=2)
        eff_h = ensure_even(layout_plan.target_height, minimum=2)
        eff_ratio = layout_plan.aspect_ratio
    else:
        eff_w, eff_h = 1080, 1920
        eff_ratio = "9:16"

    kit = brand_kit or BrandKit()
    valid_broll = _filter_overlapping_broll(broll_cues, mapper)

    resolved_captions = str(captions_path).strip() if captions_path is not None else ""
    has_captions = bool(resolved_captions)

    watermark_file = resolve_watermark_path(kit)
    has_text_watermark = watermark_file is None and bool((kit.watermark_text or "").strip())
    has_watermark = watermark_file is not None or has_text_watermark

    resolved_music_file: Path | None = None
    if music_path is not None:
        cand = Path(music_path)
        if cand.is_file() and cand.stat().st_size > 0:
            resolved_music_file = cand.resolve()

    resolved_bg_path = _resolve_fg_retention_bg_path(
        retention_background_path,
        layout_plan,
        settings=settings,
    )
    is_retention_split = _is_retention_split_plan(layout_plan) or (
        resolved_bg_path is not None and not _is_special_layout(layout_plan)
    )
    if is_retention_split and resolved_bg_path is None:
        raise RenderError("retention_split layout requires a retention_background video clip.")

    resolved_intro_path: Path | None = None
    if intro_path is not None:
        cand = Path(intro_path)
        if cand.is_file() and cand.stat().st_size > 0:
            resolved_intro_path = cand.resolve()

    resolved_outro_path: Path | None = None
    if outro_path is not None:
        cand = Path(outro_path)
        if cand.is_file() and cand.stat().st_size > 0:
            resolved_outro_path = cand.resolve()

    has_concat_wrap = resolved_intro_path is not None or resolved_outro_path is not None
    final_main_v = "vmain" if has_concat_wrap else "vout"
    final_main_a = "amain" if has_concat_wrap else "aout"

    punch_intervals = (
        compute_punch_zoom_intervals(words, emphasis_words, mapper) if punch_zoom_enabled else []
    )
    profanity_intervals = (
        extract_profanity_intervals(words, mapper)
        if profanity_bleep_enabled and has_audio
        else []
    )

    filters: list[str] = []
    extra_input_args: list[str] = []
    next_input_idx = 1

    # 1. Jump-cut trim/atrim + concat
    seg_count = len(kept)
    concat_inputs: list[str] = []
    for idx, seg in enumerate(kept):
        filters.append(
            f"[0:v]trim=start={seg.start:.6f}:end={seg.end:.6f},setpts=PTS-STARTPTS[vseg_{idx}]"
        )
        if has_audio:
            filters.append(
                f"[0:a]atrim=start={seg.start:.6f}:end={seg.end:.6f},"
                f"asetpts=PTS-STARTPTS[aseg_{idx}]"
            )
            concat_inputs.append(f"[vseg_{idx}][aseg_{idx}]")
        else:
            concat_inputs.append(f"[vseg_{idx}]")

    if has_audio:
        filters.append(f"{''.join(concat_inputs)}concat=n={seg_count}:v=1:a=1[vcut][acut]")
    else:
        filters.append(f"{''.join(concat_inputs)}concat=n={seg_count}:v=1:a=0[vcut]")

    # 2. Framing + normalization (including optional retention_split background stack)
    if is_retention_split and resolved_bg_path is not None:
        bg_idx = next_input_idx
        next_input_idx += 1
        extra_input_args.extend(["-stream_loop", "-1", "-i", str(resolved_bg_path)])
        filters.extend(
            _build_retention_split_framing(
                bg_input_idx=bg_idx,
                target_width=eff_w,
                target_height=eff_h,
                output_duration=mapper.output_duration,
                fps=fps,
                layout_plan=layout_plan,
                sendcmd_path=sendcmd_path,
                aspect_ratio=eff_ratio,
            )
        )
    else:
        filters.append(
            _build_framing_stage(
                layout_plan,
                target_width=eff_w,
                target_height=eff_h,
                sendcmd_path=sendcmd_path,
                aspect_ratio=eff_ratio,
            )
        )

    has_post_scale = bool(punch_intervals) or bool(valid_broll) or has_captions or has_watermark
    base_label = "vbase" if has_post_scale else final_main_v
    filters.append(f"[vframed]scale={eff_w}:{eff_h}:flags=lanczos,setsar=1[{base_label}]")
    curr_v = base_label

    # 2b. Optional Pattern-Interrupt Punch-In Zoom (constant dims via split+scale+crop+overlay)
    if punch_intervals:
        has_after_pz = bool(valid_broll) or has_captions or has_watermark
        next_v = "vpz_out" if has_after_pz else final_main_v
        pz_enable = "+".join(f"between(t,{s:.6f},{e:.6f})" for s, e in punch_intervals)
        filters.append(f"[{curr_v}]split=2[vpz_base][vpz_src]")
        filters.append(
            f"[vpz_src]scale=trunc(iw*1.07/2)*2:trunc(ih*1.07/2)*2:flags=lanczos,"
            f"crop={eff_w}:{eff_h}:(iw-{eff_w})/2:(ih-{eff_h})/2[vpz_zoom]"
        )
        filters.append(
            f"[vpz_base][vpz_zoom]overlay=0:0:enable='{pz_enable}':eof_action=pass[{next_v}]"
        )
        curr_v = next_v

    # 3. Optional B-roll overlays
    broll_applied: list[BRollCue] = []
    for idx, (cue, asset_path, out_s, out_e) in enumerate(valid_broll):
        broll_idx = next_input_idx
        next_input_idx += 1
        extra_input_args.extend(["-stream_loop", "-1", "-i", str(asset_path)])
        broll_applied.append(cue)

        dur = out_e - out_s
        alpha_chain = (
            f",format=yuva420p,colorchannelmixer=aa={cue.opacity:.3f}"
            if cue.opacity < _OPAQUE_ALPHA_THRESHOLD
            else ""
        )
        filters.append(
            f"[{broll_idx}:v]trim=start=0:end={dur:.6f},setpts=PTS-STARTPTS+{out_s:.6f}/TB,"
            f"scale={eff_w}:{eff_h}:force_original_aspect_ratio=increase:"
            f"flags=lanczos,crop={eff_w}:{eff_h},setsar=1{alpha_chain}[broll_{idx}]"
        )
        is_last_video = idx == len(valid_broll) - 1 and not has_captions and not has_watermark
        next_v = final_main_v if is_last_video else f"vbroll_{idx}"
        filters.append(
            f"[{curr_v}][broll_{idx}]overlay=0:0:"
            f"enable='between(t,{out_s:.6f},{out_e:.6f})':eof_action=pass[{next_v}]"
        )
        curr_v = next_v

    # 4. Captions + Hook Banner (.ass)
    if has_captions:
        ass_expr = f"ass={escape_ffmpeg_filter_path(resolved_captions)}"
        if (
            font_config is not None
            and font_config.font_dir is not None
            and Path(font_config.font_dir).is_dir()
        ):
            ass_expr += f":fontsdir={escape_ffmpeg_filter_path(font_config.font_dir)}"
        next_v = final_main_v if not has_watermark else "vcapped"
        filters.append(f"[{curr_v}]{ass_expr}[{next_v}]")
        curr_v = next_v

    # 5. Optional Brand Kit watermark
    if has_watermark:
        wm_filters, wm_args, next_input_idx = _build_watermark_filters(
            curr_v=curr_v,
            next_input_idx=next_input_idx,
            brand_kit=kit,
            watermark_file=watermark_file,
            font_config=font_config,
            output_label=final_main_v,
        )
        filters.extend(wm_filters)
        extra_input_args.extend(wm_args)

    # 6. Voice mastering + optional profanity bleeping + optional music ducking
    eff_music_vol = float(music_volume if music_volume is not None else kit.music_volume)
    audio_filters, audio_args, next_input_idx = _build_audio_filters(
        has_audio=has_audio,
        output_duration=mapper.output_duration,
        next_input_idx=next_input_idx,
        music_file=resolved_music_file,
        music_volume=eff_music_vol,
        duck_threshold=duck_threshold,
        duck_ratio=duck_ratio,
        profanity_intervals=profanity_intervals,
        output_label=final_main_a,
    )
    filters.extend(audio_filters)
    extra_input_args.extend(audio_args)

    # 7. Optional Intro / Outro stitching AFTER main captions, jump-cuts, and audio mastering
    total_duration = mapper.output_duration
    if has_concat_wrap:
        concat_segments: list[str] = []
        if resolved_intro_path is not None:
            intro_idx = next_input_idx
            next_input_idx += 1
            extra_input_args.extend(["-i", str(resolved_intro_path)])
            intro_pair, intro_dur = _append_concat_segment_filters(
                prefix="intro",
                input_idx=intro_idx,
                info=intro_info,
                target_width=eff_w,
                target_height=eff_h,
                fps=fps,
                filters=filters,
            )
            concat_segments.append(intro_pair)
            total_duration += intro_dur

        filters.append(
            f"[vmain]scale={eff_w}:{eff_h}:flags=lanczos,setsar=1,"
            f"fps={fps},format=yuv420p,setpts=PTS-STARTPTS[vmain_norm]"
        )
        filters.append(
            "[amain]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
            "asetpts=PTS-STARTPTS[amain_norm]"
        )
        concat_segments.append("[vmain_norm][amain_norm]")

        if resolved_outro_path is not None:
            outro_idx = next_input_idx
            next_input_idx += 1
            extra_input_args.extend(["-i", str(resolved_outro_path)])
            outro_pair, outro_dur = _append_concat_segment_filters(
                prefix="outro",
                input_idx=outro_idx,
                info=outro_info,
                target_width=eff_w,
                target_height=eff_h,
                fps=fps,
                filters=filters,
            )
            concat_segments.append(outro_pair)
            total_duration += outro_dur

        filters.append(
            f"{''.join(concat_segments)}concat=n={len(concat_segments)}:v=1:a=1[vout][aout]"
        )

    return FiltergraphBuildResult(
        filter_complex=";\n".join(filters) + "\n",
        extra_input_args=extra_input_args,
        video_output_label="vout",
        audio_output_label="aout",
        output_duration=total_duration,
        broll_cues_applied=broll_applied,
        music_path=str(resolved_music_file) if resolved_music_file is not None else None,
        watermark_path=str(watermark_file) if watermark_file is not None else None,
        captions_path=resolved_captions or None,
        sendcmd_path=str(sendcmd_path) if sendcmd_path is not None else None,
        retention_background_path=(
            str(resolved_bg_path) if is_retention_split and resolved_bg_path is not None else None
        ),
        punch_zoom_intervals=punch_intervals,
        profanity_bleep_intervals=profanity_intervals,
        intro_path=str(resolved_intro_path) if resolved_intro_path is not None else None,
        outro_path=str(resolved_outro_path) if resolved_outro_path is not None else None,
    )


def _resolve_output_path(
    request: RenderRequest,
    *,
    settings: AppSettings | None,
    work_dir: Path | None,
) -> Path:
    raw_out = request.output_path.strip()
    if raw_out:
        out_path = Path(raw_out)
    else:
        base_dir = (
            work_dir
            if work_dir is not None
            else (
                settings.resolve_path(settings.paths.final)
                if settings is not None
                else (PROJECT_ROOT / "output" / "final")
            )
        )
        safe_job = _sanitize_filename_part(request.job_id, "job")
        safe_clip = _sanitize_filename_part(request.clip.clip_id, "clip")
        out_path = base_dir / f"{safe_job}_{safe_clip}.mp4"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def render_clip(
    request: RenderRequest,
    *,
    settings: AppSettings | None = None,
    encoder: EncoderSelection | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    work_dir: Path | None = None,
) -> RenderResult:
    """Render one Short clip in a single FFmpeg ``-filter_complex_script`` pass."""
    t_start = time.perf_counter()
    src_raw = request.source_path.strip()
    if not src_raw:
        raise FileNotFoundError("RenderRequest.source_path is empty.")
    source_path = Path(src_raw)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source media file not found: {source_path}")

    cfg = settings if settings is not None else load_settings()
    resolved_ffmpeg = resolve_ffmpeg_binary(explicit=ffmpeg_bin)
    resolved_ffprobe = resolve_ffprobe_binary(explicit=ffprobe_bin)

    source_info = probe_media_streams(source_path, ffprobe_bin=resolved_ffprobe)
    keep_intervals = resolve_keep_intervals(
        request,
        source_duration=source_info.duration_sec,
        settings=cfg,
    )
    mapper = TimelineMapper(keep_intervals)

    out_path = _resolve_output_path(request, settings=cfg, work_dir=work_dir)
    eff_aspect_ratio = _resolve_aspect_ratio_from_request(request)
    eff_retention_bg = _resolve_retention_bg_from_request(request)
    eff_punch_zoom = _resolve_bool_from_request(request, "punch_zoom_enabled")
    eff_profanity_bleep = _resolve_bool_from_request(request, "profanity_bleep_enabled")

    if eff_aspect_ratio != "9:16":
        target_w, target_h = resolve_aspect_dimensions(eff_aspect_ratio)
    elif request.layout_plan is not None:
        target_w = ensure_even(request.layout_plan.target_width, minimum=2)
        target_h = ensure_even(request.layout_plan.target_height, minimum=2)
    else:
        target_w = ensure_even(cfg.render.target_width, minimum=2)
        target_h = ensure_even(cfg.render.target_height, minimum=2)

    is_retention_split = _is_retention_split_plan(request.layout_plan) or (
        eff_retention_bg is not None and not _is_special_layout(request.layout_plan)
    )
    bg_path: Path | None = None
    if is_retention_split:
        if eff_retention_bg is None:
            raise RenderError("retention_split layout requires a retention_background video clip.")
        bg_path = resolve_background_path(eff_retention_bg, settings=cfg)

    effective_layout_plan = _normalize_layout_plan_for_render(
        request.layout_plan,
        target_width=target_w,
        target_height=target_h,
        aspect_ratio=eff_aspect_ratio,
        is_retention_split=is_retention_split,
        retention_background=eff_retention_bg,
    )

    effective_fps = (
        request.fps
        if "fps" in request.model_fields_set or settings is None
        else cfg.render.fps
    )

    kit = request.brand_kit
    source_words = request.words if request.words else request.clip.words
    font_cfg = resolve_font_config(kit)
    watermark_font_cfg = (
        resolve_font_config(kit, text=kit.watermark_text)
        if (kit.watermark_text or "").strip()
        else font_cfg
    )

    captions_path: Path | None = None
    if request.burn_captions and (kit.captions_enabled or kit.hook_banner_enabled):
        captions_path = out_path.with_suffix(".ass")
        # Pass source-clip words + TimelineMapper once so ass_builder avoids double-mapping.
        write_ass_file(
            captions_path,
            source_words,
            brand_kit=kit,
            clip=request.clip,
            timeline_mapper=mapper,
            clip_duration_sec=mapper.output_duration,
            font_config=font_cfg,
            aspect_ratio=eff_aspect_ratio,
            play_res_x=target_w,
            play_res_y=target_h,
        )

    music_path = resolve_music_path(kit, settings=cfg)
    raw_broll = request.broll_cues if request.broll_cues else request.clip.broll_cues
    effective_music_vol = (
        kit.music_volume
        if "music_volume" in kit.model_fields_set or settings is None
        else cfg.render.music_volume
    )

    intro_path = resolve_brand_clip_path(kit.intro_clip, settings=cfg)
    intro_info = (
        probe_media_streams(intro_path, ffprobe_bin=resolved_ffprobe)
        if intro_path is not None
        else None
    )
    outro_path = resolve_brand_clip_path(kit.outro_clip, settings=cfg)
    outro_info = (
        probe_media_streams(outro_path, ffprobe_bin=resolved_ffprobe)
        if outro_path is not None
        else None
    )

    selected_encoder = encoder or probe_h264_encoder(
        ffmpeg_bin=resolved_ffmpeg,
        render_config=cfg.render,
        settings=cfg,
    )

    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    temp_parent = str(work_dir) if work_dir is not None else None

    with tempfile.TemporaryDirectory(prefix="shorts_render_", dir=temp_parent) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        sendcmd_path: Path | None = None
        if (
            effective_layout_plan is not None
            and effective_layout_plan.keyframes
            and not _is_special_layout(effective_layout_plan)
        ):
            candidate_sendcmd = tmp_dir / "crop_cmds.txt"
            if is_retention_split:
                (sc_w, sc_h), _ = compute_retention_split_dimensions(target_w, target_h)
            else:
                sc_w, sc_h = target_w, target_h
            if _uses_sendcmd_crop(
                effective_layout_plan,
                target_width=sc_w,
                target_height=sc_h,
                sendcmd_path=candidate_sendcmd,
                aspect_ratio=eff_aspect_ratio,
            ):
                sendcmd_path = write_sendcmd_script(
                    effective_layout_plan,
                    candidate_sendcmd,
                    timeline_mapper=mapper,
                )

        fg_spec = build_single_pass_filtergraph(
            keep_intervals=keep_intervals,
            timeline_mapper=mapper,
            target_width=target_w,
            target_height=target_h,
            aspect_ratio=eff_aspect_ratio,
            fps=effective_fps,
            has_audio=source_info.has_audio,
            layout_plan=effective_layout_plan,
            sendcmd_path=sendcmd_path,
            broll_cues=raw_broll,
            captions_path=captions_path,
            font_config=watermark_font_cfg,
            brand_kit=kit,
            music_path=music_path,
            music_volume=effective_music_vol,
            duck_threshold=cfg.render.duck_threshold,
            duck_ratio=cfg.render.duck_ratio,
            retention_background_path=bg_path,
            punch_zoom_enabled=eff_punch_zoom,
            profanity_bleep_enabled=eff_profanity_bleep,
            words=source_words,
            emphasis_words=request.clip.emphasis_words,
            intro_path=intro_path,
            intro_info=intro_info,
            outro_path=outro_path,
            outro_info=outro_info,
            settings=cfg,
        )

        script_path = tmp_dir / "filter_complex.txt"
        script_path.write_text(fg_spec.filter_complex, encoding="utf-8", newline="\n")

        filter_threads = int(cfg.render.filter_threads)
        thread_cap_args: list[str] = []
        if selected_encoder.is_hardware and filter_threads > 0:
            thread_cap_args = [
                "-filter_threads",
                str(filter_threads),
                "-filter_complex_threads",
                str(filter_threads),
            ]

        cmd = [
            resolved_ffmpeg,
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            *thread_cap_args,
            "-i",
            str(source_path),
            *fg_spec.extra_input_args,
            "-filter_complex_script",
            str(script_path),
            "-map",
            f"[{fg_spec.video_output_label}]",
            "-map",
            f"[{fg_spec.audio_output_label}]",
            "-r",
            str(effective_fps),
            *selected_encoder.output_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            str(out_path),
        ]

        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Required executable not found: {resolved_ffmpeg}") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit status {proc.returncode}"
            raise RenderError(f"FFmpeg single-pass render failed for {out_path}: {detail}")

    if not out_path.is_file() or out_path.stat().st_size <= 0:
        raise RenderError(f"FFmpeg did not produce a non-empty output file: {out_path}")

    duration_sec = _probe_output_duration_safe(
        out_path,
        fg_spec.output_duration,
        ffprobe_bin=resolved_ffprobe,
    )
    elapsed = max(0.0, time.perf_counter() - t_start)

    return RenderResult(
        job_id=request.job_id,
        clip_id=request.clip.clip_id,
        output_path=str(out_path),
        duration_sec=duration_sec,
        encoder_used=selected_encoder.codec,
        captions_path=str(captions_path) if captions_path is not None else None,
        render_time_sec=round(elapsed, 4),
        file_size_bytes=out_path.stat().st_size,
    )


__all__ = [
    "FiltergraphBuildResult",
    "MediaProbeInfo",
    "PROFANITY_WORDS",
    "RenderError",
    "build_single_pass_filtergraph",
    "compute_punch_zoom_intervals",
    "escape_ffmpeg_drawtext_text",
    "extract_profanity_intervals",
    "probe_media_streams",
    "render_clip",
    "resolve_background_path",
    "resolve_brand_clip_path",
    "resolve_keep_intervals",
    "resolve_music_path",
    "resolve_watermark_path",
]
