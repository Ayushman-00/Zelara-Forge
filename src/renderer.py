"""Single-pass FFmpeg filter_complex Short renderer.

Collapses jump-cuts (``trim``/``atrim`` + ``concat``), dynamic ``sendcmd`` or
split/PiP framing, Pixabay B-roll overlays, ``.ass`` word-pop captions + hook
banner, Brand Kit watermarks, and broadcast voice mastering + music ducking
into one FFmpeg invocation driven by ``-filter_complex_script``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.ass_builder import FontConfig, resolve_font_config, write_ass_file
from src.config import PROJECT_ROOT, AppSettings, load_settings
from src.contracts import (
    BrandKit,
    BRollCue,
    KeepInterval,
    LayoutPlan,
    RenderRequest,
    RenderResult,
)
from src.ffmpeg_utils import (
    compute_scaled_width,
    compute_vertical_crop_width,
    escape_ffmpeg_filter_path,
    resolve_ffmpeg_binary,
    resolve_ffprobe_binary,
)
from src.hw_encoder import EncoderSelection, probe_h264_encoder
from src.jumpcut import detect_keep_intervals
from src.reframer import (
    build_crop_filter_chain,
    build_layout_filter_complex,
    write_sendcmd_script,
)
from src.timeline import TimelineMapper

logger = logging.getLogger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MIN_INTERVAL_SEC = 1e-3
_OPAQUE_ALPHA_THRESHOLD = 0.999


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


def _uses_sendcmd_crop(
    layout_plan: LayoutPlan | None,
    *,
    target_width: int,
    target_height: int,
    sendcmd_path: Path | str | None,
) -> bool:
    if layout_plan is None or sendcmd_path is None:
        return False
    if _is_special_layout(layout_plan):
        return False
    if not layout_plan.keyframes:
        return False
    scaled_w = layout_plan.scaled_width or compute_scaled_width(
        layout_plan.source_width,
        layout_plan.source_height,
        target_height,
    )
    crop_w = layout_plan.crop_width or compute_vertical_crop_width(target_height)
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


def _build_framing_stage(
    layout_plan: LayoutPlan | None,
    *,
    target_width: int,
    target_height: int,
    sendcmd_path: Path | str | None,
) -> str:
    """Build ``[vcut] -> [vframed]`` framing filter chain for the chosen layout mode."""
    if layout_plan is not None and _is_special_layout(layout_plan):
        effective_plan = layout_plan
        if layout_plan.layout_mode is None:
            mode = (
                "split_vertical_2speaker"
                if layout_plan.split_metadata is not None
                else "screenshare_pip"
            )
            effective_plan = layout_plan.model_copy(update={"layout_mode": mode})
        return build_layout_filter_complex(
            effective_plan,
            input_label="vcut",
            output_label="vframed",
        )

    if layout_plan is not None and layout_plan.keyframes and not _is_special_layout(layout_plan):
        if sendcmd_path is None:
            raise ValueError("sendcmd_path is required when layout_plan contains keyframes.")
        if _uses_sendcmd_crop(
            layout_plan,
            target_width=target_width,
            target_height=target_height,
            sendcmd_path=sendcmd_path,
        ):
            return build_crop_filter_chain(
                sendcmd_path,
                target_height=target_height,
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
) -> tuple[list[str], list[str], int]:
    """Build optional top-right image or drawtext watermark filter steps ending at ``[vout]``."""
    filters: list[str] = []
    extra_args: list[str] = []
    opacity = max(0.0, min(1.0, float(brand_kit.watermark_opacity)))

    if watermark_file is not None:
        wm_idx = next_input_idx
        next_input_idx += 1
        extra_args.extend(["-i", str(watermark_file)])
        if opacity < _OPAQUE_ALPHA_THRESHOLD:
            filters.append(f"[{wm_idx}:v]format=rgba,colorchannelmixer=aa={opacity:.3f}[vwm]")
            filters.append(f"[{curr_v}][vwm]overlay=W-w-40:40[vout]")
        else:
            filters.append(f"[{curr_v}][{wm_idx}:v]overlay=W-w-40:40[vout]")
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
            f"fontsize=36:fontcolor=white@{opacity:.3f}:x=w-tw-40:y=40[vout]"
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
) -> tuple[list[str], list[str], int]:
    """Build broadcast voice mastering + optional ``sidechaincompress`` music ducking chain."""
    filters: list[str] = []
    extra_args: list[str] = []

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
            filters.append(f"{music_chain}[aout]")
            return filters, extra_args, next_input_idx

        filters.append(
            "[acut]aformat=sample_rates=48000:channel_layouts=stereo,"
            "highpass=f=80,afftdn=nf=-25,"
            "acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[avoice]"
        )
        filters.append("[avoice]asplit=2[av_sc][av_mix]")
        filters.append(f"{music_chain}[amusic]")
        filters.append(
            f"[amusic][av_sc]sidechaincompress=threshold={duck_threshold:g}:"
            f"ratio={duck_ratio:g}:attack=20:release=250[aducked]"
        )
        filters.append("[av_mix][aducked]amix=inputs=2:duration=first:dropout_transition=2[aout]")
        return filters, extra_args, next_input_idx

    if has_audio:
        filters.append(
            "[acut]aformat=sample_rates=48000:channel_layouts=stereo,"
            "highpass=f=80,afftdn=nf=-25,"
            "acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[avoice]"
        )
        filters.append("[avoice]anull[aout]")
    else:
        filters.append(
            f"anullsrc=channel_layout=stereo:sample_rate=48000,"
            f"atrim=duration={output_duration:.6f}[aout]"
        )
    return filters, extra_args, next_input_idx


def build_single_pass_filtergraph(
    *,
    keep_intervals: Sequence[KeepInterval],
    timeline_mapper: TimelineMapper | None = None,
    target_width: int = 1080,
    target_height: int = 1920,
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
) -> FiltergraphBuildResult:
    """Assemble the complete single-pass FFmpeg ``filter_complex`` graph and extra inputs."""
    mapper = timeline_mapper if timeline_mapper is not None else TimelineMapper(keep_intervals)
    kept = list(mapper.kept_intervals)
    if not kept or mapper.output_duration <= 0.0:
        raise ValueError("keep_intervals must contain at least one positive-duration interval.")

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

    filters: list[str] = []
    extra_input_args: list[str] = []
    next_input_idx = 1

    # 1. Jump-cut trim/atrim + concat
    seg_count = len(kept)
    concat_inputs: list[str] = []
    for idx, seg in enumerate(kept):
        filters.append(f"[0:v]trim=start={seg.start:.6f}:end={seg.end:.6f},setpts=PTS-STARTPTS[vseg_{idx}]")
        if has_audio:
            filters.append(
                f"[0:a]atrim=start={seg.start:.6f}:end={seg.end:.6f},asetpts=PTS-STARTPTS[aseg_{idx}]"
            )
            concat_inputs.append(f"[vseg_{idx}][aseg_{idx}]")
        else:
            concat_inputs.append(f"[vseg_{idx}]")

    if has_audio:
        filters.append(f"{''.join(concat_inputs)}concat=n={seg_count}:v=1:a=1[vcut][acut]")
    else:
        filters.append(f"{''.join(concat_inputs)}concat=n={seg_count}:v=1:a=0[vcut]")

    # 2. Framing + normalization
    filters.append(
        _build_framing_stage(
            layout_plan,
            target_width=target_width,
            target_height=target_height,
            sendcmd_path=sendcmd_path,
        )
    )
    has_post_framing = bool(valid_broll) or has_captions or has_watermark
    base_label = "vbase" if has_post_framing else "vout"
    filters.append(f"[vframed]scale={target_width}:{target_height}:flags=lanczos,setsar=1[{base_label}]")
    curr_v = base_label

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
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=increase:"
            f"flags=lanczos,crop={target_width}:{target_height},setsar=1{alpha_chain}[broll_{idx}]"
        )
        is_last_video = idx == len(valid_broll) - 1 and not has_captions and not has_watermark
        next_v = "vout" if is_last_video else f"vbroll_{idx}"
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
        next_v = "vout" if not has_watermark else "vcapped"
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
        )
        filters.extend(wm_filters)
        extra_input_args.extend(wm_args)

    # 6. Voice mastering + optional music ducking
    eff_music_vol = float(music_volume if music_volume is not None else kit.music_volume)
    audio_filters, audio_args, next_input_idx = _build_audio_filters(
        has_audio=has_audio,
        output_duration=mapper.output_duration,
        next_input_idx=next_input_idx,
        music_file=resolved_music_file,
        music_volume=eff_music_vol,
        duck_threshold=duck_threshold,
        duck_ratio=duck_ratio,
    )
    filters.extend(audio_filters)
    extra_input_args.extend(audio_args)

    return FiltergraphBuildResult(
        filter_complex=";\n".join(filters) + "\n",
        extra_input_args=extra_input_args,
        video_output_label="vout",
        audio_output_label="aout",
        output_duration=mapper.output_duration,
        broll_cues_applied=broll_applied,
        music_path=str(resolved_music_file) if resolved_music_file is not None else None,
        watermark_path=str(watermark_file) if watermark_file is not None else None,
        captions_path=resolved_captions or None,
        sendcmd_path=str(sendcmd_path) if sendcmd_path is not None else None,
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
    target_w = (
        request.layout_plan.target_width
        if request.layout_plan is not None
        else cfg.render.target_width
    )
    target_h = (
        request.layout_plan.target_height
        if request.layout_plan is not None
        else cfg.render.target_height
    )
    effective_fps = (
        request.fps
        if "fps" in request.model_fields_set or settings is None
        else cfg.render.fps
    )

    kit = request.brand_kit
    font_cfg = resolve_font_config(kit)

    captions_path: Path | None = None
    if request.burn_captions and (kit.captions_enabled or kit.hook_banner_enabled):
        captions_path = out_path.with_suffix(".ass")
        source_words = request.words if request.words else request.clip.words
        # Pass source-clip words + TimelineMapper once so ass_builder avoids double-mapping.
        write_ass_file(
            captions_path,
            source_words,
            brand_kit=kit,
            clip=request.clip,
            timeline_mapper=mapper,
            clip_duration_sec=mapper.output_duration,
            font_config=font_cfg,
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
            request.layout_plan is not None
            and request.layout_plan.keyframes
            and not _is_special_layout(request.layout_plan)
        ):
            candidate_sendcmd = tmp_dir / "crop_cmds.txt"
            if _uses_sendcmd_crop(
                request.layout_plan,
                target_width=target_w,
                target_height=target_h,
                sendcmd_path=candidate_sendcmd,
            ):
                sendcmd_path = write_sendcmd_script(
                    request.layout_plan,
                    candidate_sendcmd,
                    timeline_mapper=mapper,
                )

        fg_spec = build_single_pass_filtergraph(
            keep_intervals=keep_intervals,
            timeline_mapper=mapper,
            target_width=target_w,
            target_height=target_h,
            has_audio=source_info.has_audio,
            layout_plan=request.layout_plan,
            sendcmd_path=sendcmd_path,
            broll_cues=raw_broll,
            captions_path=captions_path,
            font_config=font_cfg,
            brand_kit=kit,
            music_path=music_path,
            music_volume=effective_music_vol,
            duck_threshold=cfg.render.duck_threshold,
            duck_ratio=cfg.render.duck_ratio,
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
        mapper.output_duration,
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
    "RenderError",
    "build_single_pass_filtergraph",
    "escape_ffmpeg_drawtext_text",
    "probe_media_streams",
    "render_clip",
    "resolve_keep_intervals",
    "resolve_music_path",
    "resolve_watermark_path",
]
