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
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.ass_builder import (
    FontConfig,
    resolve_aspect_dimensions,
    resolve_ass_layout,
    resolve_font_config,
    write_ass_file,
)
from src.config import PROJECT_ROOT, AppSettings, load_settings
from src.contracts import (
    AspectRatio,
    BrandKit,
    BRollCue,
    CustomAudioMode,
    ExportQuality,
    KeepInterval,
    LayoutPlan,
    MasteringMode,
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
from src.jumpcut import detect_keep_intervals, is_filler_word
from src.reframer import (
    build_crop_filter_chain,
    build_layout_filter_complex,
    compute_retention_split_dimensions,
    write_sendcmd_script,
)
from src.sfx_synth import ensure_sfx_pack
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
_HOOK_SFX_START_SEC = 0.05
_SEAMLESS_LOOP_TAIL_SEC = 0.06
_SEAMLESS_LOOP_FADE_SEC = 0.025
_PROGRESS_BAR_COLOR = "0xf59e0b"
_PROGRESS_BAR_ALPHA = 0.92
_VALID_EXPORT_QUALITIES: frozenset[str] = frozenset({"1080p30", "1080p60", "4k30"})
_VALID_MASTERING_MODES: frozenset[str] = frozenset({"fast", "broadcast"})
_FAST_VOICE_MASTERING_CHAIN = (
    "highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=5:release=50,alimiter=limit=0.95"
)
_BROADCAST_VOICE_MASTERING_CHAIN = (
    "highpass=f=80,afftdn=nf=-25,"
    "acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
    "loudnorm=I=-14:TP=-1.5:LRA=11"
)
_BLACKDETECT_DURATION_RE = re.compile(r"\bblack_duration:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCEDETECT_START_RE = re.compile(r"\bsilence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCEDETECT_DURATION_RE = re.compile(r"\bsilence_duration:\s*([0-9]+(?:\.[0-9]+)?)")
_AV_DRIFT_WARN_THRESHOLD_SEC = 0.050
_BLACK_WARN_MIN_TOTAL_SEC = 0.50
_SILENCE_WARN_MIN_SEC = 1.50
_SILENCE_WARN_FRACTION = 0.85
_QUALITY_GATE_TIMEOUT_SEC = 15.0
_MIN_QUALITY_PROBE_BYTES = 128

_ORIG_SUBPROCESS_RUN = subprocess.run
_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: dict[int, tuple[subprocess.Popen[Any], str]] = {}


def register_active_process(proc: subprocess.Popen[Any], scope: str = "default") -> int:
    """Register a running FFmpeg render subprocess under ``scope`` for clean cancellation."""
    pid = int(getattr(proc, "pid", 0) or 0)
    normalized_scope = (str(scope or "default").strip() or "default")
    if pid > 0:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS[pid] = (proc, normalized_scope)
    return pid


def unregister_active_process(pid_or_proc: int | subprocess.Popen[Any]) -> None:
    """Remove a subprocess PID from the active render registry."""
    pid = (
        int(pid_or_proc)
        if isinstance(pid_or_proc, int)
        else int(getattr(pid_or_proc, "pid", 0) or 0)
    )
    if pid > 0:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.pop(pid, None)


def list_active_process_pids(scope: str | None = None) -> list[int]:
    """Return active FFmpeg render PIDs matching ``scope`` (or all PIDs if ``scope`` is None)."""
    target = (scope or "").strip() if scope is not None else ""
    cancel_all = not target or target in {"*", "all"}
    with _ACTIVE_PROCS_LOCK:
        return [
            pid
            for pid, (_proc, proc_scope) in _ACTIVE_PROCS.items()
            if cancel_all or proc_scope == target or proc_scope.startswith(f"{target}:")
        ]


def cancel_active_processes(scope: str | None = None) -> int:
    """Kill and reap active FFmpeg subprocesses matching ``scope`` (or all when ``None``)."""
    target = (scope or "").strip() if scope is not None else ""
    cancel_all = not target or target in {"*", "all"}
    to_kill: list[tuple[int, subprocess.Popen[Any]]] = []
    with _ACTIVE_PROCS_LOCK:
        for pid, (proc, proc_scope) in list(_ACTIVE_PROCS.items()):
            if cancel_all or proc_scope == target or proc_scope.startswith(f"{target}:"):
                to_kill.append((pid, proc))
                _ACTIVE_PROCS.pop(pid, None)

    killed = 0
    for _pid, proc in to_kill:
        try:
            if proc.poll() is None:
                proc.kill()
                killed += 1
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    return killed


def _run_popen_captured(
    cmd: list[str],
    *,
    scope: str = "default",
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` via ``subprocess.Popen`` with active-PID tracking and guaranteed cleanup."""
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required executable not found: {cmd[0]}") from exc

    pid = register_active_process(proc, scope=scope)
    stdout_text = ""
    stderr_text = ""
    try:
        stdout_text, stderr_text = proc.communicate(timeout=timeout)
    finally:
        unregister_active_process(pid)
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    return subprocess.CompletedProcess(
        args=cmd,
        returncode=int(proc.returncode or 0),
        stdout=stdout_text or "",
        stderr=stderr_text or "",
    )


def _is_real_file_input(media_path: Path | str) -> bool:
    """Return True when ``media_path`` refers to a real file (not a lavfi/synthetic source)."""
    raw = str(media_path).strip()
    if not raw:
        return False
    lowered = raw.lower()
    if lowered.startswith(("lavfi:", "testsrc", "color=", "anullsrc", "sine=")):
        return False
    try:
        return Path(raw).is_file()
    except OSError:
        return False


def _build_voice_mastering_chain(mastering_mode: MasteringMode = "fast") -> str:
    """Return the FFmpeg voice mastering filter chain for ``'fast'`` or ``'broadcast'`` mode."""
    if mastering_mode not in _VALID_MASTERING_MODES:
        raise ValueError(
            f"Unsupported mastering_mode {mastering_mode!r}; expected one of "
            f"{sorted(_VALID_MASTERING_MODES)}."
        )
    if mastering_mode == "broadcast":
        return _BROADCAST_VOICE_MASTERING_CHAIN
    return _FAST_VOICE_MASTERING_CHAIN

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
    video_duration_sec: float | None = Field(default=None, ge=0.0)
    audio_duration_sec: float | None = Field(default=None, ge=0.0)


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
    sfx_events: list[tuple[str, float]] = Field(default_factory=list)
    color_polish_enabled: bool = False
    progress_bar_enabled: bool = False
    seamless_loop_enabled: bool = False
    export_quality: ExportQuality = "1080p30"
    intro_path: str | None = None
    outro_path: str | None = None
    custom_audio_path: str | None = None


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
    video_duration_sec: float | None = None
    audio_duration_sec: float | None = None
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
            if dur is not None and dur > 0.0:
                video_duration_sec = round(dur, 6)
            w = _parse_positive_int(stream.get("width"))
            h = _parse_positive_int(stream.get("height"))
            if _extract_stream_rotation(stream) in {90, 270}:
                w, h = h, w
            width, height = w, h
        elif codec_type == "audio":
            if not has_audio and dur is not None and dur > 0.0:
                audio_duration_sec = round(dur, 6)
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
        video_duration_sec=video_duration_sec,
        audio_duration_sec=audio_duration_sec,
    )


def _probe_output_info_safe(
    output_path: Path,
    fallback_duration: float,
    *,
    ffprobe_bin: str | None = None,
) -> MediaProbeInfo | None:
    """Probe rendered output stream info via ``ffprobe``, returning ``None`` on probe failure."""
    del fallback_duration
    try:
        return probe_media_streams(output_path, ffprobe_bin=ffprobe_bin)
    except (RenderError, FileNotFoundError, OSError, ValueError):
        return None


def _probe_output_duration_safe(
    output_path: Path,
    fallback_duration: float,
    *,
    ffprobe_bin: str | None = None,
) -> float:
    """Probe rendered output duration via ``ffprobe``, falling back to ``fallback_duration``."""
    info = _probe_output_info_safe(output_path, fallback_duration, ffprobe_bin=ffprobe_bin)
    if info is not None and info.duration_sec > 0.0:
        return info.duration_sec
    return max(0.0, float(fallback_duration))


def _parse_blackdetect_total(stderr_text: str) -> tuple[float, float]:
    """Return ``(total_black_sec, max_black_segment_sec)`` from FFmpeg ``blackdetect`` output."""
    durations = [float(m.group(1)) for m in _BLACKDETECT_DURATION_RE.finditer(stderr_text)]
    if not durations:
        return 0.0, 0.0
    return sum(durations), max(durations)


def _parse_silencedetect_total(
    stderr_text: str,
    *,
    audio_duration_sec: float | None,
) -> tuple[float, float]:
    """Return ``(total_silence_sec, max_silence_segment_sec)`` from FFmpeg ``silencedetect``."""
    durations = [float(m.group(1)) for m in _SILENCEDETECT_DURATION_RE.finditer(stderr_text)]
    starts = [float(m.group(1)) for m in _SILENCEDETECT_START_RE.finditer(stderr_text)]
    # Handle an open-ended silence interval that runs all the way to EOF.
    if len(starts) > len(durations) and audio_duration_sec is not None and audio_duration_sec > 0.0:
        tail = max(0.0, audio_duration_sec - starts[-1])
        if tail > 0.0:
            durations.append(tail)
    if not durations:
        return 0.0, 0.0
    return sum(durations), max(durations)


def inspect_output_quality(
    output_path: Path | str,
    *,
    output_info: MediaProbeInfo | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    av_drift_threshold_sec: float = _AV_DRIFT_WARN_THRESHOLD_SEC,
    black_min_duration_sec: float = 0.25,
    silence_min_duration_sec: float = 1.0,
    silence_noise_db: float = -50.0,
    scope: str = "default",
) -> tuple[tuple[str, ...], float | None, float | None, float | None]:
    """Run a lightweight post-render A/V drift, black-frame, and dead-audio check.

    Returns ``(quality_warnings, audio_duration_sec, video_duration_sec, av_duration_delta_sec)``
    where ``av_duration_delta_sec = audio_duration_sec - video_duration_sec``.
    """
    path = Path(output_path)
    info = output_info
    if info is None and path.is_file():
        info = _probe_output_info_safe(path, 0.0, ffprobe_bin=ffprobe_bin)

    video_dur = info.video_duration_sec if info is not None else None
    audio_dur = info.audio_duration_sec if info is not None else None
    av_delta: float | None = None
    if audio_dur is not None and video_dur is not None:
        av_delta = round(audio_dur - video_dur, 6)

    warnings: list[str] = []
    if info is not None and not info.has_audio:
        warnings.append("Missing audio stream in rendered output.")
    if av_delta is not None and abs(av_delta) > av_drift_threshold_sec:
        warnings.append(
            f"A/V duration drift {av_delta:+.3f}s exceeds {av_drift_threshold_sec:.3f}s threshold."
        )

    if not path.is_file():
        return tuple(warnings), audio_dur, video_dur, av_delta
    try:
        file_size = path.stat().st_size
    except OSError:
        return tuple(warnings), audio_dur, video_dur, av_delta
    if file_size < _MIN_QUALITY_PROBE_BYTES:
        return tuple(warnings), audio_dur, video_dur, av_delta

    if info is None or not info.has_video:
        return tuple(warnings), audio_dur, video_dur, av_delta

    resolved_ffmpeg = resolve_ffmpeg_binary(explicit=ffmpeg_bin)
    eff_silence_dur = silence_min_duration_sec
    if audio_dur is not None and audio_dur > 0.0:
        eff_silence_dur = min(silence_min_duration_sec, max(0.35, audio_dur * 0.5))

    cmd = [
        resolved_ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(path),
        "-vf",
        f"scale=160:-2,blackdetect=d={black_min_duration_sec:.2f}:pix_th=0.10",
    ]
    if info.has_audio:
        cmd.extend(["-af", f"silencedetect=n={silence_noise_db:.1f}dB:d={eff_silence_dur:.2f}"])
    cmd.extend(["-f", "null", "-"])

    try:
        proc = _run_popen_captured(cmd, scope=scope, timeout=_QUALITY_GATE_TIMEOUT_SEC)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return tuple(warnings), audio_dur, video_dur, av_delta

    if proc.returncode != 0:
        return tuple(warnings), audio_dur, video_dur, av_delta

    stderr_text = proc.stderr or ""
    ref_v_dur = video_dur if (video_dur is not None and video_dur > 0.0) else info.duration_sec
    total_black, max_black = _parse_blackdetect_total(stderr_text)
    if total_black > 0.0 and (
        max_black >= _BLACK_WARN_MIN_TOTAL_SEC
        or total_black >= _BLACK_WARN_MIN_TOTAL_SEC
        or (ref_v_dur > 0.0 and total_black >= ref_v_dur * 0.50)
    ):
        warnings.append(
            f"Black frames detected ({total_black:.2f}s total, longest {max_black:.2f}s)."
        )

    if info.has_audio:
        ref_a_dur = audio_dur if (audio_dur is not None and audio_dur > 0.0) else info.duration_sec
        total_silence, max_silence = _parse_silencedetect_total(
            stderr_text,
            audio_duration_sec=ref_a_dur if ref_a_dur > 0.0 else None,
        )
        if total_silence > 0.0 and (
            (ref_a_dur > 0.0 and total_silence >= ref_a_dur * _SILENCE_WARN_FRACTION)
            or (
                max_silence >= _SILENCE_WARN_MIN_SEC
                and (ref_a_dur <= 0.0 or max_silence >= ref_a_dur * 0.50)
            )
        ):
            warnings.append(
                f"Dead/silent audio detected ({total_silence:.2f}s total, "
                f"longest {max_silence:.2f}s)."
            )

    return tuple(warnings), audio_dur, video_dur, av_delta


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


def resolve_custom_audio_path(custom_audio_path: Path | str | None) -> Path | None:
    """Validate and resolve an optional attached custom audio track path on disk."""
    if custom_audio_path is None:
        return None
    raw = str(custom_audio_path).strip()
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_file():
        raise FileNotFoundError(f"Custom audio file not found: {candidate}")
    return candidate.resolve()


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


def tighten_keep_intervals_for_loop(
    keep_intervals: Sequence[KeepInterval],
    words: Sequence[WordToken],
    *,
    max_tail_sec: float = _SEAMLESS_LOOP_TAIL_SEC,
    jump_cuts_enabled: bool = True,
) -> list[KeepInterval]:
    """Clamp trailing silence after the last spoken word to ``<= max_tail_sec``."""
    intervals = list(keep_intervals)
    if not intervals or not words:
        return intervals

    non_filler_ends: list[float] = []
    any_word_ends: list[float] = []
    for token in words:
        for seg in intervals:
            is_point = token.start == token.end and seg.start <= token.start <= seg.end
            ov_s = max(token.start, seg.start)
            ov_e = min(token.end, seg.end)
            if is_point or ov_e > ov_s + _MIN_INTERVAL_SEC:
                spoken_end = min(token.end, seg.end)
                any_word_ends.append(spoken_end)
                if not (jump_cuts_enabled and is_filler_word(token)):
                    non_filler_ends.append(spoken_end)

    candidate_ends = non_filler_ends if non_filler_ends else any_word_ends
    if not candidate_ends:
        return intervals

    last_word_end = max(candidate_ends)
    target_end = round(last_word_end + max(0.0, float(max_tail_sec)), 6)
    if intervals[-1].end <= target_end + _MIN_INTERVAL_SEC:
        return intervals

    tightened: list[KeepInterval] = []
    for seg in intervals:
        if seg.start >= target_end - _MIN_INTERVAL_SEC:
            continue
        clamped_end = min(seg.end, target_end)
        if clamped_end - seg.start > _MIN_INTERVAL_SEC:
            tightened.append(KeepInterval(start=seg.start, end=round(clamped_end, 6)))
    return tightened if tightened else intervals


def resolve_keep_intervals(
    request: RenderRequest,
    *,
    source_duration: float | None = None,
    settings: AppSettings | None = None,
    seamless_loop_enabled: bool | None = None,
) -> list[KeepInterval]:
    """Resolve non-empty source-clip ``KeepInterval`` spans for a ``RenderRequest``."""
    jump_cuts_enabled = (
        request.jump_cuts_enabled
        if "jump_cuts_enabled" in request.model_fields_set or settings is None
        else settings.highlight.jump_cuts_enabled
    )
    eff_seamless_loop = (
        bool(seamless_loop_enabled)
        if seamless_loop_enabled is not None
        else _resolve_bool_from_request(request, "seamless_loop_enabled")
    )
    eff_custom_audio_path = _resolve_custom_audio_path_from_request(request)
    source_words = request.words if request.words else request.clip.words

    if eff_custom_audio_path is not None:
        # Lock video continuously to [clip.start, clip.end] so 0.0s-anchored attached audio
        # and its .ass subtitles never drift from silence-based video chopping.
        if request.clip.end > request.clip.start:
            raw_intervals = [KeepInterval(start=request.clip.start, end=request.clip.end)]
        elif source_duration is not None and source_duration > 0.0:
            raw_intervals = [KeepInterval(start=0.0, end=source_duration)]
        elif request.keep_intervals:
            raw_intervals = [
                KeepInterval(
                    start=request.keep_intervals[0].start,
                    end=request.keep_intervals[-1].end,
                )
            ]
        else:
            raise RenderError(
                "Unable to determine keep_intervals: clip span is empty and source duration is 0."
            )
    elif request.keep_intervals:
        raw_intervals = list(request.keep_intervals)
    elif jump_cuts_enabled and request.clip.keep_intervals:
        raw_intervals = list(request.clip.keep_intervals)
    else:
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
    if eff_seamless_loop and source_words and eff_custom_audio_path is None:
        tightened = tighten_keep_intervals_for_loop(
            kept,
            source_words,
            max_tail_sec=_SEAMLESS_LOOP_TAIL_SEC,
            jump_cuts_enabled=jump_cuts_enabled,
        )
        mapper = TimelineMapper(tightened)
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


def _resolve_export_quality_from_request(request: RenderRequest) -> ExportQuality:
    if "export_quality" in request.model_fields_set:
        return request.export_quality
    if (
        "export_quality" in request.clip.model_fields_set
        or request.clip.export_quality != "1080p30"
    ):
        return request.clip.export_quality
    return request.export_quality


def _resolve_custom_audio_path_from_request(request: RenderRequest) -> str | None:
    if "custom_audio_path" in request.model_fields_set:
        cleaned = (request.custom_audio_path or "").strip()
        return cleaned or None
    clip_path = (request.clip.custom_audio_path or "").strip()
    return clip_path or None


def _resolve_custom_audio_mode_from_request(request: RenderRequest) -> CustomAudioMode:
    if "custom_audio_mode" in request.model_fields_set:
        return request.custom_audio_mode
    if (
        "custom_audio_mode" in request.clip.model_fields_set
        or request.clip.custom_audio_mode != "replace"
    ):
        return request.clip.custom_audio_mode
    return request.custom_audio_mode


def _resolve_custom_audio_volume_from_request(request: RenderRequest) -> float:
    if "custom_audio_volume" in request.model_fields_set:
        return float(request.custom_audio_volume)
    if (
        "custom_audio_volume" in request.clip.model_fields_set
        or abs(float(request.clip.custom_audio_volume) - 1.0) > 1e-6
    ):
        return float(request.clip.custom_audio_volume)
    return float(request.custom_audio_volume)


def resolve_export_dimensions_and_fps(
    export_quality: ExportQuality = "1080p30",
    *,
    aspect_ratio: AspectRatio = "9:16",
    base_width: int | None = None,
    base_height: int | None = None,
    base_fps: int = 30,
) -> tuple[int, int, int]:
    """Resolve target ``(width, height, fps)`` for ``export_quality`` and ``aspect_ratio``."""
    if export_quality not in _VALID_EXPORT_QUALITIES:
        raise ValueError(
            f"Unsupported export_quality {export_quality!r}; expected one of "
            f"{sorted(_VALID_EXPORT_QUALITIES)}."
        )
    aspect_w, aspect_h = resolve_aspect_dimensions(aspect_ratio)
    if export_quality == "4k30":
        return aspect_w * 2, aspect_h * 2, 30

    eff_w = ensure_even(base_width, minimum=2) if base_width is not None else aspect_w
    eff_h = ensure_even(base_height, minimum=2) if base_height is not None else aspect_h
    if export_quality == "1080p60":
        return eff_w, eff_h, 60
    return eff_w, eff_h, max(1, int(base_fps))


def _scale_brand_kit_for_canvas(
    kit: BrandKit,
    *,
    target_width: int,
    target_height: int,
    aspect_ratio: AspectRatio,
) -> BrandKit:
    """Proportionally scale ``BrandKit`` typography, margins, outline, and shadow for 4K."""
    del target_height  # Width ratio cleanly captures 1080p->4K scale across all aspect ratios.
    base_w, _ = resolve_aspect_dimensions(aspect_ratio)
    scale = target_width / float(base_w)
    if abs(scale - 1.0) < 1e-3:
        return kit

    _, _, base_cap_mv, base_hook_mv = resolve_ass_layout(aspect_ratio, brand_kit=kit)
    scaled_cap_mv = max(0, int(round(base_cap_mv * scale)))
    scaled_hook_mv = max(0, int(round(base_hook_mv * scale)))
    # Bypass ass_builder's 1080p default-margin sentinels (420 / 220) when PlayResY != 1920.
    if scaled_cap_mv == 420:
        scaled_cap_mv = 421
    if scaled_hook_mv == 220:
        scaled_hook_mv = 221

    return kit.model_copy(
        update={
            "font_size": max(1, int(round(kit.font_size * scale))),
            "outline_width": max(0, int(round(kit.outline_width * scale))),
            "shadow": max(0, int(round(kit.shadow * scale))),
            "margin_l": max(0, int(round(kit.margin_l * scale))),
            "margin_r": max(0, int(round(kit.margin_r * scale))),
            "margin_v": scaled_cap_mv,
            "hook_font_size": max(1, int(round(kit.hook_font_size * scale))),
            "hook_margin_v": scaled_hook_mv,
        }
    )


def compute_micro_sfx_events(
    *,
    output_duration: float,
    mapper: TimelineMapper,
    hook_banner_enabled: bool = False,
    hook_banner_text: str = "",
    broll_cues: Sequence[BRollCue] = (),
    punch_zoom_intervals: Sequence[tuple[float, float]] = (),
) -> list[tuple[str, float]]:
    """Compute post-jump-cut ``(sfx_name, trigger_sec)`` cues for Hook, B-roll, and zooms."""
    events: list[tuple[str, float]] = []
    if (
        hook_banner_enabled
        and (hook_banner_text or "").strip()
        and output_duration > _HOOK_SFX_START_SEC + _MIN_INTERVAL_SEC
    ):
        events.append(("pop", _HOOK_SFX_START_SEC))

    for cue in broll_cues:
        raw_path = (cue.asset_path or "").strip()
        if not raw_path:
            continue
        asset_path = Path(raw_path)
        if not asset_path.is_file() or asset_path.stat().st_size <= 0:
            continue
        mapped = mapper.map_interval(cue.start, cue.end)
        if mapped is None or mapped[1] - mapped[0] <= _MIN_INTERVAL_SEC:
            continue
        mapped_start = mapper.map_time(cue.start)
        trigger_t = mapped_start if mapped_start is not None else mapped[0]
        if 0.0 <= trigger_t < output_duration - _MIN_INTERVAL_SEC:
            events.append(("whoosh", round(float(trigger_t), 6)))

    for pz_start, _pz_end in punch_zoom_intervals:
        trigger_t = float(pz_start)
        if 0.0 <= trigger_t < output_duration - _MIN_INTERVAL_SEC:
            events.append(("tick_zoom", round(trigger_t, 6)))

    seen: set[tuple[str, int]] = set()
    deduped: list[tuple[str, float]] = []
    for name, ts in sorted(events, key=lambda item: (item[1], item[0])):
        delay_ms = max(0, int(round(ts * 1000.0)))
        key = (name, delay_ms)
        if key in seen:
            continue
        seen.add(key)
        deduped.append((name, ts))
    return deduped


def _resolve_frame_aspect(target_width: int, target_height: int) -> AspectRatio:
    if target_width == target_height:
        return "1:1"
    if target_width * 5 == target_height * 4:
        return "4:5"
    if target_width * 9 == target_height * 16:
        return "16:9"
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


def _is_fit_blur_bg_plan(layout_plan: LayoutPlan | None) -> bool:
    return layout_plan is not None and (
        layout_plan.layout_mode == "fit_blur_bg" or layout_plan.mode == "fit_blur_bg"
    )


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
    return is_split or is_pip or _is_fit_blur_bg_plan(layout_plan)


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
    """Build fit_blur_bg/split/PiP framing safely even when target dims differ from plan."""
    if _is_fit_blur_bg_plan(layout_plan):
        return (
            f"[vcut]split=2[vbg_src][vfg_src];"
            f"[vbg_src]scale={target_width}:{target_height}:"
            f"force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={target_width}:{target_height},boxblur=20:2,setsar=1[vbg];"
            f"[vfg_src]scale={target_width}:{target_height}:"
            f"force_original_aspect_ratio=decrease:flags=lanczos,setsar=1[vfg];"
            f"[vbg][vfg]overlay=(W-w)/2:(H-h)/2:shortest=1[vframed]"
        )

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
    base_dim = min(target_width, target_height)
    pip_w = ensure_even(base_dim * 0.30, minimum=2)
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
    scale: float = 1.0,
    output_label: str = "vout",
) -> tuple[list[str], list[str], int]:
    """Build optional top-right image or drawtext watermark filter steps."""
    filters: list[str] = []
    extra_args: list[str] = []
    opacity = max(0.0, min(1.0, float(brand_kit.watermark_opacity)))
    eff_scale = max(0.5, float(scale))
    pad = max(16, int(round(40.0 * eff_scale)))

    if watermark_file is not None:
        wm_idx = next_input_idx
        next_input_idx += 1
        extra_args.extend(["-i", str(watermark_file)])
        scale_chain = (
            f"scale=trunc(iw*{eff_scale:.3f}/2)*2:trunc(ih*{eff_scale:.3f}/2)*2:flags=lanczos,"
            if abs(eff_scale - 1.0) >= 1e-3
            else ""
        )
        if opacity < _OPAQUE_ALPHA_THRESHOLD or scale_chain:
            alpha_part = (
                f",colorchannelmixer=aa={opacity:.3f}"
                if opacity < _OPAQUE_ALPHA_THRESHOLD
                else ""
            )
            filters.append(f"[{wm_idx}:v]{scale_chain}format=rgba{alpha_part}[vwm]")
            filters.append(f"[{curr_v}][vwm]overlay=W-w-{pad}:{pad}[{output_label}]")
        else:
            filters.append(f"[{curr_v}][{wm_idx}:v]overlay=W-w-{pad}:{pad}[{output_label}]")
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

        wm_fontsize = max(12, int(round(36.0 * eff_scale)))
        filters.append(
            f"[{curr_v}]drawtext={font_opt}text='{escaped_text}':expansion=none:"
            f"fontsize={wm_fontsize}:fontcolor=white@{opacity:.3f}:"
            f"x=w-tw-{pad}:y={pad}[{output_label}]"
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
    sfx_inputs: Sequence[tuple[str, Path, float]] = (),
    seamless_loop_enabled: bool = False,
    custom_audio_file: Path | None = None,
    custom_audio_mode: CustomAudioMode = "replace",
    custom_audio_volume: float = 1.0,
    mastering_mode: MasteringMode = "fast",
    output_label: str = "aout",
) -> tuple[list[str], list[str], int]:
    """Build voice mastering, custom audio attach/mix, bleep, music ducking, SFX, and fade."""
    filters: list[str] = []
    extra_args: list[str] = []
    bleep_expr = "+".join(f"between(t,{s:.6f},{e:.6f})" for s, e in profanity_intervals)
    voice_master_chain = _build_voice_mastering_chain(mastering_mode)

    has_post_audio = bool(sfx_inputs) or bool(seamless_loop_enabled)
    base_label = f"{output_label}_base" if has_post_audio else output_label

    has_voice = False
    if custom_audio_file is not None:
        ca_idx = next_input_idx
        next_input_idx += 1
        extra_args.extend(["-i", str(custom_audio_file)])
        filters.append(
            f"[{ca_idx}:a]atrim=start=0:end={output_duration:.6f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates=48000:channel_layouts=stereo,"
            f"apad=whole_dur={output_duration:.6f},atrim=0:{output_duration:.6f},"
            f"{voice_master_chain},volume={float(custom_audio_volume):.3f}[acustom]"
        )
        if custom_audio_mode == "mix" and has_audio:
            filters.append(
                "[acut]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"{voice_master_chain},volume=0.35[acut_mix]"
            )
            filters.append(
                "[acut_mix][acustom]amix=inputs=2:duration=first:normalize=0[avoice]"
            )
        else:
            filters.append("[acustom]anull[avoice]")
        has_voice = True

    music_chain = ""
    if music_file is not None:
        music_idx = next_input_idx
        next_input_idx += 1
        extra_args.extend(["-stream_loop", "-1", "-i", str(music_file)])
        music_chain = (
            f"[{music_idx}:a]atrim=start=0:end={output_duration:.6f},"
            f"asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={music_volume:.3f}"
        )

    if custom_audio_file is None and has_audio:
        filters.append(
            "[acut]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"{voice_master_chain}[avoice]"
        )
        has_voice = True

    if music_file is not None:
        if not has_voice:
            filters.append(f"{music_chain}[{base_label}]")
        else:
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
                filters.append(
                    "[av_muted][ableep]amix=inputs=2:duration=first:normalize=0[av_mix]"
                )
            else:
                filters.append("[avoice]asplit=2[av_sc][av_mix]")

            filters.append(f"{music_chain}[amusic]")
            filters.append(
                f"[amusic][av_sc]sidechaincompress=threshold={duck_threshold:g}:"
                f"ratio={duck_ratio:g}:attack=20:release=250[aducked]"
            )
            if bleep_expr:
                filters.append(
                    f"[av_mix][aducked]amix=inputs=2:duration=first:normalize=0[{base_label}]"
                )
            else:
                filters.append(
                    f"[av_mix][aducked]amix=inputs=2:duration=first:"
                    f"dropout_transition=2[{base_label}]"
                )
    elif has_voice:
        if bleep_expr:
            filters.append(
                "[avoice]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
                f"asetnsamples=n=1024:p=0,volume=0:enable='{bleep_expr}':eval=frame[av_muted]"
            )
            filters.append(
                f"sine=frequency=1000:sample_rate=48000:duration={output_duration:.6f},"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume='if({bleep_expr},0.20,0)':eval=frame[ableep]"
            )
            filters.append(
                f"[av_muted][ableep]amix=inputs=2:duration=first:normalize=0[{base_label}]"
            )
        else:
            filters.append(f"[avoice]anull[{base_label}]")
    else:
        filters.append(
            f"anullsrc=channel_layout=stereo:sample_rate=48000,"
            f"atrim=duration={output_duration:.6f}[{base_label}]"
        )

    if has_post_audio:
        if sfx_inputs:
            sfx_labels: list[str] = []
            for idx, (_sfx_name, sfx_path, trigger_sec) in enumerate(sfx_inputs):
                sfx_idx = next_input_idx
                next_input_idx += 1
                extra_args.extend(["-i", str(sfx_path)])
                delay_ms = max(0, int(round(float(trigger_sec) * 1000.0)))
                lbl = f"asfx_{idx}"
                filters.append(
                    f"[{sfx_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                    f"adelay={delay_ms}|{delay_ms},volume=-16dB[{lbl}]"
                )
                sfx_labels.append(f"[{lbl}]")

            sfx_out_label = f"{output_label}_sfx" if seamless_loop_enabled else output_label
            amix_inputs = f"[{base_label}]{''.join(sfx_labels)}"
            filters.append(
                f"{amix_inputs}amix=inputs={1 + len(sfx_labels)}:"
                f"duration=first:normalize=0[{sfx_out_label}]"
            )
        else:
            sfx_out_label = base_label

        if seamless_loop_enabled:
            fade_d = min(_SEAMLESS_LOOP_FADE_SEC, max(0.001, float(output_duration) / 2.0))
            fade_out_st = max(0.0, float(output_duration) - fade_d)
            filters.append(
                f"[{sfx_out_label}]afade=t=in:st=0:d={fade_d:.6f},"
                f"afade=t=out:st={fade_out_st:.6f}:d={fade_d:.6f}[{output_label}]"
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
    micro_sfx_enabled: bool = False,
    color_polish_enabled: bool = False,
    progress_bar_enabled: bool = False,
    seamless_loop_enabled: bool = False,
    export_quality: ExportQuality = "1080p30",
    hook_banner_text: str | None = None,
    sfx_dir: Path | str | None = None,
    words: Sequence[WordToken] = (),
    emphasis_words: Sequence[str] = (),
    intro_path: Path | str | None = None,
    intro_info: MediaProbeInfo | None = None,
    outro_path: Path | str | None = None,
    outro_info: MediaProbeInfo | None = None,
    custom_audio_path: Path | str | None = None,
    custom_audio_mode: CustomAudioMode = "replace",
    custom_audio_volume: float = 1.0,
    mastering_mode: MasteringMode | None = None,
    settings: AppSettings | None = None,
) -> FiltergraphBuildResult:
    """Assemble the complete single-pass FFmpeg ``filter_complex`` graph and extra inputs."""
    if export_quality not in _VALID_EXPORT_QUALITIES:
        raise ValueError(
            f"Unsupported export_quality {export_quality!r}; expected one of "
            f"{sorted(_VALID_EXPORT_QUALITIES)}."
        )
    if custom_audio_mode not in ("replace", "mix"):
        raise ValueError(
            f"custom_audio_mode must be 'replace' or 'mix', got {custom_audio_mode!r}"
        )
    if (
        isinstance(custom_audio_volume, bool)
        or not math.isfinite(custom_audio_volume)
        or not 0.0 <= float(custom_audio_volume) <= 2.0
    ):
        raise ValueError(
            f"custom_audio_volume must be in [0.0, 2.0], got {custom_audio_volume!r}"
        )

    resolved_custom_audio = resolve_custom_audio_path(custom_audio_path)

    effective_keeps = list(keep_intervals)
    if (
        timeline_mapper is None
        and seamless_loop_enabled
        and words
        and resolved_custom_audio is None
    ):
        effective_keeps = tighten_keep_intervals_for_loop(
            effective_keeps,
            words,
            max_tail_sec=_SEAMLESS_LOOP_TAIL_SEC,
        )
    mapper = timeline_mapper if timeline_mapper is not None else TimelineMapper(effective_keeps)
    kept = list(mapper.kept_intervals)
    if not kept or mapper.output_duration <= 0.0:
        raise ValueError("keep_intervals must contain at least one positive-duration interval.")

    if target_width is not None and target_height is not None:
        eff_w = ensure_even(target_width, minimum=2)
        eff_h = ensure_even(target_height, minimum=2)
        eff_ratio = aspect_ratio or _resolve_frame_aspect(eff_w, eff_h)
        eff_fps = 60 if export_quality == "1080p60" else max(1, int(fps))
    else:
        base_ratio = aspect_ratio or (
            layout_plan.aspect_ratio if layout_plan is not None else "9:16"
        )
        base_w = (
            layout_plan.target_width
            if layout_plan is not None and base_ratio == "9:16"
            else None
        )
        base_h = (
            layout_plan.target_height
            if layout_plan is not None and base_ratio == "9:16"
            else None
        )
        eff_w, eff_h, eff_fps = resolve_export_dimensions_and_fps(
            export_quality,
            aspect_ratio=base_ratio,
            base_width=base_w,
            base_height=base_h,
            base_fps=fps,
        )
        eff_ratio = base_ratio

    aspect_base_w, _ = resolve_aspect_dimensions(eff_ratio)
    canvas_scale = max(0.5, eff_w / float(aspect_base_w))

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

    eff_layout_plan = _normalize_layout_plan_for_render(
        layout_plan,
        target_width=eff_w,
        target_height=eff_h,
        aspect_ratio=eff_ratio,
        is_retention_split=is_retention_split,
        retention_background=(
            str(resolved_bg_path)
            if resolved_bg_path is not None
            else (layout_plan.retention_background if layout_plan is not None else None)
        ),
    )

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
    has_any_voice = has_audio or resolved_custom_audio is not None
    profanity_intervals = (
        extract_profanity_intervals(words, mapper)
        if profanity_bleep_enabled and has_any_voice
        else []
    )

    sfx_events: list[tuple[str, float]] = []
    sfx_audio_inputs: list[tuple[str, Path, float]] = []
    if micro_sfx_enabled:
        sfx_events = compute_micro_sfx_events(
            output_duration=mapper.output_duration,
            mapper=mapper,
            hook_banner_enabled=kit.hook_banner_enabled,
            hook_banner_text=hook_banner_text or "",
            broll_cues=[cue for cue, _, _, _ in valid_broll],
            punch_zoom_intervals=punch_intervals,
        )
        if sfx_events:
            sfx_pack = ensure_sfx_pack(sfx_dir)
            sfx_audio_inputs = [
                (name, sfx_pack[name], trigger_t) for name, trigger_t in sfx_events
            ]

    filters: list[str] = []
    extra_input_args: list[str] = []
    next_input_idx = 1

    # 1. Jump-cut trim/atrim + concat (omit [0:a]/[acut] when custom audio replaces source audio)
    use_source_audio = has_audio and not (
        resolved_custom_audio is not None and custom_audio_mode == "replace"
    )
    seg_count = len(kept)
    concat_inputs: list[str] = []
    for idx, seg in enumerate(kept):
        filters.append(
            f"[0:v]trim=start={seg.start:.6f}:end={seg.end:.6f},setpts=PTS-STARTPTS[vseg_{idx}]"
        )
        if use_source_audio:
            filters.append(
                f"[0:a]atrim=start={seg.start:.6f}:end={seg.end:.6f},"
                f"asetpts=PTS-STARTPTS[aseg_{idx}]"
            )
            concat_inputs.append(f"[vseg_{idx}][aseg_{idx}]")
        else:
            concat_inputs.append(f"[vseg_{idx}]")

    if use_source_audio:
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
                fps=eff_fps,
                layout_plan=eff_layout_plan,
                sendcmd_path=sendcmd_path,
                aspect_ratio=eff_ratio,
            )
        )
    else:
        filters.append(
            _build_framing_stage(
                eff_layout_plan,
                target_width=eff_w,
                target_height=eff_h,
                sendcmd_path=sendcmd_path,
                aspect_ratio=eff_ratio,
            )
        )

    has_post_scale = (
        bool(color_polish_enabled)
        or bool(punch_intervals)
        or bool(valid_broll)
        or has_captions
        or has_watermark
        or bool(progress_bar_enabled)
    )
    base_label = "vbase" if has_post_scale else final_main_v
    fps_chain = f",fps={eff_fps}" if eff_fps != 30 else ""
    filters.append(f"[vframed]scale={eff_w}:{eff_h}:flags=lanczos,setsar=1{fps_chain}[{base_label}]")
    curr_v = base_label

    # 2a. Optional Studio Color Polish (applied BEFORE punch-zoom, B-roll, captions, and overlays)
    if color_polish_enabled:
        has_after_cp = (
            bool(punch_intervals)
            or bool(valid_broll)
            or has_captions
            or has_watermark
            or bool(progress_bar_enabled)
        )
        next_v = "vpolish" if has_after_cp else final_main_v
        filters.append(
            f"[{curr_v}]eq=contrast=1.05:saturation=1.10:brightness=0.01,"
            f"unsharp=3:3:0.35:3:3:0.0[{next_v}]"
        )
        curr_v = next_v

    # 2b. Optional Pattern-Interrupt Punch-In Zoom (constant dims via split+scale+crop+overlay)
    if punch_intervals:
        has_after_pz = (
            bool(valid_broll)
            or has_captions
            or has_watermark
            or bool(progress_bar_enabled)
        )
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
        is_last_video = (
            idx == len(valid_broll) - 1
            and not has_captions
            and not has_watermark
            and not progress_bar_enabled
        )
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
        has_after_ass = has_watermark or bool(progress_bar_enabled)
        next_v = "vcapped" if has_after_ass else final_main_v
        filters.append(f"[{curr_v}]{ass_expr}[{next_v}]")
        curr_v = next_v

    # 5. Optional Brand Kit watermark
    if has_watermark:
        wm_out_label = "vwm_out" if progress_bar_enabled else final_main_v
        wm_filters, wm_args, next_input_idx = _build_watermark_filters(
            curr_v=curr_v,
            next_input_idx=next_input_idx,
            brand_kit=kit,
            watermark_file=watermark_file,
            font_config=font_config,
            scale=canvas_scale,
            output_label=wm_out_label,
        )
        filters.extend(wm_filters)
        extra_input_args.extend(wm_args)
        curr_v = wm_out_label

    # 5b. Optional Retention Progress Bar along top edge (FFmpeg 6.1 & 8.1 smooth per-frame x)
    if progress_bar_enabled:
        bar_h = max(4, ensure_even(round(4.0 * canvas_scale), minimum=4))
        safe_dur = max(0.05, float(mapper.output_duration))
        filters.append(
            f"color=c={_PROGRESS_BAR_COLOR}:s={eff_w}x{bar_h}:r=1:d=1.0,"
            f"format=yuva420p,colorchannelmixer=aa={_PROGRESS_BAR_ALPHA:.2f}[vbar]"
        )
        filters.append(
            f"[{curr_v}][vbar]overlay=x='-w+w*min(t/{safe_dur:.6f},1)':"
            f"y=0:eof_action=repeat[{final_main_v}]"
        )
        curr_v = final_main_v

    # 6. Voice mastering + profanity bleep + music ducking + micro-SFX + loop fade
    eff_mastering_mode: MasteringMode = (
        mastering_mode
        if mastering_mode is not None
        else (settings.audio.mastering_mode if settings is not None else "fast")
    )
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
        sfx_inputs=sfx_audio_inputs,
        seamless_loop_enabled=seamless_loop_enabled,
        custom_audio_file=resolved_custom_audio,
        custom_audio_mode=custom_audio_mode,
        custom_audio_volume=float(custom_audio_volume),
        mastering_mode=eff_mastering_mode,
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
                fps=eff_fps,
                filters=filters,
            )
            concat_segments.append(intro_pair)
            total_duration += intro_dur

        filters.append(
            f"[vmain]scale={eff_w}:{eff_h}:flags=lanczos,setsar=1,"
            f"fps={eff_fps},format=yuv420p,setpts=PTS-STARTPTS[vmain_norm]"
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
                fps=eff_fps,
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
        sfx_events=sfx_events,
        color_polish_enabled=bool(color_polish_enabled),
        progress_bar_enabled=bool(progress_bar_enabled),
        seamless_loop_enabled=bool(seamless_loop_enabled),
        export_quality=export_quality,
        intro_path=str(resolved_intro_path) if resolved_intro_path is not None else None,
        outro_path=str(resolved_outro_path) if resolved_outro_path is not None else None,
        custom_audio_path=(
            str(resolved_custom_audio) if resolved_custom_audio is not None else None
        ),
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

    eff_custom_audio_path = resolve_custom_audio_path(
        _resolve_custom_audio_path_from_request(request)
    )
    eff_custom_audio_mode = _resolve_custom_audio_mode_from_request(request)
    eff_custom_audio_volume = _resolve_custom_audio_volume_from_request(request)

    source_info = probe_media_streams(source_path, ffprobe_bin=resolved_ffprobe)
    eff_aspect_ratio = _resolve_aspect_ratio_from_request(request)
    eff_retention_bg = _resolve_retention_bg_from_request(request)
    eff_punch_zoom = _resolve_bool_from_request(request, "punch_zoom_enabled")
    eff_profanity_bleep = _resolve_bool_from_request(request, "profanity_bleep_enabled")
    eff_micro_sfx = _resolve_bool_from_request(request, "micro_sfx_enabled")
    eff_color_polish = _resolve_bool_from_request(request, "color_polish_enabled")
    eff_progress_bar = _resolve_bool_from_request(request, "progress_bar_enabled")
    eff_seamless_loop = _resolve_bool_from_request(request, "seamless_loop_enabled")
    eff_export_quality = _resolve_export_quality_from_request(request)
    eff_mastering_mode: MasteringMode = cfg.audio.mastering_mode
    proc_scope = (request.collection or "default").strip() or "default"

    if eff_custom_audio_path is not None and eff_custom_audio_mode == "replace":
        effective_request = request.model_copy(update={"jump_cuts_enabled": False})
    else:
        effective_request = request

    keep_intervals = resolve_keep_intervals(
        effective_request,
        source_duration=source_info.duration_sec,
        settings=cfg,
        seamless_loop_enabled=eff_seamless_loop,
    )
    mapper = TimelineMapper(keep_intervals)

    out_path = _resolve_output_path(request, settings=cfg, work_dir=work_dir)

    if eff_aspect_ratio != "9:16":
        base_w, base_h = resolve_aspect_dimensions(eff_aspect_ratio)
    elif request.layout_plan is not None:
        base_w = ensure_even(request.layout_plan.target_width, minimum=2)
        base_h = ensure_even(request.layout_plan.target_height, minimum=2)
    else:
        base_w = ensure_even(cfg.render.target_width, minimum=2)
        base_h = ensure_even(cfg.render.target_height, minimum=2)

    base_fps = (
        request.fps
        if "fps" in request.model_fields_set or settings is None
        else cfg.render.fps
    )
    target_w, target_h, effective_fps = resolve_export_dimensions_and_fps(
        eff_export_quality,
        aspect_ratio=eff_aspect_ratio,
        base_width=base_w,
        base_height=base_h,
        base_fps=base_fps,
    )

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

    kit = request.brand_kit
    source_words = request.words if request.words else request.clip.words
    if not source_words and eff_custom_audio_path is not None and request.clip.custom_audio_words:
        anchor = keep_intervals[0].start
        clip_end_bound = keep_intervals[-1].end
        source_words = [
            w.model_copy(
                update={
                    "start": round(anchor + w.start, 6),
                    "end": min(clip_end_bound, round(anchor + w.end, 6)),
                }
            )
            for w in request.clip.custom_audio_words
            if (
                anchor + w.start < clip_end_bound
                and min(clip_end_bound, anchor + w.end) > anchor + w.start
            )
        ]
    font_cfg = resolve_font_config(kit)
    watermark_font_cfg = (
        resolve_font_config(kit, text=kit.watermark_text)
        if (kit.watermark_text or "").strip()
        else font_cfg
    )

    captions_path: Path | None = None
    if request.burn_captions and (kit.captions_enabled or kit.hook_banner_enabled):
        captions_path = out_path.with_suffix(".ass")
        ass_kit = _scale_brand_kit_for_canvas(
            kit,
            target_width=target_w,
            target_height=target_h,
            aspect_ratio=eff_aspect_ratio,
        )
        # Pass source-clip words + TimelineMapper once so ass_builder avoids double-mapping.
        write_ass_file(
            captions_path,
            source_words,
            brand_kit=ass_kit,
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
            micro_sfx_enabled=eff_micro_sfx,
            color_polish_enabled=eff_color_polish,
            progress_bar_enabled=eff_progress_bar,
            seamless_loop_enabled=eff_seamless_loop,
            export_quality=eff_export_quality,
            hook_banner_text=request.clip.hook_banner,
            words=source_words,
            emphasis_words=request.clip.emphasis_words,
            intro_path=intro_path,
            intro_info=intro_info,
            outro_path=outro_path,
            outro_info=outro_info,
            custom_audio_path=eff_custom_audio_path,
            custom_audio_mode=eff_custom_audio_mode,
            custom_audio_volume=eff_custom_audio_volume,
            mastering_mode=eff_mastering_mode,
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

        hwaccel_args = ["-hwaccel", "auto"] if _is_real_file_input(source_path) else []
        encoder_out_args = list(selected_encoder.output_args)
        faststart_args = (
            []
            if any(arg == "-movflags" or arg.startswith("-movflags=") for arg in encoder_out_args)
            else ["-movflags", "+faststart"]
        )

        cmd = [
            resolved_ffmpeg,
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            *thread_cap_args,
            *hwaccel_args,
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
            *encoder_out_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            *faststart_args,
            "-shortest",
            str(out_path),
        ]

        if subprocess.run is not _ORIG_SUBPROCESS_RUN:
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
                raise FileNotFoundError(
                    f"Required executable not found: {resolved_ffmpeg}"
                ) from exc
        else:
            proc = _run_popen_captured(cmd, scope=proc_scope)

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit status {proc.returncode}"
            raise RenderError(f"FFmpeg single-pass render failed for {out_path}: {detail}")

    if not out_path.is_file() or out_path.stat().st_size <= 0:
        raise RenderError(f"FFmpeg did not produce a non-empty output file: {out_path}")

    out_info = _probe_output_info_safe(
        out_path,
        fg_spec.output_duration,
        ffprobe_bin=resolved_ffprobe,
    )
    duration_sec = (
        out_info.duration_sec
        if (out_info is not None and out_info.duration_sec > 0.0)
        else max(0.0, float(fg_spec.output_duration))
    )
    quality_warnings, audio_dur_sec, video_dur_sec, av_delta_sec = inspect_output_quality(
        out_path,
        output_info=out_info,
        ffmpeg_bin=resolved_ffmpeg,
        ffprobe_bin=resolved_ffprobe,
        scope=proc_scope,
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
        quality_warnings=quality_warnings,
        collection=proc_scope,
        audio_duration_sec=audio_dur_sec,
        video_duration_sec=video_dur_sec,
        av_duration_delta_sec=av_delta_sec,
    )


__all__ = [
    "FiltergraphBuildResult",
    "MediaProbeInfo",
    "PROFANITY_WORDS",
    "RenderError",
    "build_single_pass_filtergraph",
    "cancel_active_processes",
    "compute_micro_sfx_events",
    "compute_punch_zoom_intervals",
    "escape_ffmpeg_drawtext_text",
    "extract_profanity_intervals",
    "inspect_output_quality",
    "list_active_process_pids",
    "probe_media_streams",
    "register_active_process",
    "render_clip",
    "resolve_background_path",
    "resolve_brand_clip_path",
    "resolve_custom_audio_path",
    "resolve_export_dimensions_and_fps",
    "resolve_keep_intervals",
    "resolve_music_path",
    "resolve_watermark_path",
    "tighten_keep_intervals_for_loop",
    "unregister_active_process",
]
