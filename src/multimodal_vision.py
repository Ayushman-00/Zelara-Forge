"""Low-CPU 320px multi-signal timeline fusion and free-tier batched Gemini vision curation."""

from __future__ import annotations

import base64
import email.utils
import inspect
import io
import math
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.api_router import ApiMode, normalize_api_mode, resolve_vision_backend
from src.config import AppSettings, load_settings
from src.contracts import (
    BRollCue,
    ClipCandidate,
    CurationMode,
    HeatmapPeak,
    ResolvedCurationMode,
    Transcript,
    ViralityBreakdown,
    VisionCurationMode,
    VocalPeak,
)
from src.curator import (
    DEFAULT_PRE_ROLL_SEC,
    DEFAULT_TAIL_PAD_SEC,
    compute_target_clip_count,
    deduplicate_candidates,
)
from src.ffmpeg_utils import resolve_ffmpeg_binary
from src.vision_probe import (
    FrameObservation,
    ShotInterval,
    _drain_stream_text,
    _read_exact_into,
    _resolve_pipe_shot_threshold,
    build_shot_intervals,
    compute_frame_motion,
    compute_scaled_height,
    probe_video_metadata,
)

DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_SCENE_THRESHOLD = 0.30
DEFAULT_GEMINI_TIMEOUT_SEC = 60.0
DEFAULT_TIMELINE_BUCKET_SEC = 0.5
DEFAULT_CONTACT_SHEET_GRID = 4
DEFAULT_MAX_RETRY_ATTEMPTS = 2
_MIN_CANDIDATE_SPAN_SEC = 0.50
_STATIC_MOTION_EPS = 1e-3
_SIGNAL_ACTIVE_THRESHOLD = 0.25

_FUSION_BASE_WEIGHTS: dict[str, float] = {
    "motion_burst": 0.30,
    "shot_density": 0.22,
    "vocal_peak": 0.22,
    "heatmap": 0.16,
    "face_expression": 0.10,
}

_SIGNAL_LABELS: dict[str, str] = {
    "motion_burst": "motion peak",
    "shot_density": "shot cut burst",
    "vocal_peak": "vocal spike",
    "heatmap": "heatmap peak",
    "face_expression": "expression shift",
}


class MultimodalVisionError(RuntimeError):
    """Raised when 320px visual probing, Gemini multimodal API, or schema parsing fails."""


class _FrozenVisionCuratorModel(BaseModel):
    """Immutable base model for multimodal visual curation payloads."""

    model_config = ConfigDict(frozen=True)


def _coerce_clamped_int(value: Any, *, low: int, high: int) -> int:
    """Coerce numeric score inputs into an integer clamped to ``[low, high]``."""
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric score, got bool: {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Expected finite numeric score, got {value!r}")
    return min(high, max(low, int(round(parsed))))


def format_mmss(seconds: float) -> str:
    """Format a non-negative timestamp in seconds as ``MM:SS``."""
    total_sec = max(0, int(round(seconds)))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


class MultimodalClipItem(BaseModel):
    """Strict structured highlight candidate returned by Gemini multimodal vision."""

    model_config = ConfigDict(extra="forbid")

    start_sec: float = Field(ge=0.0, description="Start timestamp in source-clip seconds.")
    end_sec: float = Field(ge=0.0, description="End timestamp in source-clip seconds.")
    virality_score: int = Field(description="Overall virality score (0-99).")
    hook: int = Field(description="Visual hook strength score (0-25).")
    flow: int = Field(description="Pacing and flow score (0-25).")
    emotion: int = Field(description="Emotional / curiosity resonance score (0-25).")
    shareability: int = Field(description="Shareability score (0-25).")
    rationale: str = Field(default="", description="Concise 1-line rationale.")
    hook_banner: str = Field(default="", description="3-6 punchy words for opening hook banner.")
    title: str = Field(default="", description="Catchy YouTube Shorts title.")
    description: str = Field(default="", description="Concise Shorts description.")
    hashtags: list[str] = Field(default_factory=list, description="3-5 relevant hashtags.")
    broll_queries: list[str] = Field(
        default_factory=list,
        description="0-2 concise stock B-roll search queries.",
    )

    @field_validator("hook", "flow", "emotion", "shareability", mode="before")
    @classmethod
    def _clamp_subscore(cls, value: Any) -> int:
        return _coerce_clamped_int(value, low=0, high=25)

    @field_validator("virality_score", mode="before")
    @classmethod
    def _clamp_virality(cls, value: Any) -> int:
        return _coerce_clamped_int(value, low=0, high=99)


class MultimodalClipBatch(BaseModel):
    """Structured batch response returned by Gemini multimodal curation."""

    model_config = ConfigDict(extra="forbid")

    clips: list[MultimodalClipItem] = Field(
        default_factory=list,
        description="Selected visual Shorts candidates in source-clip seconds.",
    )


class SampledKeyframe(_FrozenVisionCuratorModel):
    """320px JPEG keyframe or peak-anchored 4x4 contact sheet in source-clip seconds."""

    timestamp_sec: float = Field(ge=0.0)
    jpeg_bytes: bytes = Field(min_length=1)
    window_start_sec: float | None = None
    window_end_sec: float | None = None
    cell_timestamps: tuple[float, ...] = ()


class MotionSample(_FrozenVisionCuratorModel):
    """Per-frame 320px motion telemetry anchored in source-clip seconds."""

    timestamp_sec: float = Field(ge=0.0)
    motion_energy: float = Field(ge=0.0, le=1.0)


class VisualSamplingResult(_FrozenVisionCuratorModel):
    """Combined 320px contact sheets, shot boundaries, and motion over ``[eff_start, eff_end]``."""

    keyframes: list[SampledKeyframe]
    shots: list[ShotInterval]
    shot_cuts: list[float]
    motion_samples: list[MotionSample]


class FusedTimeline(_FrozenVisionCuratorModel):
    """Normalized multi-signal energy series aligned on a 0.5s source-time bucket grid."""

    bucket_sec: float = Field(default=DEFAULT_TIMELINE_BUCKET_SEC, gt=0.0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    num_buckets: int = Field(ge=1)
    shot_density: tuple[float, ...]
    motion_burst: tuple[float, ...]
    vocal_peak: tuple[float, ...]
    heatmap: tuple[float, ...]
    face_expression: tuple[float, ...]
    fused_score: tuple[float, ...]
    active_signals: tuple[str, ...] = ()


class GeminiRPMLimiter:
    """Thread-safe requests-per-minute pacer for free-tier Gemini vision calls."""

    def __init__(
        self,
        rpm_limit: int,
        *,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if isinstance(rpm_limit, bool) or int(rpm_limit) < 1:
            raise ValueError(f"rpm_limit must be an integer >= 1, got {rpm_limit!r}")
        self.rpm_limit = int(rpm_limit)
        self.min_interval_sec = 60.0 / float(self.rpm_limit)
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._next_allowed_at = 0.0

    def acquire(self) -> float:
        """Block until the next request slot is permitted; return seconds waited."""
        with self._lock:
            now = float(self._time_fn())
            wait_sec = max(0.0, self._next_allowed_at - now)
            scheduled = now + wait_sec
            self._next_allowed_at = scheduled + self.min_interval_sec
        if wait_sec > 0.0:
            self._sleep_fn(wait_sec)
        return wait_sec


def _parse_retry_after_seconds(header_value: str | None) -> float | None:
    """Parse HTTP ``Retry-After`` header (seconds or HTTP-date) clamped to ``[0.5, 60.0]``."""
    if not header_value:
        return None
    cleaned = header_value.strip()
    if not cleaned:
        return None
    try:
        secs = float(cleaned)
        if math.isfinite(secs):
            return min(60.0, max(0.5, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if math.isfinite(delta):
            return min(60.0, max(0.5, delta))
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def _validate_finite_nonneg(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def _normalize_array_01(arr: np.ndarray) -> tuple[float, ...]:
    if arr.size == 0:
        return (0.0,)
    peak = float(np.max(arr))
    if peak <= 1e-9 or not math.isfinite(peak):
        return tuple(0.0 for _ in range(int(arr.size)))
    normed = np.clip(arr / peak, 0.0, 1.0)
    return tuple(round(float(v), 4) for v in normed)


def _bucket_index(ts_sec: float, start_sec: float, bucket_sec: float, num_buckets: int) -> int:
    idx = int(max(0.0, ts_sec - start_sec) // bucket_sec)
    return min(num_buckets - 1, max(0, idx))


def fuse_timeline_signals(
    eff_start: float,
    eff_end: float,
    *,
    bucket_sec: float = DEFAULT_TIMELINE_BUCKET_SEC,
    motion_samples: Sequence[MotionSample] = (),
    shot_cuts: Sequence[float] = (),
    vocal_rms_buckets: Sequence[float] | None = None,
    vocal_peaks: Sequence[VocalPeak] = (),
    heatmap_peaks: Sequence[HeatmapPeak] = (),
    face_observations: Sequence[FrameObservation] | None = None,
) -> FusedTimeline:
    """Fuse normalized local signals onto a 0.5s source-time timeline bucket grid."""
    if bucket_sec <= 0.0:
        raise ValueError(f"bucket_sec must be > 0, got {bucket_sec!r}")
    span = max(bucket_sec, eff_end - eff_start)
    num_buckets = max(1, int(math.ceil(span / bucket_sec)))

    motion_arr = np.zeros(num_buckets, dtype=np.float64)
    for sample in motion_samples:
        if eff_start <= sample.timestamp_sec <= eff_end:
            idx = _bucket_index(sample.timestamp_sec, eff_start, bucket_sec, num_buckets)
            motion_arr[idx] = max(motion_arr[idx], float(sample.motion_energy))

    shot_arr = np.zeros(num_buckets, dtype=np.float64)
    for cut_ts in shot_cuts:
        if eff_start <= cut_ts <= eff_end:
            idx = _bucket_index(cut_ts, eff_start, bucket_sec, num_buckets)
            shot_arr[idx] += 1.0
            if idx > 0:
                shot_arr[idx - 1] += 0.35
            if idx + 1 < num_buckets:
                shot_arr[idx + 1] += 0.35

    vocal_arr = np.zeros(num_buckets, dtype=np.float64)
    if vocal_rms_buckets:
        for raw_idx, rms in enumerate(vocal_rms_buckets):
            b_ts = raw_idx * bucket_sec
            if eff_start <= b_ts <= eff_end:
                idx = _bucket_index(b_ts, eff_start, bucket_sec, num_buckets)
                vocal_arr[idx] = max(vocal_arr[idx], max(0.0, float(rms)))
    else:
        for vp in vocal_peaks:
            if vp.end < eff_start or vp.start > eff_end:
                continue
            i0 = _bucket_index(max(eff_start, vp.start), eff_start, bucket_sec, num_buckets)
            i1 = _bucket_index(min(eff_end, vp.end), eff_start, bucket_sec, num_buckets)
            for idx in range(i0, i1 + 1):
                vocal_arr[idx] = max(vocal_arr[idx], float(vp.energy))

    heatmap_arr = np.zeros(num_buckets, dtype=np.float64)
    for hp in heatmap_peaks:
        if hp.end < eff_start or hp.start > eff_end:
            continue
        i0 = _bucket_index(max(eff_start, hp.start), eff_start, bucket_sec, num_buckets)
        i1 = _bucket_index(min(eff_end, hp.end), eff_start, bucket_sec, num_buckets)
        for idx in range(i0, i1 + 1):
            heatmap_arr[idx] = max(heatmap_arr[idx], float(hp.intensity))

    face_arr = np.zeros(num_buckets, dtype=np.float64)
    if face_observations:
        jaw_by_bucket: dict[int, list[float]] = {}
        for obs in face_observations:
            if eff_start <= obs.timestamp <= eff_end and obs.faces:
                max_jaw = max(float(f.jaw_open) for f in obs.faces)
                idx = _bucket_index(obs.timestamp, eff_start, bucket_sec, num_buckets)
                jaw_by_bucket.setdefault(idx, []).append(max_jaw)
        # Measure jawOpen variance across a 3-bucket (~1.5s) rolling window.
        for idx in range(num_buckets):
            vals: list[float] = []
            for nb in (idx - 1, idx, idx + 1):
                if nb in jaw_by_bucket:
                    vals.extend(jaw_by_bucket[nb])
            if len(vals) >= 2:
                face_arr[idx] = float(np.var(np.asarray(vals, dtype=np.float64)))
            elif len(vals) == 1:
                face_arr[idx] = vals[0] * 0.1

    norm_map: dict[str, tuple[float, ...]] = {
        "motion_burst": _normalize_array_01(motion_arr),
        "shot_density": _normalize_array_01(shot_arr),
        "vocal_peak": _normalize_array_01(vocal_arr),
        "heatmap": _normalize_array_01(heatmap_arr),
        "face_expression": _normalize_array_01(face_arr),
    }

    active_names = [
        name for name, values in norm_map.items() if any(v > 0.0 for v in values)
    ]
    if not active_names:
        fused = tuple(0.0 for _ in range(num_buckets))
    else:
        total_w = sum(_FUSION_BASE_WEIGHTS[name] for name in active_names)
        fused_list: list[float] = []
        for idx in range(num_buckets):
            score = sum(
                (_FUSION_BASE_WEIGHTS[name] / total_w) * norm_map[name][idx]
                for name in active_names
            )
            fused_list.append(round(min(1.0, max(0.0, score)), 4))
        fused = tuple(fused_list)

    return FusedTimeline(
        bucket_sec=bucket_sec,
        start_sec=round(eff_start, 4),
        end_sec=round(eff_end, 4),
        num_buckets=num_buckets,
        shot_density=norm_map["shot_density"],
        motion_burst=norm_map["motion_burst"],
        vocal_peak=norm_map["vocal_peak"],
        heatmap=norm_map["heatmap"],
        face_expression=norm_map["face_expression"],
        fused_score=fused,
        active_signals=tuple(active_names),
    )


def summarize_window_signals(
    timeline: FusedTimeline,
    window_start: float,
    window_end: float,
    *,
    include_vision_ai: bool = False,
) -> tuple[tuple[str, ...], str]:
    """Return ``(signals_used, signal_evidence)`` anchored at the peak fused bucket."""
    i0 = _bucket_index(window_start, timeline.start_sec, timeline.bucket_sec, timeline.num_buckets)
    i1 = _bucket_index(window_end, timeline.start_sec, timeline.bucket_sec, timeline.num_buckets)
    if i1 < i0:
        i0, i1 = i1, i0

    peak_rel = max(range(i0, i1 + 1), key=lambda idx: timeline.fused_score[idx])
    peak_ts = timeline.start_sec + peak_rel * timeline.bucket_sec

    series_map = {
        "motion_burst": timeline.motion_burst,
        "shot_density": timeline.shot_density,
        "vocal_peak": timeline.vocal_peak,
        "heatmap": timeline.heatmap,
        "face_expression": timeline.face_expression,
    }
    used: list[str] = []
    strengths: list[tuple[float, str]] = []
    for name, values in series_map.items():
        win_peak = max(values[i0 : i1 + 1])
        if win_peak >= _SIGNAL_ACTIVE_THRESHOLD:
            used.append(name)
            strengths.append((win_peak, name))

    if include_vision_ai:
        used.append("vision_ai")

    strengths.sort(key=lambda item: -item[0])
    top_labels = [_SIGNAL_LABELS[name] for _, name in strengths[:2]]
    ts_str = format_mmss(peak_ts)
    if top_labels:
        joined = " + ".join(top_labels)
        evidence = f"{joined[0].upper()}{joined[1:]} @ {ts_str}"
    elif include_vision_ai:
        evidence = f"Vision AI highlight @ {ts_str}"
    else:
        evidence = f"Window activity @ {ts_str}"
    return tuple(used), evidence


def select_top_fused_windows(
    timeline: FusedTimeline,
    *,
    eff_min_dur: float,
    eff_max_dur: float,
    max_windows: int,
) -> list[tuple[float, float, float]]:
    """Select up to ``max_windows`` non-overlapping ``(start, end, peak_ts)`` peak windows."""
    eff_start = timeline.start_sec
    eff_end = timeline.end_sec
    analyzed_dur = eff_end - eff_start
    if analyzed_dur <= 0.0 or max_windows < 1:
        return []

    win_dur = min(analyzed_dur, max(eff_min_dur, min(eff_max_dur, max(12.0, analyzed_dur * 0.45))))
    if analyzed_dur <= eff_max_dur and max_windows == 1:
        peak_idx = max(range(timeline.num_buckets), key=lambda i: timeline.fused_score[i])
        peak_ts = round(eff_start + peak_idx * timeline.bucket_sec, 3)
        return [(round(eff_start, 3), round(eff_end, 3), peak_ts)]

    ranked_indices = sorted(
        range(timeline.num_buckets),
        key=lambda i: (-timeline.fused_score[i], i),
    )
    selected: list[tuple[float, float, float]] = []
    for idx in ranked_indices:
        peak_ts = eff_start + idx * timeline.bucket_sec
        w_start = max(eff_start, min(eff_end - win_dur, peak_ts - win_dur * 0.40))
        w_end = min(eff_end, w_start + win_dur)
        w_start = round(w_start, 3)
        w_end = round(w_end, 3)
        peak_ts_r = round(max(w_start, min(w_end, peak_ts)), 3)

        overlaps = False
        for prev_s, prev_e, _ in selected:
            inter = max(0.0, min(w_end, prev_e) - max(w_start, prev_s))
            if inter > 0.35 * min(w_end - w_start, prev_e - prev_s):
                overlaps = True
                break
        if overlaps:
            continue
        selected.append((w_start, w_end, peak_ts_r))
        if len(selected) >= max_windows:
            break

    if not selected:
        selected.append((round(eff_start, 3), round(eff_end, 3), round(eff_start, 3)))
    selected.sort(key=lambda item: item[0])
    return selected


def _resolve_analysis_window(
    media_path: Path,
    duration_sec: float,
    analyze_start_sec: float,
    analyze_end_sec: float | None,
) -> tuple[float, float, float, float, float, float, int, int]:
    """Resolve source window and local file sampling offsets cleanly.

    Returns ``(eff_start, eff_end, analyzed_dur, file_start, file_end, time_offset, src_w, src_h)``.
    """
    dur_val = _validate_finite_nonneg(duration_sec, "duration_sec")
    start_val = _validate_finite_nonneg(analyze_start_sec, "analyze_start_sec")
    end_val: float | None = None
    if analyze_end_sec is not None:
        end_val = _validate_finite_nonneg(analyze_end_sec, "analyze_end_sec")

    src_w, src_h, probed_dur = probe_video_metadata(media_path)
    total_dur = dur_val if dur_val > 0.0 else max(0.0, float(probed_dur))
    if total_dur <= 0.0:
        raise MultimodalVisionError(f"Unable to determine positive video duration for {media_path}")

    eff_start = start_val
    eff_end = min(total_dur, end_val) if end_val is not None else total_dur
    if eff_end <= eff_start:
        raise ValueError(
            f"Invalid analysis window [{eff_start:.3f}, {eff_end:.3f}] for duration {total_dur:.3f}"
        )
    analyzed_dur = eff_end - eff_start

    # Remote trimmed 360p proxies downloaded via `--download-sections` start near 0.0s locally.
    if (
        probed_dur > 0.0
        and eff_start > 0.0
        and probed_dur < eff_end - 0.5
        and probed_dur <= analyzed_dur + 2.0
    ):
        file_start = 0.0
        file_end = min(probed_dur, analyzed_dur)
        time_offset = eff_start
    else:
        file_start = eff_start
        file_end = min(eff_end, probed_dur) if probed_dur > 0.0 else eff_end
        if file_end <= file_start:
            file_start = 0.0
            file_end = min(probed_dur, analyzed_dur) if probed_dur > 0.0 else analyzed_dur
            time_offset = eff_start
        else:
            time_offset = 0.0

    return eff_start, eff_end, analyzed_dur, file_start, file_end, time_offset, src_w, src_h


def _resolve_duration_bounds(analyzed_dur: float, settings: AppSettings) -> tuple[float, float]:
    """Resolve effective ``(min_dur, max_dur)`` honoring short voiceless clips."""
    cfg_min = float(settings.highlight.min_duration_sec)
    cfg_max = float(settings.highlight.max_duration_sec)

    if analyzed_dur < cfg_min:
        if analyzed_dur <= 3.0:
            eff_min = max(0.5, analyzed_dur * 0.45)
        else:
            eff_min = min(cfg_min, max(3.0, analyzed_dur * 0.45))
    else:
        eff_min = cfg_min

    eff_max = min(cfg_max, analyzed_dur) if analyzed_dur < cfg_max else cfg_max
    eff_max = max(eff_min, eff_max)
    return eff_min, eff_max


def _extract_motion_and_shots_320p(
    media_path: Path,
    *,
    file_start: float,
    file_end: float,
    time_offset: float,
    frame_width: int,
    src_width: int,
    src_height: int,
    scene_threshold: float = DEFAULT_SCENE_THRESHOLD,
    ffmpeg_bin: str | None = None,
) -> tuple[list[ShotInterval], list[float], list[MotionSample]]:
    """Decode ONE linear 320px pipe (zero-alloc buffer) for motion energy and shot cuts."""
    span_dur = max(0.1, file_end - file_start)
    eff_start = file_start + time_offset
    pipe_height = compute_scaled_height(src_width, src_height, frame_width)
    sample_fps = min(2.5, max(0.5, 180.0 / span_dur))
    frame_bytes = frame_width * pipe_height * 3
    cut_threshold = _resolve_pipe_shot_threshold(scene_threshold)

    ffmpeg_exe = resolve_ffmpeg_binary(explicit=ffmpeg_bin)
    vf_chain = (
        f"setpts=PTS-STARTPTS,fps={sample_fps:g},"
        f"scale={frame_width}:{pipe_height}:flags=fast_bilinear"
    )
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{file_start:.3f}",
        "-t",
        f"{span_dur:.3f}",
        "-i",
        str(media_path),
        "-vf",
        vf_chain,
        "-an",
        "-sn",
        "-dn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required executable not found: {ffmpeg_exe}") from exc

    stderr_chunks: list[str] = []
    stderr_thread = threading.Thread(
        target=_drain_stream_text,
        args=(proc.stderr, stderr_chunks),
        daemon=True,
    )
    stderr_thread.start()

    motion_samples: list[MotionSample] = []
    local_cuts: list[float] = []
    frame_buf = bytearray(frame_bytes)
    frame_view = np.frombuffer(frame_buf, dtype=np.uint8).reshape((pipe_height, frame_width, 3))
    returncode = -1
    try:
        if proc.stdout is None:
            raise MultimodalVisionError("FFmpeg stdout pipe was not opened.")
        frame_idx = 0
        prev_frame_i16: np.ndarray | None = None
        while True:
            n_read = _read_exact_into(proc.stdout, frame_buf)
            if n_read < frame_bytes:
                break
            _, energy, prev_frame_i16 = compute_frame_motion(frame_view, prev_frame_i16)
            local_ts = frame_idx / sample_fps
            src_ts = round(eff_start + local_ts, 3)
            motion_samples.append(MotionSample(timestamp_sec=src_ts, motion_energy=energy))
            if frame_idx > 0 and energy >= cut_threshold and 0.0 < local_ts < span_dur - 1e-4:
                local_cuts.append(round(local_ts, 4))
            frame_idx += 1
    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        returncode = proc.wait()
        stderr_thread.join(timeout=5.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    stderr_text = "".join(stderr_chunks)
    if returncode != 0:
        detail = stderr_text.strip() or f"exit status {returncode}"
        raise MultimodalVisionError(f"FFmpeg 320px motion/shot probe failed: {detail}")

    local_shots = build_shot_intervals(local_cuts, span_dur)
    shots = [
        ShotInterval(
            shot_index=s.shot_index,
            start=round(eff_start + s.start, 4),
            end=round(eff_start + s.end, 4),
        )
        for s in local_shots
    ]
    source_cuts = [round(eff_start + ts, 3) for ts in local_cuts]
    return shots, source_cuts, motion_samples


def _compute_peak_anchored_timestamps(
    window_start: float,
    window_end: float,
    peak_ts: float,
    count: int = 16,
) -> list[float]:
    """Return ``count`` sorted timestamps biased toward ``peak_ts`` inside the window."""
    if count <= 1 or window_end <= window_start:
        return [round(window_start, 3)] * max(1, count)
    clamped_peak = max(window_start, min(window_end, peak_ts))
    # Combine uniform context coverage with quadratic concentration around the fused peak.
    targets: list[float] = []
    for i in range(count):
        frac = i / float(count - 1)
        uniform_ts = window_start + frac * (window_end - window_start)
        centered = (frac - 0.5) * 2.0  # [-1, 1]
        warped = math.copysign(abs(centered) ** 1.6, centered)
        if warped >= 0.0:
            peak_biased = clamped_peak + warped * (window_end - clamped_peak)
        else:
            peak_biased = clamped_peak + warped * (clamped_peak - window_start)
        blended = 0.35 * uniform_ts + 0.65 * peak_biased
        targets.append(round(max(window_start, min(window_end, blended)), 3))
    targets.sort()
    return targets


def _draw_timestamp_label(draw: ImageDraw.ImageDraw, x: int, y: int, label: str) -> None:
    font = ImageFont.load_default()
    pad_x, pad_y = 6, 3
    try:
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:
        tw, th = len(label) * 6, 10
    draw.rectangle(
        (x + 6, y + 6, x + 6 + tw + pad_x * 2, y + 6 + th + pad_y * 2),
        fill=(12, 12, 12),
    )
    draw.text((x + 6 + pad_x, y + 6 + pad_y), label, fill=(255, 255, 255), font=font)


def build_peak_contact_sheet(
    media_path: Path,
    *,
    window_start: float,
    window_end: float,
    peak_ts: float,
    time_offset: float,
    src_width: int,
    src_height: int,
    cell_width: int = 320,
    grid_size: int = DEFAULT_CONTACT_SHEET_GRID,
    ffmpeg_bin: str | None = None,
) -> SampledKeyframe:
    """Build a peak-anchored 4x4 JPEG contact sheet with burned-in ``MM:SS`` labels."""
    total_cells = grid_size * grid_size
    cell_height = compute_scaled_height(src_width, src_height, cell_width)
    target_src_ts = _compute_peak_anchored_timestamps(
        window_start, window_end, peak_ts, count=total_cells
    )

    local_win_start = max(0.0, window_start - time_offset)
    span_dur = max(0.2, window_end - window_start)
    sample_fps = min(4.0, max(1.0, (total_cells * 1.5) / span_dur))
    frame_bytes = cell_width * cell_height * 3

    ffmpeg_exe = resolve_ffmpeg_binary(explicit=ffmpeg_bin)
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{local_win_start:.3f}",
        "-t",
        f"{span_dur:.3f}",
        "-i",
        str(media_path),
        "-vf",
        f"setpts=PTS-STARTPTS,fps={sample_fps:g},scale={cell_width}:{cell_height}:flags=fast_bilinear",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required executable not found: {ffmpeg_exe}") from exc

    stderr_chunks: list[str] = []
    stderr_thread = threading.Thread(
        target=_drain_stream_text,
        args=(proc.stderr, stderr_chunks),
        daemon=True,
    )
    stderr_thread.start()

    decoded_frames: list[tuple[float, bytes]] = []
    frame_buf = bytearray(frame_bytes)
    returncode = -1
    try:
        if proc.stdout is None:
            raise MultimodalVisionError("FFmpeg stdout pipe was not opened for contact sheet.")
        frame_idx = 0
        while True:
            n_read = _read_exact_into(proc.stdout, frame_buf)
            if n_read < frame_bytes:
                break
            src_ts = round(window_start + frame_idx / sample_fps, 3)
            decoded_frames.append((src_ts, bytes(frame_buf)))
            frame_idx += 1
    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        returncode = proc.wait()
        stderr_thread.join(timeout=5.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    if returncode != 0:
        detail = "".join(stderr_chunks).strip() or f"exit status {returncode}"
        raise MultimodalVisionError(f"FFmpeg contact sheet extraction failed: {detail}")
    if not decoded_frames:
        raise MultimodalVisionError(f"No frames extracted for contact sheet from {media_path}")

    sheet = Image.new("RGB", (cell_width * grid_size, cell_height * grid_size), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    chosen_ts: list[float] = []
    for cell_idx, target_ts in enumerate(target_src_ts):
        best_ts, best_raw = min(decoded_frames, key=lambda pair: abs(pair[0] - target_ts))
        thumb = Image.frombytes("RGB", (cell_width, cell_height), best_raw)
        col = cell_idx % grid_size
        row = cell_idx // grid_size
        ox = col * cell_width
        oy = row * cell_height
        sheet.paste(thumb, (ox, oy))
        _draw_timestamp_label(draw, ox, oy, format_mmss(best_ts))
        chosen_ts.append(round(best_ts, 3))

    out_buf = io.BytesIO()
    sheet.save(out_buf, format="JPEG", quality=80)
    jpeg_bytes = out_buf.getvalue()
    if not jpeg_bytes:
        raise MultimodalVisionError("Failed to encode contact sheet JPEG bytes.")
    return SampledKeyframe(
        timestamp_sec=round(peak_ts, 3),
        jpeg_bytes=jpeg_bytes,
        window_start_sec=round(window_start, 3),
        window_end_sec=round(window_end, 3),
        cell_timestamps=tuple(chosen_ts),
    )


def _format_imported_transcript_summary(imported_transcript: Transcript | None) -> str:
    """Summarize optional imported audio narration to anchor multimodal visual selection."""
    if imported_transcript is None:
        return ""
    if imported_transcript.words:
        words_preview = " ".join(
            f"{w.start:.1f}s:{w.word}" for w in imported_transcript.words[:160]
        )
        return (
            f"Imported audio track duration: {imported_transcript.duration_sec:.1f}s.\n"
            f"Imported audio words (0.0s-anchored to attached narration): {words_preview}"
        )
    cleaned_text = " ".join((imported_transcript.text or "").split())
    if cleaned_text:
        return (
            f"Imported audio track duration: {imported_transcript.duration_sec:.1f}s.\n"
            f"Imported audio transcript: {cleaned_text[:1000]}"
        )
    return ""


def _build_gemini_prompts(
    *,
    eff_start: float,
    eff_end: float,
    eff_min_dur: float,
    eff_max_dur: float,
    target_clips: int,
    shot_cuts: Sequence[float],
    motion_samples: Sequence[MotionSample],
    contact_sheets: Sequence[SampledKeyframe],
    custom_prompt: str | None,
    imported_transcript: Transcript | None,
    timeline: FusedTimeline | None = None,
) -> tuple[str, str]:
    """Build compact system and user prompts for batched contact-sheet Gemini curation."""
    cleaned_filter = _normalize_optional_text(custom_prompt)
    filter_rule = (
        f"- Apply FILTER FOCUS strictly ({cleaned_filter}); return ONLY matching moments "
        f"or `{{\"clips\": []}}` if none match.\n"
        if cleaned_filter
        else ""
    )
    system_prompt = (
        "You are a viral short-form video editor curating vertical Shorts from peak-anchored "
        "4x4 timestamped contact sheets (MM:SS labels burned on each frame).\n"
        f"Select up to {target_clips} distinct non-overlapping highlights lasting "
        f"{eff_min_dur:.1f}-{eff_max_dur:.1f}s within [{eff_start:.2f}s, {eff_end:.2f}s].\n"
        "Rules:\n"
        "- Emit exact `start_sec` and `end_sec` in **source-clip seconds** inside the window.\n"
        f"{filter_rule}"
        "- Score `virality_score` (0-99) and 4 sub-scores `hook`, `flow`, `emotion`, "
        "`shareability` (0-25 each) with a 1-line `rationale`.\n"
        "- Include `hook_banner` (3-6 punchy words), `title`, `description`, `hashtags` "
        "(3-5 `#tags`), and `broll_queries` (0-2 concise stock footage search queries)."
    )

    cuts_str = (
        ", ".join(f"{cut:.2f}s" for cut in shot_cuts) if shot_cuts else "none detected"
    )
    if motion_samples:
        peak_sample = max(motion_samples, key=lambda s: s.motion_energy)
        mean_motion = sum(s.motion_energy for s in motion_samples) / len(motion_samples)
        motion_str = (
            f"mean_energy={mean_motion:.4f}, peak={peak_sample.motion_energy:.4f} "
            f"at {peak_sample.timestamp_sec:.2f}s"
        )
    else:
        motion_str = "unavailable"

    sheet_lines: list[str] = []
    for idx, sheet in enumerate(contact_sheets, start=1):
        ws = sheet.window_start_sec if sheet.window_start_sec is not None else eff_start
        we = sheet.window_end_sec if sheet.window_end_sec is not None else eff_end
        ev_suffix = ""
        if timeline is not None:
            _, ev = summarize_window_signals(timeline, ws, we)
            ev_suffix = f" ({ev})"
        sheet_lines.append(
            f"Contact sheet #{idx}: window {ws:.2f}s-{we:.2f}s, peak @ "
            f"{format_mmss(sheet.timestamp_sec)}{ev_suffix}"
        )

    lines = [
        f"Source window: {eff_start:.2f}s - {eff_end:.2f}s "
        f"(analyzed duration: {eff_end - eff_start:.2f}s)",
        f"Target clip duration: {eff_min_dur:.1f}s - {eff_max_dur:.1f}s | "
        f"Target count: up to {target_clips} clips",
        f"Shot boundaries (cuts): {cuts_str}",
        f"Motion activity: {motion_str}",
        *sheet_lines,
    ]
    if cleaned_filter:
        lines.append(f"FILTER FOCUS: {cleaned_filter}")
    transcript_summary = _format_imported_transcript_summary(imported_transcript)
    if transcript_summary:
        lines.append(transcript_summary)
    lines.append("Analyze the peak-anchored 4x4 contact sheets below and respond with JSON only.")
    return system_prompt, "\n".join(lines)


def _build_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Build an inlined strict JSON schema with ``additionalProperties: false``."""
    raw = model_cls.model_json_schema()
    defs = raw.pop("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = str(node["$ref"]).rsplit("/", 1)[-1]
            resolved = _resolve(defs.get(ref_name, {}))
            if isinstance(resolved, dict):
                return resolved
            return {}
        out: dict[str, Any] = {}
        for key, value in node.items():
            out[key] = _resolve(value)
        if out.get("type") == "object" or "properties" in out:
            out["additionalProperties"] = False
        return out

    return _resolve(raw)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _extract_rest_text(payload: dict[str, Any], model: str) -> str:
    if "error" in payload and payload["error"]:
        raise MultimodalVisionError(
            f"Gemini REST error for model '{model}': {payload['error']}"
        )
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = payload.get("promptFeedback")
        raise MultimodalVisionError(
            f"Gemini REST returned no candidates for model '{model}' (feedback={feedback!r})."
        )
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first, dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    texts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    joined = "".join(texts).strip()
    if not joined:
        finish_reason = first.get("finishReason") if isinstance(first, dict) else None
        raise MultimodalVisionError(
            f"Gemini REST returned empty candidate text for model '{model}' "
            f"(finishReason={finish_reason!r})."
        )
    return joined


def _parse_multimodal_batch_response(response: Any, model: str) -> MultimodalClipBatch:
    """Parse SDK, callable, or REST Gemini responses strictly into ``MultimodalClipBatch``."""
    if response is None:
        raise MultimodalVisionError(f"Gemini returned empty response object for model '{model}'.")
    if isinstance(response, MultimodalClipBatch):
        return response

    parsed_attr = getattr(response, "parsed", None)
    if isinstance(parsed_attr, MultimodalClipBatch):
        return parsed_attr
    if isinstance(parsed_attr, dict):
        try:
            return MultimodalClipBatch.model_validate(parsed_attr)
        except ValidationError as exc:
            raise MultimodalVisionError(
                f"Gemini multimodal parsed payload failed schema validation: {exc}"
            ) from exc

    if isinstance(response, dict):
        if "candidates" in response or "error" in response:
            raw_json = _extract_rest_text(response, model)
            try:
                return MultimodalClipBatch.model_validate_json(_strip_json_fences(raw_json))
            except (ValidationError, ValueError) as exc:
                raise MultimodalVisionError(
                    f"Gemini REST response failed schema validation: {exc}"
                ) from exc
        try:
            return MultimodalClipBatch.model_validate(response)
        except ValidationError as exc:
            raise MultimodalVisionError(
                f"Gemini dict response failed schema validation: {exc}"
            ) from exc

    raw_text = response if isinstance(response, str) else getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise MultimodalVisionError(f"Gemini returned empty response text for model '{model}'.")

    try:
        return MultimodalClipBatch.model_validate_json(_strip_json_fences(raw_text))
    except (ValidationError, ValueError) as exc:
        raise MultimodalVisionError(
            f"Gemini response failed schema validation for MultimodalClipBatch: {exc}"
        ) from exc


def _build_sdk_contents_and_config(
    *,
    system_prompt: str,
    user_prompt: str,
    keyframes: Sequence[SampledKeyframe],
    temperature: float,
    max_output_tokens: int,
    genai_types: Any | None,
) -> tuple[list[Any], Any]:
    """Build ``contents`` and ``config`` for optional Gemini SDK or compatible mocks."""
    contents: list[Any] = [{"text": user_prompt}]
    for kf in keyframes:
        label = (
            f"Peak-anchored 4x4 contact sheet ({kf.window_start_sec:.2f}s-"
            f"{kf.window_end_sec:.2f}s, peak @ {format_mmss(kf.timestamp_sec)}):"
            if kf.window_start_sec is not None and kf.window_end_sec is not None
            else f"Contact sheet anchored at {kf.timestamp_sec:.2f}s:"
        )
        contents.append({"text": label})
        if genai_types is not None and hasattr(genai_types, "Part"):
            part_cls = genai_types.Part
            if hasattr(part_cls, "from_bytes"):
                contents.append(part_cls.from_bytes(data=kf.jpeg_bytes, mime_type="image/jpeg"))
                continue
        b64 = base64.b64encode(kf.jpeg_bytes).decode("ascii")
        contents.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    config_payload: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
        "response_mime_type": "application/json",
        "response_schema": MultimodalClipBatch,
    }
    if genai_types is not None and hasattr(genai_types, "GenerateContentConfig"):
        return contents, genai_types.GenerateContentConfig(**config_payload)
    return contents, config_payload


def _invoke_callable_client(
    client: Any,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    keyframes: Sequence[SampledKeyframe],
    contents: list[Any],
    config: Any,
    temperature: float,
    max_output_tokens: int,
) -> Any:
    """Invoke a callable ``multimodal_client`` cleanly matching its parameter signature."""
    try:
        sig = inspect.signature(client)
    except (TypeError, ValueError):
        return client(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            keyframes=keyframes,
            contents=contents,
            config=config,
        )

    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    candidate_kwargs: dict[str, Any] = {
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "prompt": f"{system_prompt}\n\n{user_prompt}",
        "keyframes": list(keyframes),
        "images": [kf.jpeg_bytes for kf in keyframes],
        "contents": contents,
        "config": config,
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
        "response_model": MultimodalClipBatch,
    }
    if accepts_varkw:
        if "contents" in params and "keyframes" not in params:
            return client(model=model, contents=contents, config=config)
        return client(**candidate_kwargs)

    matched = {name: val for name, val in candidate_kwargs.items() if name in params}
    if matched:
        return client(**matched)

    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return client(user_prompt, list(keyframes))
    if len(positional) == 1:
        return client(contents)
    return client()


def _is_retryable_status(status_code: int | None) -> bool:
    return status_code in {429, 503}


def _invoke_gemini_multimodal(
    *,
    api_key: str,
    model: str,
    temperature: float,
    max_output_tokens: int,
    system_prompt: str,
    user_prompt: str,
    keyframes: Sequence[SampledKeyframe],
    multimodal_client: Any | None,
    rpm_limiter: GeminiRPMLimiter | None = None,
    max_retries: int = DEFAULT_MAX_RETRY_ATTEMPTS,
    sleep_fn: Callable[[float], None] | None = None,
) -> MultimodalClipBatch:
    """Invoke injected client, optional lazy SDK, or Gemini v1beta REST with RPM pacing."""
    eff_sleep = sleep_fn if sleep_fn is not None else time.sleep
    cleaned_model = model.strip()
    if not cleaned_model or "2.5-flash" in cleaned_model.lower():
        raise MultimodalVisionError(
            "multimodal.vision_model must specify a non-empty supported Gemini multimodal model."
        )

    if rpm_limiter is not None:
        rpm_limiter.acquire()

    if multimodal_client is not None:
        try:
            from google.genai import types as genai_types
        except ImportError:
            genai_types = None

        contents, config = _build_sdk_contents_and_config(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            keyframes=keyframes,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            genai_types=genai_types,
        )
        try:
            if hasattr(multimodal_client, "models") and hasattr(
                multimodal_client.models, "generate_content"
            ):
                response = multimodal_client.models.generate_content(
                    model=cleaned_model,
                    contents=contents,
                    config=config,
                )
            elif callable(multimodal_client):
                response = _invoke_callable_client(
                    multimodal_client,
                    model=cleaned_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    keyframes=keyframes,
                    contents=contents,
                    config=config,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
            else:
                raise MultimodalVisionError(
                    "multimodal_client must expose .models.generate_content(...) or be callable."
                )
        except MultimodalVisionError:
            raise
        except Exception as exc:
            raise MultimodalVisionError(
                f"Gemini multimodal request failed for model '{cleaned_model}': {exc}"
            ) from exc
        return _parse_multimodal_batch_response(response, cleaned_model)

    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise MultimodalVisionError("GEMINI_API_KEY is required for Gemini multimodal curation.")

    try:
        from google import genai
        from google.genai import types as genai_types
    except ImportError:
        genai = None
        genai_types = None

    if genai is not None:
        contents, config = _build_sdk_contents_and_config(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            keyframes=keyframes,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            genai_types=genai_types,
        )
        try:
            sdk_client = genai.Client(api_key=cleaned_key)
            response = sdk_client.models.generate_content(
                model=cleaned_model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise MultimodalVisionError(
                f"Gemini SDK multimodal call failed for model '{cleaned_model}': {exc}"
            ) from exc
        return _parse_multimodal_batch_response(response, cleaned_model)

    parts: list[dict[str, Any]] = [{"text": user_prompt}]
    for kf in keyframes:
        parts.append({"text": f"Contact sheet anchored at {kf.timestamp_sec:.2f}s:"})
        parts.append(
            {
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(kf.jpeg_bytes).decode("ascii"),
                }
            }
        )

    strict_schema = _build_strict_json_schema(MultimodalClipBatch)
    rest_url = f"{DEFAULT_GEMINI_API_BASE}/models/{cleaned_model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_output_tokens),
            "responseMimeType": "application/json",
            "responseJsonSchema": strict_schema,
        },
    }

    last_error: MultimodalVisionError | None = None
    for attempt in range(max_retries + 1):
        try:
            http_resp = httpx.post(
                rest_url,
                headers={
                    "x-goog-api-key": cleaned_key,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=DEFAULT_GEMINI_TIMEOUT_SEC,
            )
            status_code = getattr(http_resp, "status_code", 200)
            if _is_retryable_status(status_code) and attempt < max_retries:
                headers = getattr(http_resp, "headers", None) or {}
                retry_after = _parse_retry_after_seconds(
                    headers.get("Retry-After") or headers.get("retry-after")
                )
                wait_sec = retry_after if retry_after is not None else min(60.0, 2.0 * (2**attempt))
                eff_sleep(wait_sec)
                if rpm_limiter is not None:
                    rpm_limiter.acquire()
                continue
            http_resp.raise_for_status()
            body = http_resp.json()
            return _parse_multimodal_batch_response(body, cleaned_model)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else None
            detail = exc.response.text[:400] if exc.response is not None else str(exc)
            last_error = MultimodalVisionError(
                f"Gemini REST HTTP {status or 'unknown'} for model '{cleaned_model}': {detail}"
            )
            if _is_retryable_status(status) and attempt < max_retries:
                headers = exc.response.headers if exc.response is not None else {}
                retry_after = _parse_retry_after_seconds(
                    headers.get("Retry-After") or headers.get("retry-after")
                )
                wait_sec = retry_after if retry_after is not None else min(60.0, 2.0 * (2**attempt))
                eff_sleep(wait_sec)
                if rpm_limiter is not None:
                    rpm_limiter.acquire()
                continue
            raise last_error from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise MultimodalVisionError(
                f"Gemini REST request failed for model '{cleaned_model}': {exc}"
            ) from exc

    raise last_error or MultimodalVisionError(
        f"Gemini REST request failed after {max_retries + 1} attempts for '{cleaned_model}'."
    )


def _anchor_broll_queries(
    queries: Sequence[str],
    clip_start: float,
    clip_end: float,
) -> list[BRollCue]:
    """Place up to 2 B-roll queries as bounded ``BRollCue`` spans in ``[clip_start, clip_end]``."""
    cleaned = [q for raw in queries if (q := " ".join(str(raw).split()))][:2]
    dur = clip_end - clip_start
    if not cleaned or dur < 2.0:
        return []

    cues: list[BRollCue] = []
    if len(cleaned) == 1:
        cue_dur = min(3.5, max(1.5, dur * 0.35))
        s = round(clip_start + max(0.2, (dur - cue_dur) * 0.35), 3)
        e = round(min(clip_end, s + cue_dur), 3)
        if e > s:
            cues.append(BRollCue(start=s, end=e, query=cleaned[0]))
        return cues

    cue_dur = min(3.0, max(1.2, dur * 0.24))
    slots = (0.20, 0.62)
    for query, frac in zip(cleaned, slots):
        s = round(clip_start + dur * frac, 3)
        e = round(min(clip_end, s + cue_dur), 3)
        if cues and s < cues[-1].end + 0.15:
            s = round(cues[-1].end + 0.15, 3)
            e = round(min(clip_end, s + cue_dur), 3)
        if e - s >= 0.8:
            cues.append(BRollCue(start=s, end=e, query=query))
    return cues


def _snap_visual_boundaries(
    start: float,
    end: float,
    *,
    eff_start: float,
    eff_end: float,
    shot_cuts: Sequence[float],
    pre_roll_sec: float = DEFAULT_PRE_ROLL_SEC,
    tail_pad_sec: float = DEFAULT_TAIL_PAD_SEC,
    snap_tolerance_sec: float = 1.25,
) -> tuple[float, float]:
    """Snap voiceless clip boundaries to nearby shot cuts with pre-roll and tail padding."""
    snapped_s = start
    snapped_e = end
    if shot_cuts:
        near_s = min(shot_cuts, key=lambda c: abs(c - start))
        if abs(near_s - start) <= snap_tolerance_sec and near_s < end - _MIN_CANDIDATE_SPAN_SEC:
            snapped_s = near_s
        near_e = min(shot_cuts, key=lambda c: abs(c - end))
        if abs(near_e - end) <= snap_tolerance_sec and near_e > snapped_s + _MIN_CANDIDATE_SPAN_SEC:
            snapped_e = near_e

    padded_s = round(max(eff_start, snapped_s - max(0.0, pre_roll_sec)), 3)
    padded_e = round(min(eff_end, snapped_e + max(0.0, tail_pad_sec)), 3)
    if padded_e <= padded_s:
        return round(max(eff_start, start), 3), round(min(eff_end, end), 3)
    return padded_s, padded_e


def _window_has_motion(
    start: float,
    end: float,
    motion_samples: Sequence[MotionSample],
    *,
    threshold: float = _STATIC_MOTION_EPS,
) -> bool:
    in_win = [s.motion_energy for s in motion_samples if start <= s.timestamp_sec <= end]
    if not in_win:
        return True
    return max(in_win) >= threshold


def _batch_to_candidates(
    batches: Sequence[MultimodalClipBatch],
    *,
    eff_start: float,
    eff_end: float,
    eff_max_dur: float,
    target_clips: int,
    shot_cuts: Sequence[float],
    motion_samples: Sequence[MotionSample],
    timeline: FusedTimeline,
) -> list[ClipCandidate]:
    """Clamp Gemini clips inside ``[eff_start, eff_end]``, snap cuts, guard motion, deduplicate."""
    has_any_motion = any(s.motion_energy >= _STATIC_MOTION_EPS for s in motion_samples)
    raw_candidates: list[ClipCandidate] = []
    for batch in batches:
        for item in batch.clips:
            start = round(max(eff_start, min(eff_end, float(item.start_sec))), 3)
            end = round(max(eff_start, min(eff_end, float(item.end_sec))), 3)
            if end - start > eff_max_dur:
                end = round(min(eff_end, start + eff_max_dur), 3)
            if end - start < _MIN_CANDIDATE_SPAN_SEC:
                continue

            start, end = _snap_visual_boundaries(
                start, end, eff_start=eff_start, eff_end=eff_end, shot_cuts=shot_cuts
            )
            if end - start > eff_max_dur:
                end = round(min(eff_end, start + eff_max_dur), 3)
            if end - start < _MIN_CANDIDATE_SPAN_SEC:
                continue
            if has_any_motion and not _window_has_motion(start, end, motion_samples):
                continue

            hook_banner = " ".join(item.hook_banner.split())
            title = " ".join(item.title.split()) or f"Visual Highlight ({start:.0f}s-{end:.0f}s)"
            description = " ".join(item.description.split())
            rationale = " ".join(item.rationale.split())
            hashtags = [
                tag if tag.startswith("#") else f"#{tag}"
                for raw_tag in item.hashtags
                if (tag := " ".join(raw_tag.split()))
            ]
            broll_cues = _anchor_broll_queries(item.broll_queries, start, end)
            signals_used, signal_evidence = summarize_window_signals(
                timeline, start, end, include_vision_ai=True
            )

            breakdown = ViralityBreakdown(
                hook=item.hook,
                flow=item.flow,
                emotion=item.emotion,
                shareability=item.shareability,
                composite=float(item.virality_score),
                rationale=rationale,
            )
            raw_candidates.append(
                ClipCandidate(
                    clip_id="pending",
                    start=start,
                    end=end,
                    hook_line=hook_banner,
                    hook_banner=hook_banner,
                    title=title,
                    description=description,
                    hashtags=hashtags,
                    virality_score=float(item.virality_score),
                    breakdown=breakdown,
                    broll_cues=broll_cues,
                    curation_mode="multimodal_vision",
                    resolved_curation_mode="gemini_vision",
                    signals_used=signals_used,
                    signal_evidence=signal_evidence,
                )
            )

    deduped = deduplicate_candidates(raw_candidates, max_candidates=target_clips)
    return [
        cand.model_copy(
            update={
                "curation_mode": "multimodal_vision",
                "resolved_curation_mode": "gemini_vision",
            }
        )
        for cand in deduped
    ]


def _score_fused_window(
    start: float,
    end: float,
    *,
    timeline: FusedTimeline,
    motion_samples: Sequence[MotionSample],
    shot_cuts: Sequence[float],
) -> tuple[int, int, int, int, int]:
    """Deterministically score a window using fused 0.5s timeline signals + shot pacing."""
    span = max(0.1, end - start)
    in_win = [s for s in motion_samples if start <= s.timestamp_sec <= end]
    if in_win:
        energies = [s.motion_energy for s in in_win]
        mean_energy = sum(energies) / len(energies)
        peak_energy = max(energies)
        hook_window = [s.motion_energy for s in in_win if s.timestamp_sec <= start + 3.0]
        hook_energy = max(hook_window) if hook_window else mean_energy
    else:
        mean_energy = 0.0
        peak_energy = 0.0
        hook_energy = 0.0

    i0 = _bucket_index(start, timeline.start_sec, timeline.bucket_sec, timeline.num_buckets)
    i1 = _bucket_index(end, timeline.start_sec, timeline.bucket_sec, timeline.num_buckets)
    fused_slice = timeline.fused_score[i0 : i1 + 1]
    fused_mean = sum(fused_slice) / len(fused_slice) if fused_slice else 0.0
    fused_peak = max(fused_slice) if fused_slice else 0.0

    interior_cuts = sum(1 for cut in shot_cuts if start + 0.25 < cut < end - 0.25)
    cut_rate = interior_cuts / max(1.0, span / 6.0)

    norm_mean = min(1.0, max(mean_energy / 0.06, fused_mean))
    norm_peak = min(1.0, max(peak_energy / 0.10, fused_peak))
    norm_hook = min(1.0, hook_energy / 0.08)
    norm_cuts = min(1.0, cut_rate)

    hook_score = min(25, max(8, int(round(10 + 9 * norm_hook + 6 * norm_cuts))))
    flow_score = min(25, max(8, int(round(10 + 8 * norm_cuts + 7 * norm_mean))))
    emotion_score = min(25, max(8, int(round(9 + 10 * norm_peak + 6 * norm_mean))))
    share_score = min(25, max(8, int(round(9 + 8 * norm_mean + 8 * norm_cuts))))
    virality = min(99, max(35, hook_score + flow_score + emotion_score + share_score))
    return virality, hook_score, flow_score, emotion_score, share_score


def _curate_by_fused_signals(
    *,
    eff_start: float,
    eff_end: float,
    eff_min_dur: float,
    eff_max_dur: float,
    target_clips: int,
    motion_samples: Sequence[MotionSample],
    shot_cuts: Sequence[float],
    timeline: FusedTimeline,
) -> list[ClipCandidate]:
    """Score sliding & shot-aligned windows via fused local signals (offline mode)."""
    analyzed_dur = eff_end - eff_start
    if analyzed_dur < _MIN_CANDIDATE_SPAN_SEC:
        return []

    win_lengths: list[float] = []
    for raw_len in (
        eff_min_dur,
        min(eff_max_dur, max(eff_min_dur, analyzed_dur * 0.55)),
        min(eff_max_dur, analyzed_dur),
    ):
        rounded_len = round(min(analyzed_dur, max(eff_min_dur, raw_len)), 3)
        if all(abs(rounded_len - prev) > 0.75 for prev in win_lengths):
            win_lengths.append(rounded_len)

    windows: set[tuple[float, float]] = set()
    if analyzed_dur <= eff_max_dur:
        windows.add((round(eff_start, 3), round(eff_end, 3)))

    step = max(1.0, round(eff_min_dur * 0.35, 3))
    for win_len in win_lengths:
        if win_len > analyzed_dur + 1e-4:
            continue
        cursor = eff_start
        while cursor + win_len <= eff_end + 1e-4:
            w_s = round(cursor, 3)
            w_e = round(min(eff_end, cursor + win_len), 3)
            if w_e - w_s >= min(eff_min_dur, analyzed_dur) - 0.1:
                windows.add((w_s, w_e))
            cursor += step
        tail_s = round(max(eff_start, eff_end - win_len), 3)
        tail_e = round(eff_end, 3)
        if tail_e - tail_s >= min(eff_min_dur, analyzed_dur) - 0.1:
            windows.add((tail_s, tail_e))

    for cut in shot_cuts:
        for win_len in win_lengths:
            w_s = round(max(eff_start, min(eff_end - win_len, cut)), 3)
            w_e = round(min(eff_end, w_s + win_len), 3)
            if w_e - w_s >= min(eff_min_dur, analyzed_dur) - 0.1:
                windows.add((w_s, w_e))

    if not windows:
        windows.add((round(eff_start, 3), round(eff_end, 3)))

    has_any_motion = any(s.motion_energy >= _STATIC_MOTION_EPS for s in motion_samples)
    raw_candidates: list[ClipCandidate] = []
    for w_s, w_e in sorted(windows):
        if has_any_motion and not _window_has_motion(w_s, w_e, motion_samples):
            continue
        w_s_snapped, w_e_snapped = _snap_visual_boundaries(
            w_s, w_e, eff_start=eff_start, eff_end=eff_end, shot_cuts=shot_cuts
        )
        virality, hook_s, flow_s, emo_s, share_s = _score_fused_window(
            w_s_snapped,
            w_e_snapped,
            timeline=timeline,
            motion_samples=motion_samples,
            shot_cuts=shot_cuts,
        )
        signals_used, signal_evidence = summarize_window_signals(
            timeline, w_s_snapped, w_e_snapped, include_vision_ai=False
        )
        cuts_in_win = sum(1 for c in shot_cuts if w_s_snapped < c < w_e_snapped)
        rationale = (
            f"Offline fused signal score ({cuts_in_win} shot cut(s), "
            f"{w_e_snapped - w_s_snapped:.1f}s span)."
        )
        raw_candidates.append(
            ClipCandidate(
                clip_id="pending",
                start=w_s_snapped,
                end=w_e_snapped,
                hook_line="HIGH MOTION MOMENT",
                hook_banner="HIGH MOTION MOMENT",
                title=f"Visual Highlight ({w_s_snapped:.0f}s-{w_e_snapped:.0f}s)",
                description="Auto-curated from fused 320px motion, shot pacing, and audio cues.",
                hashtags=["#shorts", "#highlights", "#visual"],
                virality_score=float(virality),
                breakdown=ViralityBreakdown(
                    hook=hook_s,
                    flow=flow_s,
                    emotion=emo_s,
                    shareability=share_s,
                    composite=float(virality),
                    rationale=rationale,
                ),
                curation_mode="visual_motion",
                resolved_curation_mode="offline_motion",
                signals_used=signals_used,
                signal_evidence=signal_evidence,
            )
        )

    deduped = deduplicate_candidates(raw_candidates, max_candidates=target_clips)
    return [
        cand.model_copy(
            update={
                "curation_mode": "visual_motion",
                "resolved_curation_mode": "offline_motion",
            }
        )
        for cand in deduped
    ]


def _resolve_vision_mode(
    vision_curation_mode: VisionCurationMode,
    *,
    api_key: str,
    multimodal_client: Any | None,
) -> ResolvedCurationMode:
    """Resolve explicit ``vision_curation_mode`` without hidden ``.env`` switching."""
    if vision_curation_mode not in ("auto", "offline_motion", "gemini_vision"):
        raise ValueError(
            "vision_curation_mode must be 'auto', 'offline_motion', or 'gemini_vision', "
            f"got {vision_curation_mode!r}"
        )
    if vision_curation_mode == "offline_motion":
        return "offline_motion"
    if vision_curation_mode == "gemini_vision":
        if not api_key and multimodal_client is None:
            raise MultimodalVisionError(
                "GEMINI_API_KEY is required when vision_curation_mode='gemini_vision'."
            )
        return "gemini_vision"
    return "gemini_vision" if (api_key or multimodal_client is not None) else "offline_motion"


def curate_visual_shorts(
    media_path: Path,
    duration_sec: float,
    *,
    analyze_start_sec: float = 0.0,
    analyze_end_sec: float | None = None,
    custom_prompt: str | None = None,
    max_clips: int | None = None,
    imported_transcript: Transcript | None = None,
    settings: AppSettings | None = None,
    multimodal_client: Any | None = None,
    vision_curation_mode: VisionCurationMode = "auto",
    api_mode: ApiMode | None = None,
    vocal_peaks: Sequence[VocalPeak] = (),
    vocal_rms_buckets: Sequence[float] | None = None,
    heatmap_peaks: Sequence[HeatmapPeak] = (),
    face_observations: Sequence[FrameObservation] | None = None,
    rpm_limiter: GeminiRPMLimiter | None = None,
) -> tuple[list[ClipCandidate], CurationMode]:
    """Curate Shorts from voiceless or vision-first media via 320px fusion + batched vision.

    Explicitly honors ``vision_curation_mode`` (``"auto" | "offline_motion" | "gemini_vision"``):
    - ``"offline_motion"``: never calls Gemini/Groq even if API keys are configured.
    - ``"gemini_vision"``: fails loudly on missing key, 401/403, 429 exhaustion, or schema error.
    - ``"auto"``: uses Gemini when key or client is provided (failing loudly on errors),
      otherwise runs offline fused signal curation.
    When ``api_mode`` is supplied (and ``vision_curation_mode != "offline_motion"``), routes
    via ``resolve_vision_backend`` (``"groq"`` -> ``qwen/qwen3.8-27b`` 1 sheet/request).
    """
    path = Path(media_path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")
    if max_clips is not None and (
        isinstance(max_clips, bool) or not isinstance(max_clips, int) or max_clips <= 0
    ):
        raise ValueError(f"max_clips must be a positive integer, got {max_clips!r}")

    cfg = settings if settings is not None else load_settings()
    api_key = cfg.gemini_api_key.strip()
    groq_api_key = cfg.groq_api_key.strip()

    vision_backend: str
    if api_mode is None:
        resolved_mode = _resolve_vision_mode(
            vision_curation_mode,
            api_key=api_key,
            multimodal_client=multimodal_client,
        )
        vision_backend = "gemini" if resolved_mode == "gemini_vision" else "offline_motion"
    else:
        normalized_mode = normalize_api_mode(api_mode)
        if vision_curation_mode not in ("auto", "offline_motion", "gemini_vision"):
            raise ValueError(
                "vision_curation_mode must be 'auto', 'offline_motion', or 'gemini_vision', "
                f"got {vision_curation_mode!r}"
            )
        if vision_curation_mode == "offline_motion":
            vision_backend = "offline_motion"
        else:
            vision_backend = resolve_vision_backend(cfg, api_mode=normalized_mode)
            if vision_backend == "groq_qwen" and not groq_api_key and multimodal_client is None:
                raise MultimodalVisionError(
                    "GROQ_API_KEY is required when api_mode='groq' for visual curation."
                )
            if vision_backend == "gemini" and not api_key and multimodal_client is None:
                raise MultimodalVisionError(
                    "GEMINI_API_KEY is required when api_mode='gemini' for visual curation."
                )
            if vision_backend == "offline_motion" and multimodal_client is not None:
                vision_backend = "gemini"

    (
        eff_start,
        eff_end,
        analyzed_dur,
        file_start,
        file_end,
        time_offset,
        src_w,
        src_h,
    ) = _resolve_analysis_window(path, duration_sec, analyze_start_sec, analyze_end_sec)

    eff_min_dur, eff_max_dur = _resolve_duration_bounds(analyzed_dur, cfg)
    target_clips, _ = compute_target_clip_count(analyzed_dur, override=max_clips)

    _, shot_cuts, motion_samples = _extract_motion_and_shots_320p(
        path,
        file_start=file_start,
        file_end=file_end,
        time_offset=time_offset,
        frame_width=int(cfg.multimodal.frame_width),
        src_width=src_w,
        src_height=src_h,
    )

    timeline = fuse_timeline_signals(
        eff_start,
        eff_end,
        motion_samples=motion_samples,
        shot_cuts=shot_cuts,
        vocal_rms_buckets=vocal_rms_buckets,
        vocal_peaks=vocal_peaks,
        heatmap_peaks=heatmap_peaks,
        face_observations=face_observations,
    )

    if vision_backend == "groq_qwen":
        from src.llm.base import LLMConfigError, LLMProviderError
        from src.llm.groq_vision import DEFAULT_GROQ_VISION_MODEL, call_groq_vision_sheet

        max_reqs = max(1, int(cfg.multimodal.max_requests_per_video))
        peak_windows = select_top_fused_windows(
            timeline,
            eff_min_dur=eff_min_dur,
            eff_max_dur=eff_max_dur,
            max_windows=max_reqs,
        )
        contact_sheets = [
            build_peak_contact_sheet(
                path,
                window_start=ws,
                window_end=we,
                peak_ts=pt,
                time_offset=time_offset,
                src_width=src_w,
                src_height=src_h,
                cell_width=int(cfg.multimodal.frame_width),
            )
            for ws, we, pt in peak_windows
        ]

        responses: list[MultimodalClipBatch] = []
        http_client = multimodal_client if isinstance(multimodal_client, httpx.Client) else None
        for sheet in contact_sheets:
            system_prompt, user_prompt = _build_gemini_prompts(
                eff_start=eff_start,
                eff_end=eff_end,
                eff_min_dur=eff_min_dur,
                eff_max_dur=eff_max_dur,
                target_clips=target_clips,
                shot_cuts=shot_cuts,
                motion_samples=motion_samples,
                contact_sheets=[sheet],
                custom_prompt=custom_prompt,
                imported_transcript=imported_transcript,
                timeline=timeline,
            )
            if multimodal_client is not None and http_client is None:
                if callable(multimodal_client):
                    raw_resp = _invoke_callable_client(
                        multimodal_client,
                        model=DEFAULT_GROQ_VISION_MODEL,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        keyframes=[sheet],
                        contents=[{"text": user_prompt}],
                        config={"model": DEFAULT_GROQ_VISION_MODEL},
                        temperature=float(cfg.multimodal.temperature),
                        max_output_tokens=int(cfg.multimodal.max_output_tokens),
                    )
                    batch = _parse_multimodal_batch_response(raw_resp, DEFAULT_GROQ_VISION_MODEL)
                else:
                    raise MultimodalVisionError(
                        "multimodal_client for Groq vision must be an httpx.Client or callable."
                    )
            else:
                try:
                    batch = call_groq_vision_sheet(
                        api_key=groq_api_key,
                        image_bytes=sheet.jpeg_bytes,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        model=DEFAULT_GROQ_VISION_MODEL,
                        response_model=MultimodalClipBatch,
                        temperature=float(cfg.multimodal.temperature),
                        max_completion_tokens=int(cfg.multimodal.max_output_tokens),
                        client=http_client,
                    )
                except (LLMConfigError, LLMProviderError) as exc:
                    raise MultimodalVisionError(str(exc)) from exc
            responses.append(batch)

        candidates = _batch_to_candidates(
            responses,
            eff_start=eff_start,
            eff_end=eff_end,
            eff_max_dur=eff_max_dur,
            target_clips=target_clips,
            shot_cuts=shot_cuts,
            motion_samples=motion_samples,
            timeline=timeline,
        )
        return candidates, "multimodal_vision"

    if vision_backend == "gemini":
        max_reqs = max(1, int(cfg.multimodal.max_requests_per_video))
        peak_windows = select_top_fused_windows(
            timeline,
            eff_min_dur=eff_min_dur,
            eff_max_dur=eff_max_dur,
            max_windows=max_reqs,
        )
        contact_sheets = [
            build_peak_contact_sheet(
                path,
                window_start=ws,
                window_end=we,
                peak_ts=pt,
                time_offset=time_offset,
                src_width=src_w,
                src_height=src_h,
                cell_width=int(cfg.multimodal.frame_width),
            )
            for ws, we, pt in peak_windows
        ]
        limiter = rpm_limiter or GeminiRPMLimiter(cfg.multimodal.effective_rpm_limit())

        # Batch sheets strictly into <= max_requests_per_video Gemini API calls.
        batch_size = max(1, math.ceil(len(contact_sheets) / max_reqs))
        sheet_batches = [
            contact_sheets[i : i + batch_size]
            for i in range(0, len(contact_sheets), batch_size)
        ][:max_reqs]

        responses: list[MultimodalClipBatch] = []
        for sheet_group in sheet_batches:
            system_prompt, user_prompt = _build_gemini_prompts(
                eff_start=eff_start,
                eff_end=eff_end,
                eff_min_dur=eff_min_dur,
                eff_max_dur=eff_max_dur,
                target_clips=target_clips,
                shot_cuts=shot_cuts,
                motion_samples=motion_samples,
                contact_sheets=sheet_group,
                custom_prompt=custom_prompt,
                imported_transcript=imported_transcript,
                timeline=timeline,
            )
            batch = _invoke_gemini_multimodal(
                api_key=api_key,
                model=cfg.multimodal.vision_model,
                temperature=float(cfg.multimodal.temperature),
                max_output_tokens=int(cfg.multimodal.max_output_tokens),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                keyframes=sheet_group,
                multimodal_client=multimodal_client,
                rpm_limiter=limiter,
            )
            responses.append(batch)

        candidates = _batch_to_candidates(
            responses,
            eff_start=eff_start,
            eff_end=eff_end,
            eff_max_dur=eff_max_dur,
            target_clips=target_clips,
            shot_cuts=shot_cuts,
            motion_samples=motion_samples,
            timeline=timeline,
        )
        return candidates, "multimodal_vision"

    candidates = _curate_by_fused_signals(
        eff_start=eff_start,
        eff_end=eff_end,
        eff_min_dur=eff_min_dur,
        eff_max_dur=eff_max_dur,
        target_clips=target_clips,
        motion_samples=motion_samples,
        shot_cuts=shot_cuts,
        timeline=timeline,
    )
    return candidates, "visual_motion"


__all__ = [
    "DEFAULT_CONTACT_SHEET_GRID",
    "DEFAULT_GEMINI_API_BASE",
    "DEFAULT_GEMINI_TIMEOUT_SEC",
    "DEFAULT_SCENE_THRESHOLD",
    "DEFAULT_TIMELINE_BUCKET_SEC",
    "FusedTimeline",
    "GeminiRPMLimiter",
    "MotionSample",
    "MultimodalClipBatch",
    "MultimodalClipItem",
    "MultimodalVisionError",
    "SampledKeyframe",
    "VisualSamplingResult",
    "build_peak_contact_sheet",
    "curate_visual_shorts",
    "format_mmss",
    "fuse_timeline_signals",
    "select_top_fused_windows",
    "summarize_window_signals",
]
