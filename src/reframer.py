"""Shot-aware active-speaker tracking, 4-mode auto-layout classification, and sendcmd export.

All timestamps inside ``LayoutKeyframe`` and ``ShotLayoutSegment`` remain in
source-clip time unless explicitly mapped via an optional ``TimelineMapper``
during ``sendcmd`` serialization.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from src.config import AppSettings, RenderConfig, TrackingConfig
from src.contracts import (
    LayoutClassifierMode,
    LayoutKeyframe,
    LayoutPlan,
    LayoutRegion,
    ScreensharePiPMetadata,
    ShotLayoutSegment,
    SplitScreenMetadata,
)
from src.ffmpeg_utils import (
    center_x_to_crop_x,
    clamp_crop_x,
    compute_scaled_width,
    compute_vertical_crop_width,
    ensure_even,
    escape_ffmpeg_filter_path,
)
from src.vision_probe import (
    DetectedFace,
    FrameObservation,
    ShotInterval,
    VisionProbeResult,
)

DEFAULT_HYSTERESIS_SEC = 0.8
DEFAULT_DEADZONE_NORM = 0.04
DEFAULT_SMOOTHING_ALPHA = 0.25
DEFAULT_SPLIT_SCREEN_THRESHOLD = 0.35
DEFAULT_JAW_WINDOW_SEC = 1.0
DEFAULT_ACTIVITY_VAR_THRESHOLD = 0.0015
DEFAULT_TRACK_MATCH_DISTANCE = 0.25
DEFAULT_PIP_MAX_AREA = 0.06
DEFAULT_PIP_MAX_WIDTH = 0.25
DEFAULT_PIP_CORNER_X_MARGIN = 0.28
DEFAULT_PIP_CORNER_Y_MARGIN = 0.32

_HYSTERESIS_EPS_SEC = 1e-6
_SWITCH_VARIANCE_RATIO = 1.15
_SWITCH_VARIANCE_EPS = 1e-5
_INITIAL_JAW_SWITCH_DELTA = 0.15
_CO_ACTIVE_SECOND_RATIO = 0.55
_DOMINANT_SECOND_MAX_RATIO = 0.45


class ReframerError(RuntimeError):
    """Raised when reframing analysis or FFmpeg sendcmd generation fails."""


@runtime_checkable
class TimelineMapperProtocol(Protocol):
    """Structural protocol for optional source-time -> post-jump-cut time mappers."""

    def map_time(self, source_time: float) -> float | None:
        """Map a source-clip timestamp (seconds) to output timeline seconds, or None if cut."""
        ...


class _FrozenReframerModel(BaseModel):
    """Immutable base model for internal reframing telemetry."""

    model_config = ConfigDict(frozen=True)


class ActiveSpeakerDecision(_FrozenReframerModel):
    """Per-frame active-speaker selection decision within a shot."""

    frame_index: int = Field(ge=0)
    timestamp: float = Field(ge=0.0)
    active_speaker_id: int | None = Field(default=None, ge=0)
    center_x: float = Field(default=0.5, ge=0.0, le=1.0)
    center_y: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rolling_variances: dict[int, float] = Field(default_factory=dict)
    locked: bool = False
    switched: bool = False


class ShotSpeakerAnalysis(_FrozenReframerModel):
    """Aggregated speaker tracks and activity statistics for one shot."""

    shot: ShotInterval
    speaker_count: int = Field(default=0, ge=0)
    speaker_ids: list[int] = Field(default_factory=list)
    speaker_observation_counts: dict[int, int] = Field(default_factory=dict)
    speaker_median_x: dict[int, float] = Field(default_factory=dict)
    speaker_median_y: dict[int, float] = Field(default_factory=dict)
    speaker_median_area: dict[int, float] = Field(default_factory=dict)
    speaker_median_width: dict[int, float] = Field(default_factory=dict)
    speaker_median_height: dict[int, float] = Field(default_factory=dict)
    decisions: list[ActiveSpeakerDecision] = Field(default_factory=list)
    switch_count: int = Field(default=0, ge=0)
    co_active_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    dominance_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    horizontal_separation: float = Field(default=0.0, ge=0.0, le=1.0)


def _clamp01(value: float) -> float:
    """Clamp a finite float into ``[0.0, 1.0]``."""
    if not math.isfinite(value):
        return 0.5
    return max(0.0, min(1.0, float(value)))


def compute_rolling_jaw_variance(
    samples: Sequence[tuple[float, float]],
    current_time: float,
    *,
    window_sec: float = DEFAULT_JAW_WINDOW_SEC,
) -> float:
    """Compute population variance of ``jawOpen`` values within ``[t - window_sec, t]``."""
    if window_sec <= 0.0:
        raise ValueError(f"window_sec must be > 0, got {window_sec}")
    cutoff = current_time - window_sec - _HYSTERESIS_EPS_SEC
    upper = current_time + _HYSTERESIS_EPS_SEC
    window_vals = [val for ts, val in samples if cutoff <= ts <= upper]
    if len(window_vals) < 2:
        return 0.0
    mean_val = sum(window_vals) / len(window_vals)
    return sum((val - mean_val) ** 2 for val in window_vals) / len(window_vals)


def apply_deadzone_ema(
    raw_value: float,
    prev_smoothed: float | None,
    *,
    alpha: float = DEFAULT_SMOOTHING_ALPHA,
    deadzone: float = DEFAULT_DEADZONE_NORM,
) -> float:
    """Ignore micro jitter smaller than ``deadzone`` before applying EMA smoothing."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha}")
    if deadzone < 0.0:
        raise ValueError(f"deadzone must be >= 0.0, got {deadzone}")

    clamped_raw = _clamp01(raw_value)
    if prev_smoothed is None:
        return clamped_raw
    if abs(clamped_raw - prev_smoothed) < deadzone:
        return _clamp01(prev_smoothed)
    return _clamp01(alpha * clamped_raw + (1.0 - alpha) * prev_smoothed)


class _SpeakerTrackState:
    """Mutable per-shot speaker track state used during frame-to-frame association."""

    def __init__(self, speaker_id: int, timestamp: float, face: DetectedFace) -> None:
        self.speaker_id = speaker_id
        self.last_timestamp = timestamp
        self.last_center_x = face.center_x
        self.last_center_y = face.center_y
        self.observations: list[tuple[float, DetectedFace]] = [(timestamp, face)]
        self.jaw_samples: list[tuple[float, float]] = [(timestamp, face.jaw_open)]

    def update(self, timestamp: float, face: DetectedFace) -> None:
        self.last_timestamp = timestamp
        self.last_center_x = face.center_x
        self.last_center_y = face.center_y
        self.observations.append((timestamp, face))
        self.jaw_samples.append((timestamp, face.jaw_open))


def _match_faces_to_tracks(
    faces: Sequence[DetectedFace],
    timestamp: float,
    tracks: dict[int, _SpeakerTrackState],
    next_speaker_id: int,
    *,
    match_distance: float,
) -> tuple[dict[int, DetectedFace], int]:
    """Assign each face in a single frame to a unique speaker ID via greedy nearest match."""
    if not faces:
        return {}, next_speaker_id

    candidate_pairs: list[tuple[float, int, int]] = []
    for face_idx, face in enumerate(faces):
        for speaker_id, track in tracks.items():
            dist = math.hypot(
                face.center_x - track.last_center_x,
                face.center_y - track.last_center_y,
            )
            if dist <= match_distance:
                candidate_pairs.append((dist, face_idx, speaker_id))

    candidate_pairs.sort(key=lambda item: item[0])
    used_faces: set[int] = set()
    used_tracks: set[int] = set()
    assigned: dict[int, DetectedFace] = {}

    for _, face_idx, speaker_id in candidate_pairs:
        if face_idx in used_faces or speaker_id in used_tracks:
            continue
        face = faces[face_idx]
        tracks[speaker_id].update(timestamp, face)
        assigned[speaker_id] = face
        used_faces.add(face_idx)
        used_tracks.add(speaker_id)

    for face_idx, face in enumerate(faces):
        if face_idx in used_faces:
            continue
        speaker_id = next_speaker_id
        next_speaker_id += 1
        tracks[speaker_id] = _SpeakerTrackState(speaker_id, timestamp, face)
        assigned[speaker_id] = face

    return assigned, next_speaker_id


def _speaker_rank_key(
    speaker_id: int,
    face: DetectedFace,
    rolling_var: float,
) -> tuple[float, float, float, int]:
    """Deterministic ordering key preferring high rolling jawOpen variance."""
    return (
        round(rolling_var, 9),
        face.jaw_open,
        face.area * face.confidence,
        -speaker_id,
    )


def _should_switch_speaker(
    *,
    best_id: int,
    best_face: DetectedFace,
    best_var: float,
    active_id: int,
    active_face: DetectedFace | None,
    active_var: float,
) -> bool:
    """Return True when ``best_id`` meaningfully outperforms the held ``active_id``."""
    if best_id == active_id:
        return False
    if active_face is None:
        return True
    if best_var > active_var * _SWITCH_VARIANCE_RATIO + _SWITCH_VARIANCE_EPS:
        return True
    if active_var < _SWITCH_VARIANCE_EPS and best_var < _SWITCH_VARIANCE_EPS:
        return (best_face.jaw_open - active_face.jaw_open) >= _INITIAL_JAW_SWITCH_DELTA
    return False


def detect_active_speakers_in_shot(
    shot: ShotInterval,
    frames: Sequence[FrameObservation],
    *,
    hysteresis_sec: float = DEFAULT_HYSTERESIS_SEC,
    jaw_window_sec: float = DEFAULT_JAW_WINDOW_SEC,
    activity_var_threshold: float = DEFAULT_ACTIVITY_VAR_THRESHOLD,
    match_distance: float = DEFAULT_TRACK_MATCH_DISTANCE,
) -> ShotSpeakerAnalysis:
    """Track speakers within a shot and select the active speaker with a 0.8s lock."""
    if hysteresis_sec < 0.0:
        raise ValueError(f"hysteresis_sec must be >= 0, got {hysteresis_sec}")

    sorted_frames = sorted(frames, key=lambda f: (f.timestamp, f.frame_index))
    tracks: dict[int, _SpeakerTrackState] = {}
    next_speaker_id = 0

    active_id: int | None = None
    last_switch_time: float = shot.start
    last_known_pos: tuple[float, float, float] = (0.5, 0.5, 1.0)
    switch_count = 0

    decisions: list[ActiveSpeakerDecision] = []
    multi_face_frames = 0
    co_active_frames = 0
    face_frames = 0
    clear_dominant_frames = 0

    for frame in sorted_frames:
        assigned, next_speaker_id = _match_faces_to_tracks(
            frame.faces,
            frame.timestamp,
            tracks,
            next_speaker_id,
            match_distance=match_distance,
        )
        if not assigned:
            decisions.append(
                ActiveSpeakerDecision(
                    frame_index=frame.frame_index,
                    timestamp=frame.timestamp,
                    active_speaker_id=active_id,
                    center_x=last_known_pos[0],
                    center_y=last_known_pos[1],
                    confidence=last_known_pos[2] if active_id is not None else 0.0,
                    rolling_variances={},
                    locked=False,
                    switched=False,
                )
            )
            continue

        face_frames += 1
        variances: dict[int, float] = {
            spk_id: compute_rolling_jaw_variance(
                tracks[spk_id].jaw_samples,
                frame.timestamp,
                window_sec=jaw_window_sec,
            )
            for spk_id in assigned
        }

        ranked = sorted(
            assigned.keys(),
            key=lambda spk_id: _speaker_rank_key(spk_id, assigned[spk_id], variances[spk_id]),
            reverse=True,
        )
        best_id = ranked[0]
        best_face = assigned[best_id]
        best_var = variances[best_id]

        if len(ranked) >= 2:
            multi_face_frames += 1
            second_id = ranked[1]
            second_var = variances[second_id]
            second_face = assigned[second_id]
            both_above_thresh = (
                best_var >= activity_var_threshold and second_var >= activity_var_threshold
            )
            second_near_top = (
                best_var >= activity_var_threshold
                and second_var >= best_var * _CO_ACTIVE_SECOND_RATIO
            )
            if both_above_thresh or second_near_top:
                co_active_frames += 1

            clear_by_var = (
                best_var >= activity_var_threshold
                and second_var <= best_var * _DOMINANT_SECOND_MAX_RATIO
            )
            clear_by_initial_jaw = (
                best_var < _SWITCH_VARIANCE_EPS
                and second_var < _SWITCH_VARIANCE_EPS
                and (best_face.jaw_open - second_face.jaw_open) >= _INITIAL_JAW_SWITCH_DELTA
            )
            if clear_by_var or clear_by_initial_jaw:
                clear_dominant_frames += 1
        elif best_var >= activity_var_threshold or best_face.jaw_open >= _INITIAL_JAW_SWITCH_DELTA:
            clear_dominant_frames += 1

        locked = False
        switched = False
        if active_id is None:
            active_id = best_id
            last_switch_time = frame.timestamp
        elif active_id != best_id:
            elapsed = frame.timestamp - last_switch_time
            if elapsed + _HYSTERESIS_EPS_SEC < hysteresis_sec:
                locked = True
            else:
                active_face = assigned.get(active_id)
                active_var = variances.get(active_id, 0.0)
                if _should_switch_speaker(
                    best_id=best_id,
                    best_face=best_face,
                    best_var=best_var,
                    active_id=active_id,
                    active_face=active_face,
                    active_var=active_var,
                ):
                    active_id = best_id
                    last_switch_time = frame.timestamp
                    switched = True
                    switch_count += 1

        chosen_face = assigned.get(active_id) if active_id is not None else None
        if chosen_face is not None:
            last_known_pos = (
                chosen_face.center_x,
                chosen_face.center_y,
                chosen_face.confidence,
            )

        decisions.append(
            ActiveSpeakerDecision(
                frame_index=frame.frame_index,
                timestamp=frame.timestamp,
                active_speaker_id=active_id,
                center_x=last_known_pos[0],
                center_y=last_known_pos[1],
                confidence=last_known_pos[2],
                rolling_variances=variances,
                locked=locked,
                switched=switched,
            )
        )

    significant_ids = _select_significant_speaker_ids(tracks, face_frames)
    median_x = {
        spk_id: statistics.median(face.center_x for _, face in tracks[spk_id].observations)
        for spk_id in significant_ids
    }
    median_y = {
        spk_id: statistics.median(face.center_y for _, face in tracks[spk_id].observations)
        for spk_id in significant_ids
    }
    median_area = {
        spk_id: statistics.median(face.area for _, face in tracks[spk_id].observations)
        for spk_id in significant_ids
    }
    median_width = {
        spk_id: statistics.median(face.width for _, face in tracks[spk_id].observations)
        for spk_id in significant_ids
    }
    median_height = {
        spk_id: statistics.median(face.height for _, face in tracks[spk_id].observations)
        for spk_id in significant_ids
    }

    horizontal_sep = 0.0
    if len(significant_ids) >= 2:
        top_two = sorted(
            significant_ids,
            key=lambda spk_id: len(tracks[spk_id].observations),
            reverse=True,
        )[:2]
        horizontal_sep = min(1.0, abs(median_x[top_two[0]] - median_x[top_two[1]]))

    co_active_ratio = co_active_frames / multi_face_frames if multi_face_frames > 0 else 0.0
    dominance_ratio = clear_dominant_frames / face_frames if face_frames > 0 else 0.0

    return ShotSpeakerAnalysis(
        shot=shot,
        speaker_count=len(significant_ids),
        speaker_ids=significant_ids,
        speaker_observation_counts={
            spk_id: len(tracks[spk_id].observations) for spk_id in significant_ids
        },
        speaker_median_x=median_x,
        speaker_median_y=median_y,
        speaker_median_area=median_area,
        speaker_median_width=median_width,
        speaker_median_height=median_height,
        decisions=decisions,
        switch_count=switch_count,
        co_active_ratio=_clamp01(co_active_ratio),
        dominance_ratio=_clamp01(dominance_ratio),
        horizontal_separation=_clamp01(horizontal_sep),
    )


def _select_significant_speaker_ids(
    tracks: dict[int, _SpeakerTrackState],
    face_frames: int,
) -> list[int]:
    """Filter out single-frame false-positive face blips when dominant speakers exist."""
    if not tracks:
        return []
    if len(tracks) == 1 or face_frames <= 2:
        return sorted(tracks.keys())

    min_obs = max(2, int(math.ceil(face_frames * 0.2)))
    kept = [spk_id for spk_id, tr in tracks.items() if len(tr.observations) >= min_obs]
    if kept:
        return sorted(kept)
    return sorted(tracks.keys())


def _detect_pip_corner(
    center_x: float,
    center_y: float,
) -> Literal["top_left", "top_right", "bottom_left", "bottom_right"] | None:
    """Return corner name when ``(center_x, center_y)`` lies in a screen corner, else None."""
    is_left = center_x <= DEFAULT_PIP_CORNER_X_MARGIN
    is_right = center_x >= 1.0 - DEFAULT_PIP_CORNER_X_MARGIN
    is_top = center_y <= DEFAULT_PIP_CORNER_Y_MARGIN
    is_bottom = center_y >= 1.0 - DEFAULT_PIP_CORNER_Y_MARGIN

    if not ((is_left or is_right) and (is_top or is_bottom)):
        return None
    if is_top and is_left:
        return "top_left"
    if is_top and is_right:
        return "top_right"
    if is_bottom and is_left:
        return "bottom_left"
    return "bottom_right"


def classify_shot_layout(
    analysis: ShotSpeakerAnalysis,
    *,
    split_screen_threshold: float = DEFAULT_SPLIT_SCREEN_THRESHOLD,
    pip_max_area: float = DEFAULT_PIP_MAX_AREA,
    pip_max_width: float = DEFAULT_PIP_MAX_WIDTH,
) -> LayoutClassifierMode:
    """Classify a shot into one of the 4 framing modes."""
    if analysis.speaker_count <= 0:
        return "single_crop"

    if analysis.speaker_count == 1:
        spk_id = analysis.speaker_ids[0]
        med_area = analysis.speaker_median_area.get(spk_id, 0.0)
        med_width = analysis.speaker_median_width.get(spk_id, 0.0)
        med_cx = analysis.speaker_median_x.get(spk_id, 0.5)
        med_cy = analysis.speaker_median_y.get(spk_id, 0.5)
        if (
            med_area <= pip_max_area
            and med_width <= pip_max_width
            and _detect_pip_corner(med_cx, med_cy) is not None
        ):
            return "screenshare_pip"
        return "single_crop"

    # 2+ speakers
    if analysis.speaker_count == 2:
        if (
            analysis.switch_count >= 1
            and analysis.co_active_ratio < 0.45
            and analysis.dominance_ratio >= 0.35
        ):
            return "active_speaker_cut"
        if (
            analysis.horizontal_separation >= split_screen_threshold
            or analysis.co_active_ratio >= 0.45
        ):
            return "split_vertical_2speaker"
        return "single_crop"

    # 3+ speakers
    if analysis.switch_count >= 1 and analysis.dominance_ratio >= 0.30:
        return "active_speaker_cut"
    if (
        analysis.horizontal_separation >= split_screen_threshold
        or analysis.co_active_ratio >= 0.45
    ):
        return "split_vertical_2speaker"
    return "single_crop"


def _build_centered_source_crop(
    *,
    role: Literal["primary", "top_speaker", "bottom_speaker", "background", "pip_face"],
    speaker_id: int | None,
    center_x: float,
    center_y: float,
    source_width: int,
    source_height: int,
    dst_x: int,
    dst_y: int,
    dst_w: int,
    dst_h: int,
    zoom_height_ratio: float = 1.0,
) -> LayoutRegion:
    """Build a clamped even-dimension source crop mapped to a target rectangle."""
    target_aspect = dst_w / dst_h
    desired_h = ensure_even(source_height * zoom_height_ratio, minimum=2)
    desired_h = min(source_height if source_height % 2 == 0 else source_height - 1, desired_h)
    desired_h = max(2, desired_h)

    crop_w = ensure_even(desired_h * target_aspect, minimum=2)
    if crop_w > source_width:
        crop_w = source_width if source_width % 2 == 0 else max(2, source_width - 1)
        crop_h = ensure_even(crop_w / target_aspect, minimum=2)
        crop_h = min(source_height if source_height % 2 == 0 else source_height - 1, crop_h)
        crop_h = max(2, crop_h)
    else:
        crop_h = desired_h

    raw_x = center_x * source_width - crop_w / 2.0
    raw_y = center_y * source_height - crop_h / 2.0
    src_x = clamp_crop_x(raw_x, source_width, crop_w)
    src_y = clamp_crop_x(raw_y, source_height, crop_h)

    return LayoutRegion(
        role=role,
        speaker_id=speaker_id,
        x=_clamp01(src_x / source_width),
        y=_clamp01(src_y / source_height),
        width=max(1e-6, min(1.0, crop_w / source_width)),
        height=max(1e-6, min(1.0, crop_h / source_height)),
        src_x=src_x,
        src_y=src_y,
        src_w=crop_w,
        src_h=crop_h,
        dst_x=dst_x,
        dst_y=dst_y,
        dst_w=dst_w,
        dst_h=dst_h,
    )


def build_split_screen_metadata(
    analysis: ShotSpeakerAnalysis,
    *,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    input_label: str = "0:v",
    output_label: str = "vout",
) -> SplitScreenMetadata:
    """Build top/bottom vertical split-screen crop rects and FFmpeg filter_complex snippet."""
    if len(analysis.speaker_ids) < 2:
        raise ValueError("split_vertical_2speaker metadata requires at least 2 speakers.")

    top_two = sorted(
        analysis.speaker_ids,
        key=lambda sid: (analysis.speaker_observation_counts.get(sid, 0), -sid),
        reverse=True,
    )[:2]
    ordered = sorted(top_two, key=lambda sid: analysis.speaker_median_x[sid])
    top_id, bot_id = ordered[0], ordered[1]

    top_h = ensure_even(target_height / 2.0, minimum=2)
    bot_h = max(2, target_height - top_h)

    top_region = _build_centered_source_crop(
        role="top_speaker",
        speaker_id=top_id,
        center_x=analysis.speaker_median_x[top_id],
        center_y=analysis.speaker_median_y[top_id],
        source_width=source_width,
        source_height=source_height,
        dst_x=0,
        dst_y=0,
        dst_w=target_width,
        dst_h=top_h,
    )
    bottom_region = _build_centered_source_crop(
        role="bottom_speaker",
        speaker_id=bot_id,
        center_x=analysis.speaker_median_x[bot_id],
        center_y=analysis.speaker_median_y[bot_id],
        source_width=source_width,
        source_height=source_height,
        dst_x=0,
        dst_y=top_h,
        dst_w=target_width,
        dst_h=bot_h,
    )

    filter_complex = (
        f"[{input_label}]split=2[vtop_src][vbot_src];"
        f"[vtop_src]crop=w={top_region.src_w}:h={top_region.src_h}"
        f":x={top_region.src_x}:y={top_region.src_y},"
        f"scale={top_region.dst_w}:{top_region.dst_h}:flags=lanczos[vtop];"
        f"[vbot_src]crop=w={bottom_region.src_w}:h={bottom_region.src_h}"
        f":x={bottom_region.src_x}:y={bottom_region.src_y},"
        f"scale={bottom_region.dst_w}:{bottom_region.dst_h}:flags=lanczos[vbot];"
        f"[vtop][vbot]vstack=inputs=2[{output_label}]"
    )

    return SplitScreenMetadata(
        top_region=top_region,
        bottom_region=bottom_region,
        speaker_separation=analysis.horizontal_separation,
        co_active=analysis.co_active_ratio >= 0.45,
        filter_complex=filter_complex,
    )


def build_screenshare_pip_metadata(
    analysis: ShotSpeakerAnalysis,
    *,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    input_label: str = "0:v",
    output_label: str = "vout",
) -> ScreensharePiPMetadata:
    """Build screenshare background + corner face PiP metadata and FFmpeg filter_complex."""
    if not analysis.speaker_ids:
        raise ValueError("screenshare_pip metadata requires at least 1 corner speaker.")

    spk_id = analysis.speaker_ids[0]
    med_cx = analysis.speaker_median_x[spk_id]
    med_cy = analysis.speaker_median_y[spk_id]
    med_w = analysis.speaker_median_width[spk_id]
    med_h = analysis.speaker_median_height[spk_id]

    corner = _detect_pip_corner(med_cx, med_cy) or "bottom_right"

    src_even_w = source_width if source_width % 2 == 0 else max(2, source_width - 1)
    src_even_h = source_height if source_height % 2 == 0 else max(2, source_height - 1)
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
        dst_w=target_width,
        dst_h=target_height,
    )

    pip_dst_w = ensure_even(target_width * 0.30, minimum=2)
    pip_dst_h = ensure_even(pip_dst_w * 4.0 / 3.0, minimum=2)
    margin_x = max(16, int(round(target_width * 0.04)))
    # Keep PiP safely above bottom caption zone (MarginV=420) when bottom-aligned.
    safe_bottom_pad = max(120, int(round(target_height * 0.24)))
    pip_dst_x = margin_x if "left" in corner else max(0, target_width - pip_dst_w - margin_x)
    pip_dst_y = max(0, target_height - pip_dst_h - safe_bottom_pad)

    zoom_h = max(0.24, min(0.45, max(med_h * 1.9, med_w * 1.8)))
    face_region = _build_centered_source_crop(
        role="pip_face",
        speaker_id=spk_id,
        center_x=med_cx,
        center_y=med_cy,
        source_width=source_width,
        source_height=source_height,
        dst_x=pip_dst_x,
        dst_y=pip_dst_y,
        dst_w=pip_dst_w,
        dst_h=pip_dst_h,
        zoom_height_ratio=zoom_h,
    )

    filter_complex = (
        f"[{input_label}]split=2[vbg_src][vpip_src];"
        f"[vbg_src]crop=w={bg_region.src_w}:h={bg_region.src_h}"
        f":x={bg_region.src_x}:y={bg_region.src_y},"
        f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
        f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/3:color=black[vbg];"
        f"[vpip_src]crop=w={face_region.src_w}:h={face_region.src_h}"
        f":x={face_region.src_x}:y={face_region.src_y},"
        f"scale={face_region.dst_w}:{face_region.dst_h}:flags=lanczos[vpip];"
        f"[vbg][vpip]overlay=x={face_region.dst_x}:y={face_region.dst_y}[{output_label}]"
    )

    return ScreensharePiPMetadata(
        background_region=bg_region,
        face_region=face_region,
        corner=corner,
        filter_complex=filter_complex,
    )


def _legacy_mode_for_classifier(
    layout_mode: LayoutClassifierMode,
    *,
    has_faces: bool,
) -> Literal["single", "split", "wide", "center"]:
    """Map 4-mode classifier labels onto legacy LayoutKeyframe/LayoutPlan mode literals."""
    if not has_faces:
        return "center"
    if layout_mode == "split_vertical_2speaker":
        return "split"
    if layout_mode == "screenshare_pip":
        return "wide"
    return "single"


def _resolve_shots_and_frames(
    vision_result: VisionProbeResult,
    *,
    start_sec: float | None,
    end_sec: float | None,
) -> list[tuple[ShotInterval, list[FrameObservation]]]:
    """Resolve shot intervals and frames filtered to optional ``[start_sec, end_sec]``."""
    clip_start = 0.0 if start_sec is None else max(0.0, float(start_sec))
    raw_end = vision_result.duration_sec if end_sec is None else float(end_sec)
    if raw_end < clip_start:
        raise ValueError(f"end_sec ({raw_end}) must be >= start_sec ({clip_start})")

    if vision_result.shots:
        shots = list(vision_result.shots)
    else:
        last_ts = max((f.timestamp for f in vision_result.frames), default=0.0)
        fallback_end = max(raw_end, last_ts, clip_start)
        shots = [ShotInterval(shot_index=0, start=clip_start, end=fallback_end)]

    resolved: list[tuple[ShotInterval, list[FrameObservation]]] = []
    for shot in shots:
        if start_sec is not None or end_sec is not None:
            clipped_start = max(shot.start, clip_start)
            clipped_end = min(shot.end, raw_end)
            if clipped_end < clipped_start:
                continue
            if clipped_end == clipped_start and shot.duration > 0.0:
                continue
            effective_shot = ShotInterval(
                shot_index=shot.shot_index,
                start=clipped_start,
                end=clipped_end,
            )
            shot_frames = [
                f for f in vision_result.frames_in_shot(shot)
                if clipped_start <= f.timestamp <= clipped_end
            ]
        else:
            effective_shot = shot
            shot_frames = vision_result.frames_in_shot(shot)

        resolved.append((effective_shot, shot_frames))

    return resolved


def build_layout_plan(
    vision_result: VisionProbeResult,
    *,
    clip_id: str = "",
    tracking_config: TrackingConfig | None = None,
    render_config: RenderConfig | None = None,
    settings: AppSettings | None = None,
    hysteresis_sec: float = DEFAULT_HYSTERESIS_SEC,
    deadzone: float = DEFAULT_DEADZONE_NORM,
    jaw_window_sec: float = DEFAULT_JAW_WINDOW_SEC,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> LayoutPlan:
    """Build an immutable ``LayoutPlan`` in source-clip time from ``VisionProbeResult``."""
    t_cfg = tracking_config or (settings.tracking if settings is not None else TrackingConfig())
    r_cfg = render_config or (settings.render if settings is not None else RenderConfig())

    scaled_width = compute_scaled_width(
        vision_result.source_width,
        vision_result.source_height,
        r_cfg.target_height,
    )
    crop_width = compute_vertical_crop_width(r_cfg.target_height)

    shot_pairs = _resolve_shots_and_frames(
        vision_result,
        start_sec=start_sec,
        end_sec=end_sec,
    )

    all_keyframes: list[LayoutKeyframe] = []
    segments: list[ShotLayoutSegment] = []
    mode_durations: dict[LayoutClassifierMode, float] = {}
    legacy_modes_seen: set[Literal["single", "split", "wide", "center"]] = set()
    first_split_meta: SplitScreenMetadata | None = None
    first_pip_meta: ScreensharePiPMetadata | None = None

    for shot, shot_frames in shot_pairs:
        analysis = detect_active_speakers_in_shot(
            shot,
            shot_frames,
            hysteresis_sec=hysteresis_sec,
            jaw_window_sec=jaw_window_sec,
        )
        layout_mode = classify_shot_layout(
            analysis,
            split_screen_threshold=t_cfg.split_screen_threshold,
        )

        split_meta: SplitScreenMetadata | None = None
        pip_meta: ScreensharePiPMetadata | None = None
        regions: list[LayoutRegion] = []
        filter_complex = ""

        if layout_mode == "split_vertical_2speaker":
            split_meta = build_split_screen_metadata(
                analysis,
                source_width=vision_result.source_width,
                source_height=vision_result.source_height,
                target_width=r_cfg.target_width,
                target_height=r_cfg.target_height,
            )
            regions = [split_meta.top_region, split_meta.bottom_region]
            filter_complex = split_meta.filter_complex
            if first_split_meta is None:
                first_split_meta = split_meta
        elif layout_mode == "screenshare_pip":
            pip_meta = build_screenshare_pip_metadata(
                analysis,
                source_width=vision_result.source_width,
                source_height=vision_result.source_height,
                target_width=r_cfg.target_width,
                target_height=r_cfg.target_height,
            )
            regions = [pip_meta.background_region, pip_meta.face_region]
            filter_complex = pip_meta.filter_complex
            if first_pip_meta is None:
                first_pip_meta = pip_meta

        legacy_mode = _legacy_mode_for_classifier(
            layout_mode,
            has_faces=analysis.speaker_count > 0,
        )
        legacy_modes_seen.add(legacy_mode)
        mode_durations[layout_mode] = mode_durations.get(layout_mode, 0.0) + max(
            shot.duration, 1e-3
        )

        shot_keyframes = _build_shot_keyframes(
            shot=shot,
            analysis=analysis,
            layout_mode=layout_mode,
            legacy_mode=legacy_mode,
            alpha=t_cfg.smoothing_alpha,
            deadzone=deadzone,
            scaled_width=scaled_width,
            crop_width=crop_width,
        )
        all_keyframes.extend(shot_keyframes)

        segments.append(
            ShotLayoutSegment(
                start=shot.start,
                end=shot.end,
                shot_index=shot.shot_index,
                layout_mode=layout_mode,
                speaker_count=analysis.speaker_count,
                active_speaker_ids=analysis.speaker_ids,
                regions=regions,
                split_metadata=split_meta,
                pip_metadata=pip_meta,
                filter_complex=filter_complex,
            )
        )

    if not all_keyframes:
        fallback_ts = 0.0 if start_sec is None else max(0.0, float(start_sec))
        all_keyframes.append(
            LayoutKeyframe(
                timestamp=fallback_ts,
                center_x=0.5,
                center_y=0.5,
                mode="center",
                crop_x=center_x_to_crop_x(0.5, scaled_width, crop_width),
                confidence=0.0,
                shot_index=0,
                layout_mode="single_crop",
            )
        )

    all_keyframes.sort(key=lambda kf: kf.timestamp)

    dominant_layout_mode: LayoutClassifierMode = (
        max(mode_durations.items(), key=lambda item: item[1])[0]
        if mode_durations
        else "single_crop"
    )
    overall_mode: Literal["single", "split", "wide", "center", "auto"]
    if len(legacy_modes_seen) == 1:
        overall_mode = next(iter(legacy_modes_seen))
    else:
        overall_mode = "auto"

    return LayoutPlan(
        clip_id=clip_id,
        source_width=vision_result.source_width,
        source_height=vision_result.source_height,
        target_width=r_cfg.target_width,
        target_height=r_cfg.target_height,
        mode=overall_mode,
        keyframes=all_keyframes,
        layout_mode=dominant_layout_mode,
        scaled_width=scaled_width,
        crop_width=crop_width,
        segments=segments,
        split_metadata=first_split_meta,
        pip_metadata=first_pip_meta,
    )


def _build_shot_keyframes(
    *,
    shot: ShotInterval,
    analysis: ShotSpeakerAnalysis,
    layout_mode: LayoutClassifierMode,
    legacy_mode: Literal["single", "split", "wide", "center"],
    alpha: float,
    deadzone: float,
    scaled_width: int,
    crop_width: int,
) -> list[LayoutKeyframe]:
    """Convert shot speaker decisions into smoothed ``LayoutKeyframe`` items."""
    if analysis.speaker_count <= 0 or not analysis.decisions:
        centered_x = center_x_to_crop_x(0.5, scaled_width, crop_width)
        return [
            LayoutKeyframe(
                timestamp=shot.start,
                center_x=0.5,
                center_y=0.5,
                mode="center",
                crop_x=centered_x,
                confidence=0.0,
                shot_index=shot.shot_index,
                speaker_id=None,
                layout_mode=layout_mode,
            )
        ]

    keyframes: list[LayoutKeyframe] = []
    ema_x: float | None = None
    ema_y: float | None = None
    prev_speaker_id: int | None = None

    for decision in analysis.decisions:
        if decision.active_speaker_id is None:
            raw_x = 0.5 if ema_x is None else ema_x
            raw_y = 0.5 if ema_y is None else ema_y
        else:
            raw_x = decision.center_x
            raw_y = decision.center_y

        if (
            layout_mode == "active_speaker_cut"
            and decision.active_speaker_id is not None
            and decision.active_speaker_id != prev_speaker_id
        ):
            # Snap cleanly on an active-speaker cut so camera doesn't pan across background.
            ema_x = None
            ema_y = None

        ema_x = apply_deadzone_ema(raw_x, ema_x, alpha=alpha, deadzone=deadzone)
        ema_y = apply_deadzone_ema(raw_y, ema_y, alpha=alpha, deadzone=deadzone)
        prev_speaker_id = decision.active_speaker_id

        crop_x = center_x_to_crop_x(ema_x, scaled_width, crop_width)
        keyframes.append(
            LayoutKeyframe(
                timestamp=decision.timestamp,
                center_x=ema_x,
                center_y=ema_y,
                mode=legacy_mode,
                crop_x=crop_x,
                confidence=decision.confidence,
                shot_index=shot.shot_index,
                speaker_id=decision.active_speaker_id,
                layout_mode=layout_mode,
            )
        )

    return keyframes


def _resolve_mapped_timestamp(
    source_time: float,
    timeline_mapper: Any | None,
) -> float | None:
    """Map source-clip timestamp using ``timeline_mapper`` when provided."""
    if timeline_mapper is None:
        return source_time
    if hasattr(timeline_mapper, "map_time"):
        return timeline_mapper.map_time(source_time)
    if callable(timeline_mapper):
        return timeline_mapper(source_time)
    raise TypeError(
        "timeline_mapper must provide a .map_time(source_time) method or be callable."
    )


def serialize_sendcmd(
    layout_plan: LayoutPlan,
    *,
    timeline_mapper: TimelineMapperProtocol | None = None,
    target_filter: str = "crop@cam",
    deduplicate: bool = True,
) -> str:
    """Serialize ``LayoutPlan`` into an FFmpeg ``sendcmd`` script updating only ``x``.

    Keeps crop dimensions constant at ``w=ih*9/16:h=ih`` and clamps ``x`` to
    ``[0, scaled_width - crop_width]`` matching ``scale=-2:<target_height>``.
    """
    scaled_width = layout_plan.scaled_width or compute_scaled_width(
        layout_plan.source_width,
        layout_plan.source_height,
        layout_plan.target_height,
    )
    crop_width = layout_plan.crop_width or compute_vertical_crop_width(layout_plan.target_height)

    sorted_kfs = sorted(layout_plan.keyframes, key=lambda kf: kf.timestamp)
    lines: list[str] = []
    prev_t: float | None = None
    prev_x: int | None = None

    for kf in sorted_kfs:
        mapped_t = _resolve_mapped_timestamp(kf.timestamp, timeline_mapper)
        if mapped_t is None or not math.isfinite(mapped_t):
            continue
        t_val = max(0.0, float(mapped_t))
        if prev_t is not None and t_val < prev_t:
            t_val = prev_t

        if kf.crop_x is not None:
            x_px = clamp_crop_x(kf.crop_x, scaled_width, crop_width)
        else:
            x_px = center_x_to_crop_x(kf.center_x, scaled_width, crop_width)

        if deduplicate and prev_x is not None and x_px == prev_x:
            continue

        lines.append(f"{t_val:.3f} [enter] {target_filter} x {x_px};")
        prev_t = t_val
        prev_x = x_px

    if not lines:
        fallback_x = center_x_to_crop_x(0.5, scaled_width, crop_width)
        lines.append(f"0.000 [enter] {target_filter} x {fallback_x};")

    return "\n".join(lines) + "\n"


def write_sendcmd_script(
    layout_plan: LayoutPlan,
    output_path: Path | str,
    *,
    timeline_mapper: TimelineMapperProtocol | None = None,
    target_filter: str = "crop@cam",
    deduplicate: bool = True,
) -> Path:
    """Write ``serialize_sendcmd`` output to ``output_path`` using LF newlines."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = serialize_sendcmd(
        layout_plan,
        timeline_mapper=timeline_mapper,
        target_filter=target_filter,
        deduplicate=deduplicate,
    )
    target.write_text(content, encoding="utf-8", newline="\n")
    return target


def build_crop_filter_chain(
    sendcmd_path: Path | str,
    *,
    target_height: int = 1920,
    input_label: str = "0:v",
    output_label: str = "vcrop",
    filter_name: str = "crop@cam",
) -> str:
    """Build single-pass ``scale=-2:<target_height>,sendcmd=f=...,crop@cam=w=ih*9/16:h=ih``."""
    escaped_path = escape_ffmpeg_filter_path(sendcmd_path)
    return (
        f"[{input_label}]scale=-2:{target_height}:flags=lanczos,"
        f"sendcmd=f={escaped_path},"
        f"{filter_name}=w=ih*9/16:h=ih:x=0:y=0[{output_label}]"
    )


def build_layout_filter_complex(
    layout_plan: LayoutPlan,
    *,
    sendcmd_path: Path | str | None = None,
    input_label: str = "0:v",
    output_label: str = "vout",
) -> str:
    """Return an FFmpeg ``filter_complex`` snippet honoring ``layout_plan`` mode & metadata."""
    if layout_plan.layout_mode == "split_vertical_2speaker" and layout_plan.split_metadata:
        meta = layout_plan.split_metadata
        top = meta.top_region
        bot = meta.bottom_region
        return (
            f"[{input_label}]split=2[vtop_src][vbot_src];"
            f"[vtop_src]crop=w={top.src_w}:h={top.src_h}:x={top.src_x}:y={top.src_y},"
            f"scale={top.dst_w}:{top.dst_h}:flags=lanczos[vtop];"
            f"[vbot_src]crop=w={bot.src_w}:h={bot.src_h}:x={bot.src_x}:y={bot.src_y},"
            f"scale={bot.dst_w}:{bot.dst_h}:flags=lanczos[vbot];"
            f"[vtop][vbot]vstack=inputs=2[{output_label}]"
        )

    if layout_plan.layout_mode == "screenshare_pip" and layout_plan.pip_metadata:
        meta = layout_plan.pip_metadata
        bg = meta.background_region
        face = meta.face_region
        return (
            f"[{input_label}]split=2[vbg_src][vpip_src];"
            f"[vbg_src]crop=w={bg.src_w}:h={bg.src_h}:x={bg.src_x}:y={bg.src_y},"
            f"scale={layout_plan.target_width}:{layout_plan.target_height}:"
            f"force_original_aspect_ratio=decrease,"
            f"pad={layout_plan.target_width}:{layout_plan.target_height}:"
            f"(ow-iw)/2:(oh-ih)/3:color=black[vbg];"
            f"[vpip_src]crop=w={face.src_w}:h={face.src_h}:x={face.src_x}:y={face.src_y},"
            f"scale={face.dst_w}:{face.dst_h}:flags=lanczos[vpip];"
            f"[vbg][vpip]overlay=x={face.dst_x}:y={face.dst_y}[{output_label}]"
        )

    if sendcmd_path is None:
        raise ValueError("sendcmd_path is required for single_crop/active_speaker_cut plans.")
    return build_crop_filter_chain(
        sendcmd_path,
        target_height=layout_plan.target_height,
        input_label=input_label,
        output_label=output_label,
    )


__all__ = [
    "ActiveSpeakerDecision",
    "DEFAULT_ACTIVITY_VAR_THRESHOLD",
    "DEFAULT_DEADZONE_NORM",
    "DEFAULT_HYSTERESIS_SEC",
    "DEFAULT_JAW_WINDOW_SEC",
    "DEFAULT_PIP_CORNER_X_MARGIN",
    "DEFAULT_PIP_CORNER_Y_MARGIN",
    "DEFAULT_PIP_MAX_AREA",
    "DEFAULT_PIP_MAX_WIDTH",
    "DEFAULT_SMOOTHING_ALPHA",
    "DEFAULT_SPLIT_SCREEN_THRESHOLD",
    "DEFAULT_TRACK_MATCH_DISTANCE",
    "ReframerError",
    "ShotSpeakerAnalysis",
    "TimelineMapperProtocol",
    "apply_deadzone_ema",
    "build_crop_filter_chain",
    "build_layout_filter_complex",
    "build_layout_plan",
    "build_screenshare_pip_metadata",
    "build_split_screen_metadata",
    "classify_shot_layout",
    "compute_rolling_jaw_variance",
    "detect_active_speakers_in_shot",
    "serialize_sendcmd",
    "write_sendcmd_script",
]
