"""Low-CPU video shot-boundary and 320px @ 2.5 FPS MediaPipe Face Landmarker probing.

All detected shot intervals and frame observations use source-clip timestamps
(seconds from clip start) and normalized ``[0.0, 1.0]`` coordinates.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import httpx
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import PROJECT_ROOT, AppSettings, TrackingConfig
from src.ingest import _resolve_binary

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_FACE_LANDMARKER_MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "face_landmarker.task"

DEFAULT_SCENE_THRESHOLD = 0.3
DEFAULT_NUM_FACES = 4
DEFAULT_PIPE_WIDTH = 320
DEFAULT_SAMPLE_FPS = 2.5
DEFAULT_MOTION_NOISE_FLOOR = 4

_SHOWINFO_PTS_TIME_RE = re.compile(r"\bpts_time:\s*([-+]?\d+(?:\.\d+)?)")
_MIN_SHOT_BOUNDARY_GAP_SEC = 1e-4

_STD_ERROR_HANDLE = -12
_STDERR_HANDLE_LOCK = threading.Lock()
_PERSISTENT_NULL_STREAM: IO[bytes] | None = None
_PERSISTENT_NULL_HANDLE: int | None = None


@contextmanager
def _stable_windows_stderr_handle() -> Iterator[None]:
    """Bind Windows ``STD_ERROR_HANDLE`` to an immortal ``os.devnull`` handle during C++ init.

    MediaPipe's native library reads/caches ``STD_ERROR_HANDLE`` during
    ``FaceLandmarker.create_from_options``. Under ``pytest`` default FD capture,
    transient ``fd=2`` temp handles are closed between tests, causing subsequent
    native calls to raise Windows ``0xc0000008`` (``STATUS_INVALID_HANDLE``).
    """
    if os.name != "nt":
        yield
        return

    import msvcrt

    global _PERSISTENT_NULL_STREAM, _PERSISTENT_NULL_HANDLE
    with _STDERR_HANDLE_LOCK:
        if _PERSISTENT_NULL_HANDLE is None:
            _PERSISTENT_NULL_STREAM = open(os.devnull, "wb")
            handle = msvcrt.get_osfhandle(_PERSISTENT_NULL_STREAM.fileno())
            _PERSISTENT_NULL_HANDLE = handle if handle not in (-1, 0) else None

        if _PERSISTENT_NULL_HANDLE is None:
            yield
            return

        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.argtypes = [ctypes.c_int32]
        kernel32.GetStdHandle.restype = ctypes.c_void_p
        kernel32.SetStdHandle.argtypes = [ctypes.c_int32, ctypes.c_void_p]
        kernel32.SetStdHandle.restype = ctypes.c_int

        prev_handle = kernel32.GetStdHandle(_STD_ERROR_HANDLE)
        kernel32.SetStdHandle(_STD_ERROR_HANDLE, _PERSISTENT_NULL_HANDLE)
        try:
            yield
        finally:
            kernel32.SetStdHandle(_STD_ERROR_HANDLE, prev_handle)


class VisionProbeError(RuntimeError):
    """Raised when video probing, FFmpeg piping, model download, or inference fails."""


class _FrozenVisionModel(BaseModel):
    """Base immutable Pydantic v2 model for vision probe outputs."""

    model_config = ConfigDict(frozen=True)


class DetectedFace(_FrozenVisionModel):
    """Normalized face bounding box and jawOpen blendshape score in a probed frame."""

    face_index: int = Field(default=0, ge=0)
    x_min: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    width: float = Field(ge=0.0, le=1.0)
    height: float = Field(ge=0.0, le=1.0)
    center_x: float = Field(ge=0.0, le=1.0)
    center_y: float = Field(ge=0.0, le=1.0)
    area: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    jaw_open: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def x_max(self) -> float:
        """Return clamped right bounding coordinate in normalized frame space."""
        return min(1.0, self.x_min + self.width)

    @property
    def y_max(self) -> float:
        """Return clamped bottom bounding coordinate in normalized frame space."""
        return min(1.0, self.y_min + self.height)


class FrameObservation(_FrozenVisionModel):
    """Per-frame face detections and motion telemetry indexed by source-clip timestamp."""

    frame_index: int = Field(ge=0)
    timestamp: float = Field(ge=0.0)
    faces: list[DetectedFace] = Field(default_factory=list)
    motion_x: float = Field(default=0.5, ge=0.0, le=1.0)
    motion_energy: float = Field(default=0.0, ge=0.0, le=1.0)


class ShotInterval(_FrozenVisionModel):
    """Contiguous shot interval in source-clip seconds."""

    shot_index: int = Field(default=0, ge=0)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ShotInterval:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        """Return shot duration in seconds."""
        return self.end - self.start


ShotBoundary = ShotInterval


class VisionProbeResult(_FrozenVisionModel):
    """Complete shot-boundary and face-tracking telemetry for a source video."""

    source_path: str = ""
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    duration_sec: float = Field(ge=0.0)
    pipe_width: int = Field(gt=0)
    pipe_height: int = Field(gt=0)
    sample_fps: float = Field(gt=0.0)
    shots: list[ShotInterval] = Field(default_factory=list)
    frames: list[FrameObservation] = Field(default_factory=list)

    def frames_in_shot(self, shot: ShotInterval) -> list[FrameObservation]:
        """Return observations belonging to ``shot`` in source-clip time."""
        is_last = bool(self.shots) and shot.shot_index == self.shots[-1].shot_index
        if is_last or shot.end >= self.duration_sec:
            return [f for f in self.frames if shot.start <= f.timestamp <= shot.end]
        return [f for f in self.frames if shot.start <= f.timestamp < shot.end]


def _clamp01(value: float) -> float:
    """Clamp a finite float into ``[0.0, 1.0]``."""
    if not math.isfinite(value):
        return 0.0
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def _parse_positive_int(value: Any) -> int | None:
    """Parse a positive integer or return None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_finite_float(value: Any) -> float | None:
    """Parse a finite float or return None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def compute_scaled_height(source_width: int, source_height: int, pipe_width: int) -> int:
    """Compute an even scaled height >= 2 preserving aspect ratio for ``pipe_width``."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError(
            f"source dimensions must be > 0, got {source_width}x{source_height}"
        )
    if pipe_width <= 0:
        raise ValueError(f"pipe_width must be > 0, got {pipe_width}")

    raw_height = (pipe_width * source_height) / source_width
    even_height = int(round(raw_height / 2.0)) * 2
    return max(2, even_height)


def _extract_stream_rotation(stream: dict[str, Any]) -> int:
    """Extract display rotation angle (degrees) from ffprobe stream metadata."""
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


def probe_video_metadata(
    video_path: Path | str,
    *,
    ffprobe_bin: str | None = None,
) -> tuple[int, int, float]:
    """Return ``(width, height, duration_sec)`` of the primary video stream via ffprobe."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    binary = ffprobe_bin or _resolve_binary("ffprobe")
    cmd = [
        binary,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,duration,side_data_list:stream_tags=rotate:format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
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
        raise VisionProbeError(f"ffprobe failed for {path}: {detail}")

    try:
        payload = json.loads((proc.stdout or "").strip() or "{}")
    except json.JSONDecodeError as exc:
        raise VisionProbeError(f"ffprobe returned invalid JSON for {path}: {exc}") from exc

    streams = payload.get("streams") if isinstance(payload, dict) else None
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        raise VisionProbeError(f"No video stream found in {path}")

    stream = streams[0]
    width = _parse_positive_int(stream.get("width"))
    height = _parse_positive_int(stream.get("height"))
    if width is None or height is None:
        raise VisionProbeError(f"Invalid video dimensions in {path}: {stream}")

    # FFmpeg auto-rotates decoded frames by default; align probed dimensions accordingly.
    if _extract_stream_rotation(stream) in {90, 270}:
        width, height = height, width

    fmt = payload.get("format") if isinstance(payload, dict) else None
    fmt_dict = fmt if isinstance(fmt, dict) else {}
    duration = _parse_finite_float(fmt_dict.get("duration"))
    if duration is None or duration <= 0.0:
        duration = _parse_finite_float(stream.get("duration")) or 0.0

    return width, height, max(0.0, duration)


def parse_showinfo_pts_times(stderr_text: str) -> list[float]:
    """Parse sorted non-negative ``pts_time`` timestamps from FFmpeg ``showinfo`` logs."""
    if not stderr_text:
        return []

    parsed: list[float] = []
    for match in _SHOWINFO_PTS_TIME_RE.finditer(stderr_text):
        ts = _parse_finite_float(match.group(1))
        if ts is not None and ts >= 0.0:
            parsed.append(ts)

    parsed.sort()
    return parsed


def build_shot_intervals(
    cut_timestamps: Sequence[float],
    duration_sec: float,
) -> list[ShotInterval]:
    """Build sorted contiguous ``ShotInterval`` items covering ``[0.0, duration_sec]``."""
    if not math.isfinite(duration_sec) or duration_sec < 0.0:
        raise ValueError(f"duration_sec must be finite and >= 0, got {duration_sec}")
    if duration_sec == 0.0:
        return []

    boundaries: list[float] = []
    for raw_ts in sorted(cut_timestamps):
        if not math.isfinite(raw_ts):
            continue
        if (
            raw_ts <= _MIN_SHOT_BOUNDARY_GAP_SEC
            or raw_ts >= duration_sec - _MIN_SHOT_BOUNDARY_GAP_SEC
        ):
            continue
        if boundaries and raw_ts - boundaries[-1] < _MIN_SHOT_BOUNDARY_GAP_SEC:
            continue
        boundaries.append(float(raw_ts))

    points = [0.0, *boundaries, float(duration_sec)]
    return [
        ShotInterval(shot_index=idx, start=points[idx], end=points[idx + 1])
        for idx in range(len(points) - 1)
    ]


def detect_shots(
    video_path: Path | str,
    *,
    scene_threshold: float = DEFAULT_SCENE_THRESHOLD,
    duration_sec: float | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> list[ShotInterval]:
    """Detect shot intervals in source-clip time via FFmpeg ``select='gt(scene,...)',showinfo``."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not math.isfinite(scene_threshold) or not 0.0 <= scene_threshold <= 1.0:
        raise ValueError(f"scene_threshold must be in [0.0, 1.0], got {scene_threshold}")

    resolved_duration = duration_sec
    if resolved_duration is None:
        _, _, resolved_duration = probe_video_metadata(path, ffprobe_bin=ffprobe_bin)

    binary = ffmpeg_bin or _resolve_binary("ffmpeg")
    cmd = [
        binary,
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(path),
        "-vf",
        f"setpts=PTS-STARTPTS,select='gt(scene,{scene_threshold:g})',showinfo",
        "-an",
        "-sn",
        "-dn",
        "-fps_mode",
        "vfr",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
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
        raise VisionProbeError(f"ffmpeg shot detection failed for {path}: {detail}")

    cut_times = parse_showinfo_pts_times(proc.stderr or "")
    return build_shot_intervals(cut_times, resolved_duration)


def ensure_face_landmarker_model(
    model_path: Path | None = None,
    *,
    url: str = FACE_LANDMARKER_MODEL_URL,
    timeout_sec: float = 60.0,
    client: httpx.Client | None = None,
) -> Path:
    """Ensure ``face_landmarker.task`` exists locally, downloading atomically if missing."""
    target = Path(model_path) if model_path is not None else DEFAULT_FACE_LANDMARKER_MODEL_PATH
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            total_bytes = 0

            def _download_with(http_client: httpx.Client) -> None:
                nonlocal total_bytes
                with http_client.stream("GET", url) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes():
                        if chunk:
                            tmp_file.write(chunk)
                            total_bytes += len(chunk)

            if client is not None:
                _download_with(client)
            else:
                with httpx.Client(follow_redirects=True, timeout=timeout_sec) as owned_client:
                    _download_with(owned_client)

            if total_bytes <= 0:
                raise VisionProbeError(f"Downloaded empty MediaPipe model from {url}")
            tmp_file.flush()

        os.replace(tmp_path, target)
        tmp_path = None
        return target
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, VisionProbeError):
            raise
        raise VisionProbeError(
            f"Failed to download MediaPipe Face Landmarker model to {target}: {exc}"
        ) from exc


def create_face_landmarker(
    model_path: Path | None = None,
    *,
    num_faces: int = DEFAULT_NUM_FACES,
    min_face_detection_confidence: float = 0.5,
    min_face_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> Any:
    """Create a MediaPipe ``FaceLandmarker`` loaded strictly from in-memory bytes."""
    if num_faces < 1:
        raise ValueError(f"num_faces must be >= 1, got {num_faces}")

    resolved_model = ensure_face_landmarker_model(model_path)
    model_bytes = resolved_model.read_bytes()
    if not model_bytes:
        raise VisionProbeError(f"MediaPipe model file is empty: {resolved_model}")

    # Load model bytes directly to avoid Windows C++ path issues with spaces/non-ASCII chars.
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
    base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=num_faces,
        min_face_detection_confidence=min_face_detection_confidence,
        min_face_presence_confidence=min_face_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
        output_face_blendshapes=True,
    )
    with _stable_windows_stderr_handle():
        return mp_vision.FaceLandmarker.create_from_options(options)


def compute_frame_motion(
    curr_frame: np.ndarray,
    prev_frame_i16: np.ndarray | None,
    *,
    noise_floor: int = DEFAULT_MOTION_NOISE_FLOOR,
) -> tuple[float, float, np.ndarray]:
    """Compute column-weighted motion X-centroid and normalized energy from RGB frame diff."""
    curr_i16 = curr_frame.astype(np.int16)
    if prev_frame_i16 is None or prev_frame_i16.shape != curr_i16.shape:
        return 0.5, 0.0, curr_i16

    diff = np.abs(curr_i16 - prev_frame_i16)
    total_elements = curr_i16.size
    if total_elements <= 0:
        return 0.5, 0.0, curr_i16

    motion_energy = _clamp01(float(diff.sum()) / float(total_elements * 255.0))
    if motion_energy <= 0.0:
        return 0.5, 0.0, curr_i16

    width = curr_i16.shape[1]
    if width <= 1:
        return 0.5, motion_energy, curr_i16

    if noise_floor > 0 and int(diff.max()) > noise_floor:
        col_source = np.maximum(diff - noise_floor, 0)
    else:
        col_source = diff

    col_energy = col_source.sum(axis=(0, 2), dtype=np.float64)
    total_col_energy = float(col_energy.sum())
    if total_col_energy <= 0.0:
        return 0.5, motion_energy, curr_i16

    col_centers = (np.arange(width, dtype=np.float64) + 0.5) / float(width)
    centroid_x = float(np.dot(col_energy, col_centers) / total_col_energy)
    return _clamp01(centroid_x), motion_energy, curr_i16


def _extract_jaw_open_score(blendshapes: Sequence[Any] | None) -> float:
    """Extract normalized ``jawOpen`` score from a face blendshape category sequence."""
    if not blendshapes:
        return 0.0
    for category in blendshapes:
        name = getattr(category, "category_name", None)
        if name == "jawOpen" or (isinstance(name, str) and name.lower() == "jawopen"):
            score = _parse_finite_float(getattr(category, "score", None))
            return _clamp01(score if score is not None else 0.0)
    return 0.0


def _extract_face_confidence(landmarks: Sequence[Any]) -> float:
    """Compute a normalized face confidence score from landmark presence/visibility."""
    scores: list[float] = []
    for lm in landmarks:
        for attr in ("presence", "visibility"):
            val = _parse_finite_float(getattr(lm, attr, None))
            if val is not None:
                scores.append(_clamp01(val))
                break
    if not scores:
        return 1.0
    return _clamp01(sum(scores) / len(scores))


def extract_faces_from_result(result: Any) -> list[DetectedFace]:
    """Convert a MediaPipe ``FaceLandmarkerResult`` into normalized ``DetectedFace`` items."""
    landmarks_batch = getattr(result, "face_landmarks", None) or []
    blendshapes_batch = getattr(result, "face_blendshapes", None) or []

    faces: list[DetectedFace] = []
    for idx, landmarks in enumerate(landmarks_batch):
        if not landmarks:
            continue
        xs: list[float] = []
        ys: list[float] = []
        for lm in landmarks:
            x_val = _parse_finite_float(getattr(lm, "x", None))
            y_val = _parse_finite_float(getattr(lm, "y", None))
            if x_val is not None and y_val is not None:
                xs.append(x_val)
                ys.append(y_val)
        if not xs or not ys:
            continue

        x_min = _clamp01(min(xs))
        x_max = _clamp01(max(xs))
        y_min = _clamp01(min(ys))
        y_max = _clamp01(max(ys))
        width = _clamp01(x_max - x_min)
        height = _clamp01(y_max - y_min)
        center_x = _clamp01((x_min + x_max) * 0.5)
        center_y = _clamp01((y_min + y_max) * 0.5)
        area = _clamp01(width * height)
        confidence = _extract_face_confidence(landmarks)
        blendshapes = blendshapes_batch[idx] if idx < len(blendshapes_batch) else None
        jaw_open = _extract_jaw_open_score(blendshapes)

        faces.append(
            DetectedFace(
                face_index=len(faces),
                x_min=x_min,
                y_min=y_min,
                width=width,
                height=height,
                center_x=center_x,
                center_y=center_y,
                area=area,
                confidence=confidence,
                jaw_open=jaw_open,
            )
        )
    return faces


def _read_exact_frame(stream: IO[bytes], frame_bytes: int) -> bytes:
    """Read up to ``frame_bytes`` bytes from a buffered stream without redundant copies."""
    chunks: list[bytes] = []
    remaining = frame_bytes
    while remaining > 0:
        piece = stream.read(remaining)
        if not piece:
            break
        chunks.append(piece)
        remaining -= len(piece)
    if not chunks:
        return b""
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _drain_stream_text(stream: IO[bytes] | None, out_chunks: list[str]) -> None:
    """Read UTF-8 text from ``stream`` until EOF into ``out_chunks``."""
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            out_chunks.append(chunk.decode("utf-8", errors="replace"))
    finally:
        stream.close()


def _build_vision_pipe_command(
    ffmpeg_bin: str,
    video_path: Path,
    *,
    pipe_width: int,
    pipe_height: int,
    sample_fps: float,
    scene_threshold: float,
) -> list[str]:
    """Build single-decode FFmpeg command outputting both shot logs and 320px rgb24 frames."""
    filter_complex = (
        f"[0:v]setpts=PTS-STARTPTS,split=2[vshot][vpipe];"
        f"[vshot]select='gt(scene,{scene_threshold:g})',showinfo,nullsink;"
        f"[vpipe]fps={sample_fps:g},scale={pipe_width}:{pipe_height}:flags=fast_bilinear[vout]"
    )
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(video_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]


def probe_video_vision(
    video_path: Path | str,
    *,
    tracking_config: TrackingConfig | None = None,
    settings: AppSettings | None = None,
    scene_threshold: float = DEFAULT_SCENE_THRESHOLD,
    num_faces: int = DEFAULT_NUM_FACES,
    model_path: Path | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> VisionProbeResult:
    """Probe shot boundaries and per-frame MediaPipe face observations in a single FFmpeg pass."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not math.isfinite(scene_threshold) or not 0.0 <= scene_threshold <= 1.0:
        raise ValueError(f"scene_threshold must be in [0.0, 1.0], got {scene_threshold}")

    cfg = tracking_config or (settings.tracking if settings is not None else TrackingConfig())
    pipe_width = cfg.pipe_width
    sample_fps = cfg.sample_fps

    source_width, source_height, duration_sec = probe_video_metadata(path, ffprobe_bin=ffprobe_bin)
    pipe_height = compute_scaled_height(source_width, source_height, pipe_width)
    frame_bytes = pipe_width * pipe_height * 3

    ffmpeg_exe = ffmpeg_bin or _resolve_binary("ffmpeg")
    cmd = _build_vision_pipe_command(
        ffmpeg_exe,
        path,
        pipe_width=pipe_width,
        pipe_height=pipe_height,
        sample_fps=sample_fps,
        scene_threshold=scene_threshold,
    )

    observations: list[FrameObservation] = []
    stderr_chunks: list[str] = []

    with create_face_landmarker(model_path, num_faces=num_faces) as landmarker:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Required executable not found: {ffmpeg_exe}") from exc

        stderr_thread = threading.Thread(
            target=_drain_stream_text,
            args=(proc.stderr, stderr_chunks),
            daemon=True,
        )
        stderr_thread.start()

        returncode = -1
        try:
            if proc.stdout is None:
                raise VisionProbeError("ffmpeg stdout pipe was not opened")

            frame_index = 0
            prev_ts_ms = -1
            prev_frame_i16: np.ndarray | None = None
            while True:
                raw_frame = _read_exact_frame(proc.stdout, frame_bytes)
                if not raw_frame or len(raw_frame) < frame_bytes:
                    break

                # Zero-copy uint8 view kept alive across MediaPipe detect_for_video.
                frame_view = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                    (pipe_height, pipe_width, 3)
                )
                motion_x, motion_energy, prev_frame_i16 = compute_frame_motion(
                    frame_view,
                    prev_frame_i16,
                )
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_view)

                timestamp_sec = round(frame_index / sample_fps, 6)
                timestamp_ms = max(prev_ts_ms + 1, int(round(timestamp_sec * 1000.0)))
                prev_ts_ms = timestamp_ms

                mp_result = landmarker.detect_for_video(mp_image, timestamp_ms)
                faces = extract_faces_from_result(mp_result)
                observations.append(
                    FrameObservation(
                        frame_index=frame_index,
                        timestamp=timestamp_sec,
                        faces=faces,
                        motion_x=motion_x,
                        motion_energy=motion_energy,
                    )
                )
                frame_index += 1
        except Exception:
            if proc.poll() is None:
                proc.kill()
            raise
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            returncode = proc.wait()
            stderr_thread.join(timeout=5.0)

    stderr_text = "".join(stderr_chunks)
    if returncode != 0:
        detail = stderr_text.strip() or f"exit status {returncode}"
        raise VisionProbeError(f"ffmpeg vision probe failed for {path}: {detail}")

    effective_duration = (
        duration_sec if duration_sec > 0.0 else round(len(observations) / sample_fps, 6)
    )
    cut_times = parse_showinfo_pts_times(stderr_text)
    shots = build_shot_intervals(cut_times, effective_duration)

    return VisionProbeResult(
        source_path=str(path),
        source_width=source_width,
        source_height=source_height,
        duration_sec=effective_duration,
        pipe_width=pipe_width,
        pipe_height=pipe_height,
        sample_fps=sample_fps,
        shots=shots,
        frames=observations,
    )


__all__ = [
    "DEFAULT_FACE_LANDMARKER_MODEL_PATH",
    "DEFAULT_MOTION_NOISE_FLOOR",
    "DEFAULT_NUM_FACES",
    "DEFAULT_PIPE_WIDTH",
    "DEFAULT_SAMPLE_FPS",
    "DEFAULT_SCENE_THRESHOLD",
    "DetectedFace",
    "FACE_LANDMARKER_MODEL_URL",
    "FrameObservation",
    "ShotBoundary",
    "ShotInterval",
    "VisionProbeError",
    "VisionProbeResult",
    "build_shot_intervals",
    "compute_frame_motion",
    "compute_scaled_height",
    "create_face_landmarker",
    "detect_shots",
    "ensure_face_landmarker_model",
    "extract_faces_from_result",
    "parse_showinfo_pts_times",
    "probe_video_metadata",
    "probe_video_vision",
]
