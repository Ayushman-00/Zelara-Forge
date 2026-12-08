"""Viral cover frame scorer and FFmpeg JPEG extractor with optional hook banner burn-in.

Samples low-resolution 320px RGB24 frames through FFmpeg (zero full-res Python
decoding), scores each frame by MediaPipe face expressiveness (``jawOpen`` +
bounding-box prominence) combined with pure-NumPy Laplacian sharpness variance,
and extracts the winning frame via FFmpeg as a crisp ``.jpg`` compatible with
FFmpeg 6.1 (Ubuntu) and FFmpeg 8.1 (Windows).
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import textwrap
import threading
from collections.abc import Sequence
from pathlib import Path

import mediapipe as mp
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.ass_builder import resolve_font_config
from src.contracts import BrandKit
from src.ffmpeg_utils import (
    escape_ffmpeg_filter_path,
    resolve_ffmpeg_binary,
    resolve_ffprobe_binary,
)
from src.vision_probe import (
    DEFAULT_NUM_FACES,
    DEFAULT_PIPE_WIDTH,
    DetectedFace,
    _drain_stream_text,
    _read_exact_frame,
    compute_scaled_height,
    create_face_landmarker,
    extract_faces_from_result,
    probe_video_metadata,
)

DEFAULT_COVER_SAMPLE_FPS = 1.5
DEFAULT_COVER_MAX_SAMPLES = 24
_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)
_DEVANAGARI_FONT_FILES = (
    "NotoSansDevanagari-Bold.ttf",
    "NotoSansDevanagari-Regular.ttf",
    "nirmalab.ttf",
    "nirmala.ttf",
    "mangalb.ttf",
    "mangal.ttf",
    "Lohit-Devanagari.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans.ttf",
)


class CoverExtractionError(RuntimeError):
    """Raised when cover frame sampling, scoring, or FFmpeg JPEG extraction fails."""


class _FrozenCoverModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class FrameCandidateScore(_FrozenCoverModel):
    """Telemetry and composite score for one sampled candidate cover frame."""

    frame_index: int = Field(ge=0)
    timestamp: float = Field(ge=0.0)
    face_score: float = Field(default=0.0, ge=0.0, le=1.0)
    laplacian_var: float = Field(default=0.0, ge=0.0)
    contrast_std: float = Field(default=0.0, ge=0.0)
    has_face: bool = False
    combined_score: float = Field(default=0.0, ge=0.0, le=1.0)


class CoverExtractionResult(_FrozenCoverModel):
    """Extracted viral cover JPEG path, timestamp, dimensions, and candidate scores."""

    output_path: str
    timestamp: float = Field(ge=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    file_size_bytes: int = Field(gt=0)
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    has_face: bool = False
    hook_text_applied: str | None = None
    candidates: list[FrameCandidateScore] = Field(default_factory=list)


def compute_frame_sharpness(rgb_frame: np.ndarray) -> tuple[float, float]:
    """Compute ``(laplacian_variance, contrast_std)`` using pure NumPy."""
    arr = np.asarray(rgb_frame)
    if arr.ndim < 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return 0.0, 0.0

    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = np.tensordot(arr[..., :3].astype(np.float64), _LUMA_WEIGHTS, axes=([2], [0]))
    else:
        gray = arr.astype(np.float64)

    contrast_std = float(np.std(gray))
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0, max(0.0, contrast_std)

    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    laplacian_var = float(np.var(laplacian))
    return max(0.0, laplacian_var), max(0.0, contrast_std)


def compute_face_expressiveness(faces: Sequence[DetectedFace]) -> float:
    """Compute normalized ``[0.0, 1.0]`` face expressiveness from ``jawOpen`` & bbox area."""
    if not faces:
        return 0.0

    best = 0.0
    for face in faces:
        size_score = min(1.0, face.area / 0.12)
        expr = (0.58 * face.jaw_open + 0.42 * size_score) * face.confidence
        if expr > best:
            best = expr
    return max(0.0, min(1.0, best))


def score_frame_candidates(
    raw_samples: Sequence[tuple[int, float, float, float, float, bool]],
) -> tuple[int, list[FrameCandidateScore]]:
    """Score sampled ``(frame_idx, ts, face_score, lap_var, contrast_std, has_face)`` items.

    Returns ``(best_list_index, scored_candidates)``. Falls back to sharpest
    high-contrast frame automatically when zero faces are detected across samples.
    """
    if not raw_samples:
        raise CoverExtractionError("No candidate frames available to score.")

    any_faces = any(item[5] for item in raw_samples)
    max_lap = max((item[3] for item in raw_samples), default=0.0)
    max_contrast = max((item[4] for item in raw_samples), default=0.0)

    scored: list[FrameCandidateScore] = []
    best_idx = 0
    best_key = (-1.0, -1.0, 0)

    for pos, (frame_idx, ts, face_score, lap_var, contrast_std, has_face) in enumerate(
        raw_samples
    ):
        norm_lap = (lap_var / max_lap) if max_lap > 0.0 else 0.0
        norm_contrast = (contrast_std / max_contrast) if max_contrast > 0.0 else 0.0
        if any_faces:
            face_presence = 1.0 if has_face else 0.0
            combined = (
                0.20 * face_presence
                + 0.35 * face_score
                + 0.35 * norm_lap
                + 0.10 * norm_contrast
            )
        else:
            combined = 0.75 * norm_lap + 0.25 * norm_contrast

        combined_clamped = max(0.0, min(1.0, float(combined)))
        scored.append(
            FrameCandidateScore(
                frame_index=frame_idx,
                timestamp=ts,
                face_score=max(0.0, min(1.0, float(face_score))),
                laplacian_var=max(0.0, float(lap_var)),
                contrast_std=max(0.0, float(contrast_std)),
                has_face=has_face,
                combined_score=combined_clamped,
            )
        )
        rank_key = (round(combined_clamped, 9), round(norm_lap, 9), -frame_idx)
        if rank_key > best_key:
            best_key = rank_key
            best_idx = pos

    return best_idx, scored


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def _find_devanagari_font_file() -> Path | None:
    search_dirs: list[Path] = []
    if os.name == "nt":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        search_dirs.append(windir / "Fonts")
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            search_dirs.append(Path(local_app_data) / "Microsoft" / "Windows" / "Fonts")
    else:
        search_dirs.extend(
            [
                Path("/usr/share/fonts"),
                Path("/usr/local/share/fonts"),
                Path.home() / ".local" / "share" / "fonts",
            ]
        )

    index: dict[str, Path] = {}
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        try:
            for item in directory.rglob("*"):
                if item.is_file() and item.suffix.lower() in {".ttf", ".otf"}:
                    index.setdefault(item.name.lower(), item)
        except OSError:
            continue

    for candidate in _DEVANAGARI_FONT_FILES:
        match = index.get(candidate.lower())
        if match is not None and match.is_file():
            return match
    return None


def _escape_drawtext_font_name(name: str) -> str:
    return name.replace("\\", "\\\\").replace(":", r"\:").replace("'", r"'\\\''")


def _resolve_cover_font_option(hook_text: str, brand_kit: BrandKit | None) -> str:
    if _has_devanagari(hook_text):
        deva_font = _find_devanagari_font_file()
        if deva_font is not None:
            return f"fontfile={escape_ffmpeg_filter_path(deva_font)}:"

    font_cfg = resolve_font_config(brand_kit or BrandKit())
    if font_cfg.font_file is not None and Path(font_cfg.font_file).is_file():
        return f"fontfile={escape_ffmpeg_filter_path(font_cfg.font_file)}:"
    if font_cfg.resolved_font:
        return f"font='{_escape_drawtext_font_name(font_cfg.resolved_font)}':"
    return ""


def _sample_and_score_frames(
    video_path: Path,
    *,
    source_width: int,
    source_height: int,
    duration_sec: float,
    start_sec: float | None,
    end_sec: float | None,
    sample_fps: float,
    max_samples: int,
    pipe_width: int,
    model_path: Path | None,
    ffmpeg_exe: str,
) -> tuple[int, list[FrameCandidateScore]]:
    win_start = max(0.0, float(start_sec)) if start_sec is not None else 0.0
    win_end = float(end_sec) if end_sec is not None else duration_sec
    if duration_sec > 0.0:
        win_end = min(win_end, duration_sec)
    win_dur = max(0.0, win_end - win_start)

    if win_dur > 0.0:
        min_fps_for_short = 2.0 / max(win_dur, 0.2)
        eff_fps = max(sample_fps, min_fps_for_short if win_dur < 1.5 else sample_fps)
        eff_fps = min(eff_fps, max(0.5, max_samples / max(win_dur, 0.2)))
    else:
        eff_fps = sample_fps

    pipe_height = compute_scaled_height(source_width, source_height, pipe_width)
    frame_bytes = pipe_width * pipe_height * 3

    cmd = [ffmpeg_exe, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if win_start > 0.0:
        cmd.extend(["-ss", f"{win_start:.3f}"])
    if win_dur > 0.0:
        cmd.extend(["-t", f"{win_dur:.3f}"])
    cmd.extend(
        [
            "-i",
            str(video_path),
            "-vf",
            f"fps={eff_fps:g},scale={pipe_width}:{pipe_height}:flags=fast_bilinear",
            "-frames:v",
            str(max_samples),
            "-an",
            "-sn",
            "-dn",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )

    raw_samples: list[tuple[int, float, float, float, float, bool]] = []
    stderr_chunks: list[str] = []

    with create_face_landmarker(model_path, num_faces=DEFAULT_NUM_FACES) as landmarker:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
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
                raise CoverExtractionError("ffmpeg stdout pipe was not opened")

            frame_index = 0
            prev_ts_ms = -1
            while True:
                raw_frame = _read_exact_frame(proc.stdout, frame_bytes)
                if not raw_frame or len(raw_frame) < frame_bytes:
                    break

                frame_view = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                    (pipe_height, pipe_width, 3)
                )
                lap_var, contrast_std = compute_frame_sharpness(frame_view)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_view)

                rel_sec = frame_index / eff_fps
                timestamp_sec = round(win_start + rel_sec, 6)
                timestamp_ms = max(prev_ts_ms + 1, int(round(rel_sec * 1000.0)))
                prev_ts_ms = timestamp_ms

                mp_result = landmarker.detect_for_video(mp_image, timestamp_ms)
                faces = extract_faces_from_result(mp_result)
                face_score = compute_face_expressiveness(faces)
                raw_samples.append(
                    (
                        frame_index,
                        timestamp_sec,
                        face_score,
                        lap_var,
                        contrast_std,
                        bool(faces),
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

    if returncode != 0:
        detail = "".join(stderr_chunks).strip() or f"exit status {returncode}"
        raise CoverExtractionError(f"ffmpeg cover sampling failed for {video_path}: {detail}")

    if not raw_samples:
        raw_samples = [(0, win_start, 0.0, 0.0, 0.0, False)]

    return score_frame_candidates(raw_samples)


def extract_cover_frame(
    video_path: Path | str,
    output_path: Path | str | None = None,
    *,
    hook_text: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    sample_fps: float = DEFAULT_COVER_SAMPLE_FPS,
    max_samples: int = DEFAULT_COVER_MAX_SAMPLES,
    pipe_width: int = DEFAULT_PIPE_WIDTH,
    model_path: Path | None = None,
    brand_kit: BrandKit | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> CoverExtractionResult:
    """Score sampled frames and extract the top viral cover frame as a crisp ``.jpg``."""
    src_path = Path(video_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Video file not found: {src_path}")
    if not math.isfinite(sample_fps) or sample_fps <= 0.0:
        raise ValueError(f"sample_fps must be finite and > 0, got {sample_fps}")
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}")
    if pipe_width < 16:
        raise ValueError(f"pipe_width must be >= 16, got {pipe_width}")

    ffmpeg_exe = resolve_ffmpeg_binary(explicit=ffmpeg_bin)
    ffprobe_exe = resolve_ffprobe_binary(explicit=ffprobe_bin)

    src_width, src_height, duration_sec = probe_video_metadata(src_path, ffprobe_bin=ffprobe_exe)
    best_idx, scored = _sample_and_score_frames(
        src_path,
        source_width=src_width,
        source_height=src_height,
        duration_sec=duration_sec,
        start_sec=start_sec,
        end_sec=end_sec,
        sample_fps=sample_fps,
        max_samples=max_samples,
        pipe_width=pipe_width,
        model_path=model_path,
        ffmpeg_exe=ffmpeg_exe,
    )
    best_candidate = scored[best_idx]

    out_path = (
        Path(output_path)
        if output_path is not None
        else src_path.with_suffix(".cover.jpg")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seek_ts = max(0.0, best_candidate.timestamp)
    if duration_sec > 0.05:
        seek_ts = min(seek_ts, duration_sec - 0.05)

    cleaned_hook = " ".join(str(hook_text or "").split())
    tmp_hook_path: Path | None = None
    try:
        cmd = [
            ffmpeg_exe,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{seek_ts:.3f}",
            "-i",
            str(src_path),
        ]

        if cleaned_hook:
            wrapped = textwrap.wrap(cleaned_hook, width=22)[:3] or [cleaned_hook]
            longest_line = max(len(line) for line in wrapped)
            base_font = int(round(src_width * 0.056))
            if longest_line > 18:
                base_font = int(round(base_font * (18.0 / longest_line)))
            font_size = max(24, min(68, base_font))

            fd, tmp_name = tempfile.mkstemp(
                prefix=".cover_hook_",
                suffix=".txt",
                dir=out_path.parent,
            )
            tmp_hook_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join(wrapped))

            font_opt = _resolve_cover_font_option(cleaned_hook, brand_kit)
            vf = (
                f"setsar=1,drawtext={font_opt}"
                f"textfile={escape_ffmpeg_filter_path(tmp_hook_path)}:"
                f"expansion=none:fontsize={font_size}:fontcolor=white:"
                f"borderw=3:bordercolor=black:box=1:boxcolor=black@0.78:"
                f"boxborderw=20:line_spacing=10:x=(w-tw)/2:y=h*0.10"
            )
            cmd.extend(["-vf", vf])

        cmd.extend(["-frames:v", "1", "-q:v", "2", str(out_path)])
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit status {proc.returncode}"
            raise CoverExtractionError(f"ffmpeg cover frame extract failed: {detail}")
    finally:
        if tmp_hook_path is not None:
            tmp_hook_path.unlink(missing_ok=True)

    if not out_path.is_file() or out_path.stat().st_size <= 0:
        raise CoverExtractionError(f"FFmpeg did not produce a valid cover JPEG at {out_path}")

    out_w, out_h, _ = probe_video_metadata(out_path, ffprobe_bin=ffprobe_exe)
    return CoverExtractionResult(
        output_path=str(out_path),
        timestamp=best_candidate.timestamp,
        width=out_w,
        height=out_h,
        file_size_bytes=out_path.stat().st_size,
        score=best_candidate.combined_score,
        has_face=best_candidate.has_face,
        hook_text_applied=cleaned_hook or None,
        candidates=scored,
    )


__all__ = [
    "CoverExtractionError",
    "CoverExtractionResult",
    "DEFAULT_COVER_MAX_SAMPLES",
    "DEFAULT_COVER_SAMPLE_FPS",
    "FrameCandidateScore",
    "compute_face_expressiveness",
    "compute_frame_sharpness",
    "extract_cover_frame",
    "score_frame_candidates",
]
