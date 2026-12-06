"""Audio-first media ingestion, lightweight signal extraction, and section download."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.config import PROJECT_ROOT, AppSettings, IngestConfig, load_settings
from src.contracts import HeatmapPeak, VocalPeak

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_LIGHTEST_AUDIO_FORMAT = "ba[abr<=64]/worstaudio"
_INCOMPLETE_SUFFIXES = {".part", ".ytdl"}


class IngestError(RuntimeError):
    """Raised when media probing, audio extraction, or section download fails."""


class IngestResult(BaseModel):
    """Immutable output of audio-first ingestion and lightweight signal extraction."""

    model_config = ConfigDict(frozen=True)

    source_id: str = ""
    source_url: str = ""
    source_path: str = ""
    audio_path: Path
    title: str = ""
    duration_sec: float = Field(default=0.0, ge=0.0)
    heatmap_peaks: list[HeatmapPeak] = Field(default_factory=list)
    vocal_peaks: list[VocalPeak] = Field(default_factory=list)


def is_remote_url(source: str) -> bool:
    """Return True when ``source`` is an HTTP/HTTPS URL with a network location."""
    parsed = urlparse(source.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _resolve_source(source: str) -> tuple[Literal["local", "url"], str]:
    """Classify ``source`` as an existing local file or remote URL, or fail loudly."""
    cleaned = source.strip()
    if not cleaned:
        raise ValueError("source must be a non-empty URL or file path.")
    local_candidate = Path(source)
    if local_candidate.is_file():
        return ("local", str(local_candidate.resolve()))
    if is_remote_url(cleaned):
        return ("url", cleaned)
    raise FileNotFoundError(f"Local media file not found: {source}")


def _resolve_binary(name: str) -> str:
    """Resolve an external executable from PATH or the active Python env Scripts dir."""
    found = shutil.which(name)
    if found:
        return found
    exe_dir = Path(sys.executable).resolve().parent
    for candidate_name in (f"{name}.exe", name):
        candidate = exe_dir / candidate_name
        if candidate.is_file():
            return str(candidate)
    return name


def _run_subprocess(cmd: list[str], *, text: bool = True) -> subprocess.CompletedProcess[Any]:
    """Execute a subprocess without shell interpolation and raise IngestError on failure."""
    try:
        return subprocess.run(cmd, capture_output=True, text=text, check=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required executable not found: {cmd[0]}") from exc
    except subprocess.CalledProcessError as exc:
        raw_err = exc.stderr
        if isinstance(raw_err, bytes):
            stderr_text = raw_err.decode("utf-8", errors="replace").strip()
        else:
            stderr_text = (raw_err or "").strip()
        detail = stderr_text or f"exit status {exc.returncode}"
        raise IngestError(f"{Path(cmd[0]).name} failed: {detail}") from exc


def _sanitize_stem(raw: str) -> str:
    """Sanitize a filename stem for cross-platform filesystem safety."""
    cleaned = _SAFE_STEM_RE.sub("_", raw).strip("._-")
    return cleaned[:80]


def _url_hash_stem(url: str) -> str:
    """Return a deterministic short stem derived from a URL."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


def _parse_finite_float(value: Any) -> float | None:
    """Convert ``value`` to a finite float, or return None if invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _require_non_empty_file(path: Path, label: str) -> Path:
    """Ensure ``path`` exists on disk and has non-zero size."""
    if not path.is_file() or path.stat().st_size == 0:
        raise IngestError(f"Expected non-empty {label} at {path}")
    return path


def parse_heatmap_peaks(
    raw_heatmap: Any,
    duration_sec: float | None = None,
) -> list[HeatmapPeak]:
    """Convert raw ``yt-dlp`` heatmap entries into sorted source-time ``HeatmapPeak`` items."""
    if not isinstance(raw_heatmap, list) or not raw_heatmap:
        return []

    peaks: list[HeatmapPeak] = []
    max_dur = duration_sec if duration_sec is not None and duration_sec > 0.0 else None

    for entry in raw_heatmap:
        if not isinstance(entry, Mapping):
            continue
        start_val = _parse_finite_float(entry.get("start_time"))
        end_val = _parse_finite_float(entry.get("end_time"))
        intensity_val = _parse_finite_float(entry.get("value"))
        if start_val is None or end_val is None or intensity_val is None:
            continue

        start = max(0.0, start_val)
        end = end_val
        if end < start:
            continue
        if max_dur is not None:
            if start >= max_dur:
                continue
            end = min(end, max_dur)

        intensity = min(1.0, max(0.0, intensity_val))
        peaks.append(HeatmapPeak(start=start, end=end, intensity=intensity))

    peaks.sort(key=lambda peak: (peak.start, peak.end))
    return peaks


def _build_ytdlp_cookie_args(ingest_cfg: IngestConfig | None) -> list[str]:
    """Return ``yt-dlp`` CLI flags for optional cookie file or browser cookie jar."""
    if ingest_cfg is None:
        return []

    args: list[str] = []
    cookies_file = (ingest_cfg.cookies_file or "").strip()
    if cookies_file:
        candidate = Path(cookies_file)
        if not candidate.is_absolute():
            repo_candidate = PROJECT_ROOT / candidate
            if repo_candidate.is_file():
                candidate = repo_candidate
        args.extend(["--cookies", str(candidate)])

    cookies_browser = (ingest_cfg.cookies_from_browser or "").strip()
    if cookies_browser:
        args.extend(["--cookies-from-browser", cookies_browser])
    return args


def fetch_youtube_metadata(
    url: str,
    *,
    ingest_cfg: IngestConfig | None = None,
    settings: AppSettings | None = None,
) -> dict[str, Any]:
    """Fetch video metadata JSON via ``yt-dlp --dump-json --no-download --no-playlist``."""
    effective_ingest = ingest_cfg if ingest_cfg is not None else (
        settings.ingest if settings is not None else None
    )
    cmd = [
        _resolve_binary("yt-dlp"),
        "--dump-json",
        "--no-download",
        "--no-playlist",
        *_build_ytdlp_cookie_args(effective_ingest),
        url,
    ]
    proc = _run_subprocess(cmd, text=True)
    raw_stdout = (proc.stdout or "").strip()
    if not raw_stdout:
        raise IngestError(f"yt-dlp returned empty metadata JSON for {url}")

    payload: Any = None
    try:
        payload = json.loads(raw_stdout)
    except json.JSONDecodeError:
        for line in reversed(raw_stdout.splitlines()):
            candidate = line.strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                try:
                    payload = json.loads(candidate)
                    break
                except json.JSONDecodeError:
                    continue

    if not isinstance(payload, dict):
        raise IngestError(f"yt-dlp returned invalid metadata JSON for {url}")
    return payload


def probe_media_metadata(media_path: Path) -> tuple[str, float]:
    """Extract ``(title, duration_sec)`` from a local media file via ``ffprobe``."""
    cmd = [
        _resolve_binary("ffprobe"),
        "-v",
        "error",
        "-show_entries",
        "format=duration:format_tags:stream=duration",
        "-of",
        "json",
        str(media_path),
    ]
    proc = _run_subprocess(cmd, text=True)
    try:
        data = json.loads((proc.stdout or "").strip() or "{}")
    except json.JSONDecodeError as exc:
        raise IngestError(f"ffprobe returned invalid JSON for {media_path}") from exc

    fmt = data.get("format") if isinstance(data, dict) else None
    fmt_dict = fmt if isinstance(fmt, dict) else {}

    title = media_path.stem
    tags = fmt_dict.get("tags")
    if isinstance(tags, dict):
        for key, val in tags.items():
            if str(key).lower() == "title" and isinstance(val, str) and val.strip():
                title = val.strip()
                break

    duration = _parse_finite_float(fmt_dict.get("duration"))
    if duration is None or duration <= 0.0:
        streams = data.get("streams") if isinstance(data, dict) else None
        if isinstance(streams, list):
            stream_durs = [
                d
                for stream in streams
                if isinstance(stream, dict)
                for d in [_parse_finite_float(stream.get("duration"))]
                if d is not None and d > 0.0
            ]
            duration = max(stream_durs) if stream_durs else 0.0
        else:
            duration = 0.0

    return title, max(0.0, duration)


def transcode_to_whisper_mp3(
    input_path: Path,
    output_path: Path,
    ingest_cfg: IngestConfig,
) -> Path:
    """Transcode audio/video input to 16kHz mono 32kbps MP3 using FFmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _resolve_binary("ffmpeg"),
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ar",
        str(ingest_cfg.audio_sample_rate),
        "-ac",
        str(ingest_cfg.audio_channels),
        "-b:a",
        ingest_cfg.audio_bitrate,
        str(output_path),
    ]
    _run_subprocess(cmd, text=True)
    return _require_non_empty_file(output_path, "transcoded MP3 audio")


def _window_rms_samples(
    samples: np.ndarray,
    sample_rate: int,
    window_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute window start/end seconds and RMS amplitudes over a 1D float32 array."""
    window_samples = max(1, int(round(window_sec * sample_rate)))
    total_samples = int(samples.size)

    if total_samples <= window_samples:
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        return (
            np.array([0.0], dtype=np.float64),
            np.array([total_samples / sample_rate], dtype=np.float64),
            np.array([rms], dtype=np.float64),
        )

    n_full = total_samples // window_samples
    rem = total_samples % window_samples
    blocks = samples[: n_full * window_samples].reshape(n_full, window_samples)
    rms_vals = np.sqrt(np.mean(np.square(blocks, dtype=np.float64), axis=1))

    win_dur = window_samples / sample_rate
    starts = np.arange(n_full, dtype=np.float64) * win_dur
    ends = starts + win_dur

    # Ignore tiny trailing encoder-padding slivers while keeping real audio tails.
    if rem >= max(1, window_samples // 5):
        tail_rms = float(
            np.sqrt(np.mean(np.square(samples[n_full * window_samples :], dtype=np.float64)))
        )
        starts = np.append(starts, n_full * win_dur)
        ends = np.append(ends, total_samples / sample_rate)
        rms_vals = np.append(rms_vals, tail_rms)

    return starts, ends, rms_vals


def extract_vocal_peaks(
    audio_path: Path,
    sample_rate: int = 16000,
    window_sec: float = 0.5,
    min_energy: float = 0.35,
    silence_db: float = -50.0,
    duration_sec: float | None = None,
) -> list[VocalPeak]:
    """Compute vocal RMS peaks in source-clip time from an FFmpeg raw f32le PCM pipe."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if window_sec <= 0:
        raise ValueError(f"window_sec must be > 0, got {window_sec}")
    if not 0.0 <= min_energy <= 1.0:
        raise ValueError(f"min_energy must be in [0.0, 1.0], got {min_energy}")

    cmd = [
        _resolve_binary("ffmpeg"),
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = _run_subprocess(cmd, text=False)
    pcm_bytes: bytes = proc.stdout or b""
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 4)
    if usable_len == 0:
        return []

    samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.float32)
    if samples.size == 0:
        return []
    if not np.all(np.isfinite(samples)):
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)

    starts, ends, rms_vals = _window_rms_samples(samples, sample_rate, window_sec)
    max_rms = float(np.max(rms_vals))
    max_rms_db = 20.0 * math.log10(max(max_rms, 1e-12))
    if max_rms <= 1e-7 or max_rms_db <= silence_db:
        return []

    rms_db_vals = 20.0 * np.log10(np.maximum(rms_vals, 1e-12))
    energy_vals = np.clip(rms_vals / max_rms, 0.0, 1.0)
    active = (energy_vals >= min_energy) & (rms_db_vals > silence_db)

    max_dur = duration_sec if duration_sec is not None and duration_sec > 0.0 else None
    peaks: list[VocalPeak] = []
    idx = 0
    total_windows = int(active.size)

    while idx < total_windows:
        if not active[idx]:
            idx += 1
            continue
        run_start = idx
        while idx + 1 < total_windows and active[idx + 1]:
            idx += 1
        run_end = idx

        seg_start = float(starts[run_start])
        seg_end = float(ends[run_end])
        if max_dur is not None:
            if seg_start >= max_dur:
                idx += 1
                continue
            seg_end = min(seg_end, max_dur)
        if seg_end < seg_start:
            idx += 1
            continue

        peak_rms = float(np.max(rms_vals[run_start : run_end + 1]))
        peak_energy = min(1.0, max(0.0, peak_rms / max_rms))
        peak_db = 20.0 * math.log10(max(peak_rms, 1e-12))
        peaks.append(
            VocalPeak(
                start=seg_start,
                end=seg_end,
                energy=peak_energy,
                rms_db=peak_db,
            )
        )
        idx += 1

    return peaks


def _download_lightest_audio(
    url: str,
    work_dir: Path,
    stem: str,
    *,
    ingest_cfg: IngestConfig | None = None,
) -> Path:
    """Download the lightest audio-only stream with ``yt-dlp`` into ``work_dir``."""
    raw_prefix = f"{stem}_raw."
    for stale in work_dir.glob(f"{raw_prefix}*"):
        if stale.is_file():
            stale.unlink(missing_ok=True)

    raw_template = work_dir / f"{stem}_raw.%(ext)s"
    cmd = [
        _resolve_binary("yt-dlp"),
        "--no-playlist",
        *_build_ytdlp_cookie_args(ingest_cfg),
        "-f",
        _LIGHTEST_AUDIO_FORMAT,
        "-o",
        str(raw_template),
        url,
    ]
    _run_subprocess(cmd, text=True)

    candidates = [
        p
        for p in sorted(work_dir.glob(f"{raw_prefix}*"))
        if p.is_file() and p.suffix.lower() not in _INCOMPLETE_SUFFIXES and p.stat().st_size > 0
    ]
    if not candidates:
        raise IngestError(f"yt-dlp did not produce an audio file for {url}")
    return candidates[0]


def fetch_audio_and_signals(
    source: str,
    work_dir: Path,
    settings: AppSettings | None = None,
) -> IngestResult:
    """Ingest 16kHz mono 32kbps MP3 audio and extract heatmap/vocal signals in source-clip time."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = settings if settings is not None else load_settings()

    kind, resolved = _resolve_source(source)

    if kind == "local":
        local_path = Path(resolved)
        title, duration_sec = probe_media_metadata(local_path)
        stem = _sanitize_stem(local_path.stem) or "audio"
        audio_path = work_dir / f"{stem}_16k.{cfg.ingest.audio_format}"
        if audio_path.resolve() == local_path:
            audio_path = work_dir / f"{stem}_ingest_16k.{cfg.ingest.audio_format}"

        transcode_to_whisper_mp3(local_path, audio_path, cfg.ingest)
        if duration_sec <= 0.0:
            _, duration_sec = probe_media_metadata(audio_path)

        vocal_peaks = extract_vocal_peaks(
            audio_path,
            sample_rate=cfg.ingest.audio_sample_rate,
            duration_sec=duration_sec if duration_sec > 0.0 else None,
        )
        return IngestResult(
            source_id=local_path.stem,
            source_url="",
            source_path=str(local_path),
            audio_path=audio_path,
            title=title,
            duration_sec=duration_sec,
            heatmap_peaks=[],
            vocal_peaks=vocal_peaks,
        )

    meta = fetch_youtube_metadata(resolved, ingest_cfg=cfg.ingest)
    raw_id = str(meta.get("id") or "").strip()
    stem = _sanitize_stem(raw_id) or _url_hash_stem(resolved)
    title = str(meta.get("title") or meta.get("fulltitle") or stem)
    duration_sec = _parse_finite_float(meta.get("duration")) or 0.0
    duration_sec = max(0.0, duration_sec)

    audio_path = work_dir / f"{stem}.{cfg.ingest.audio_format}"
    raw_audio_path: Path | None = None
    try:
        raw_audio_path = _download_lightest_audio(
            resolved, work_dir, stem, ingest_cfg=cfg.ingest
        )
        transcode_to_whisper_mp3(raw_audio_path, audio_path, cfg.ingest)
    finally:
        if raw_audio_path is not None and raw_audio_path != audio_path:
            raw_audio_path.unlink(missing_ok=True)

    if duration_sec <= 0.0:
        _, duration_sec = probe_media_metadata(audio_path)

    dur_bound = duration_sec if duration_sec > 0.0 else None
    heatmap_peaks = parse_heatmap_peaks(meta.get("heatmap"), duration_sec=dur_bound)
    vocal_peaks = extract_vocal_peaks(
        audio_path,
        sample_rate=cfg.ingest.audio_sample_rate,
        duration_sec=dur_bound,
    )
    return IngestResult(
        source_id=raw_id or stem,
        source_url=resolved,
        source_path="",
        audio_path=audio_path,
        title=title,
        duration_sec=duration_sec,
        heatmap_peaks=heatmap_peaks,
        vocal_peaks=vocal_peaks,
    )


def download_clip_section(
    url: str,
    start_sec: float,
    end_sec: float,
    out_path: Path,
    pad_sec: float = 3.0,
    settings: AppSettings | None = None,
) -> Path:
    """Download or stream-copy only the padded ``[start_sec, end_sec]`` section to ``out_path``."""
    if not math.isfinite(start_sec) or start_sec < 0.0:
        raise ValueError(f"start_sec must be finite and >= 0, got {start_sec}")
    if not math.isfinite(end_sec) or end_sec <= start_sec:
        raise ValueError(f"end_sec ({end_sec}) must be finite and > start_sec ({start_sec})")
    if not math.isfinite(pad_sec) or pad_sec < 0.0:
        raise ValueError(f"pad_sec must be finite and >= 0, got {pad_sec}")

    kind, resolved = _resolve_source(url)
    padded_start = max(0.0, start_sec - pad_sec)
    padded_end = end_sec + pad_sec
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cfg = settings if settings is not None else load_settings()

    if kind == "local":
        source_file = Path(resolved)
        if target.resolve() == source_file:
            raise ValueError("out_path must differ from source media path.")
        cmd = [
            _resolve_binary("ffmpeg"),
            "-y",
            "-v",
            "error",
            "-ss",
            f"{padded_start:.3f}",
            "-to",
            f"{padded_end:.3f}",
            "-i",
            str(source_file),
            "-c",
            "copy",
            str(target),
        ]
        _run_subprocess(cmd, text=True)
        return _require_non_empty_file(target, "trimmed clip section")

    section_spec = f"*{padded_start:.3f}-{padded_end:.3f}"
    cmd = [
        _resolve_binary("yt-dlp"),
        "--no-playlist",
        *_build_ytdlp_cookie_args(cfg.ingest),
        "-f",
        cfg.ingest.section_video_format,
        "--download-sections",
        section_spec,
        "--merge-output-format",
        "mp4",
        "--force-overwrites",
        "-o",
        str(target),
        resolved,
    ]
    _run_subprocess(cmd, text=True)
    return _require_non_empty_file(target, "downloaded clip section")


__all__ = [
    "IngestError",
    "IngestResult",
    "download_clip_section",
    "extract_vocal_peaks",
    "fetch_audio_and_signals",
    "fetch_youtube_metadata",
    "is_remote_url",
    "parse_heatmap_peaks",
    "probe_media_metadata",
    "transcode_to_whisper_mp3",
]
