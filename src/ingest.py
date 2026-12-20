"""Audio-first media ingestion, lightweight signal extraction, and section download."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, Literal
from urllib.parse import urlparse

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import PROJECT_ROOT, AppSettings, IngestConfig, load_settings
from src.contracts import HeatmapPeak, SourceAudioKind, VocalPeak

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_LIGHTEST_AUDIO_FORMAT = "ba[abr<=64]/worstaudio"
_VISUAL_PROXY_FORMAT = "worstvideo[height<=360]/bestvideo[height<=360]/worst[height<=360]"
_INCOMPLETE_SUFFIXES = {".part", ".ytdl"}
AUDIO_CLASSIFICATION_SAMPLE_RATE = 4000
DEFAULT_RMS_BUCKET_SEC = 0.5
DEFAULT_SILENCE_RMS_THRESHOLD = 0.003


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
    analysis_start_sec: float = Field(default=0.0, ge=0.0)
    analysis_end_sec: float | None = Field(default=None, ge=0.0)
    analyzed_duration_sec: float | None = Field(default=None, ge=0.0)
    heatmap_peaks: list[HeatmapPeak] = Field(default_factory=list)
    vocal_peaks: list[VocalPeak] = Field(default_factory=list)
    has_audio: bool = True
    source_audio_kind: SourceAudioKind = "speech"
    rms_buckets: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_analysis_window(self) -> IngestResult:
        if self.analysis_end_sec is not None and self.analysis_end_sec < self.analysis_start_sec:
            raise ValueError(
                f"analysis_end_sec ({self.analysis_end_sec}) must be >= "
                f"analysis_start_sec ({self.analysis_start_sec})"
            )
        return self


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


def compute_section_cache_key(source: str, start_sec: float, end_sec: float) -> str:
    """Return a deterministic SHA-256 key for ``(source, round(start, 2), round(end, 2))``."""
    cleaned_source = source.strip()
    if not cleaned_source:
        raise ValueError("source must be non-empty when computing section cache key.")
    start_val = float(start_sec)
    end_val = float(end_sec)
    if not math.isfinite(start_val) or start_val < 0.0:
        raise ValueError(f"start_sec must be finite and >= 0, got {start_sec!r}")
    if not math.isfinite(end_val) or end_val < start_val:
        raise ValueError(f"end_sec ({end_sec!r}) must be finite and >= start_sec ({start_sec!r})")
    payload = f"{cleaned_source}|{round(start_val, 2):.2f}|{round(end_val, 2):.2f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _drain_stream_chunks(stream: IO[bytes] | None, out: list[bytes]) -> None:
    """Drain bytes from a subprocess pipe until EOF and always close the stream."""
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            out.append(chunk)
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _read_exact_into(stream: IO[bytes], buf: bytearray) -> int:
    """Fill ``buf`` from ``stream`` using ``readinto`` when possible; return bytes read."""
    view = memoryview(buf)
    total = 0
    size = len(buf)
    while total < size:
        readinto = getattr(stream, "readinto", None)
        if callable(readinto):
            n = readinto(view[total:])
            if not n:
                break
            total += int(n)
        else:
            piece = stream.read(size - total)
            if not piece:
                break
            n = len(piece)
            view[total : total + n] = piece
            total += n
    return total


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


def probe_has_audio_stream(media_path: Path) -> bool:
    """Return True when ``media_path`` contains at least one audio stream via ``ffprobe``."""
    path = Path(media_path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")
    cmd = [
        _resolve_binary("ffprobe"),
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "json",
        str(path),
    ]
    proc = _run_subprocess(cmd, text=True)
    try:
        data = json.loads((proc.stdout or "").strip() or "{}")
    except json.JSONDecodeError as exc:
        raise IngestError(f"ffprobe returned invalid JSON for {path}") from exc
    streams = data.get("streams") if isinstance(data, dict) else None
    return isinstance(streams, list) and len(streams) > 0


def _synthesize_silent_mp3(
    output_path: Path,
    ingest_cfg: IngestConfig,
    duration_sec: float,
) -> Path:
    """Generate a valid silent 16kHz mono 32kbps MP3 via FFmpeg ``anullsrc``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bounded_dur = max(1.0, float(duration_sec) if math.isfinite(duration_sec) else 1.0)
    channel_layout = "mono" if ingest_cfg.audio_channels == 1 else "stereo"
    cmd = [
        _resolve_binary("ffmpeg"),
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={ingest_cfg.audio_sample_rate}:cl={channel_layout}:d={bounded_dur:.3f}",
        "-ar",
        str(ingest_cfg.audio_sample_rate),
        "-ac",
        str(ingest_cfg.audio_channels),
        "-b:a",
        ingest_cfg.audio_bitrate,
        str(output_path),
    ]
    _run_subprocess(cmd, text=True)
    return _require_non_empty_file(output_path, "silent MP3 audio")


def transcode_to_whisper_mp3(
    input_path: Path,
    output_path: Path,
    ingest_cfg: IngestConfig,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> Path:
    """Transcode audio/video input (or optional ``[start_sec, end_sec]``) to 16kHz mono MP3."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trim_args: list[str] = []
    if start_sec is not None and (start_sec > 0.0 or end_sec is not None):
        trim_args.extend(["-ss", f"{float(start_sec):.3f}"])
    if end_sec is not None:
        trim_args.extend(["-to", f"{float(end_sec):.3f}"])

    cmd = [
        _resolve_binary("ffmpeg"),
        "-y",
        "-v",
        "error",
        *trim_args,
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


def extract_rms_buckets(
    audio_path: Path,
    *,
    sample_rate: int = AUDIO_CLASSIFICATION_SAMPLE_RATE,
    bucket_sec: float = DEFAULT_RMS_BUCKET_SEC,
    duration_sec: float | None = None,
    ffmpeg_bin: str | None = None,
) -> list[float]:
    """Stream 4 kHz mono f32le PCM via FFmpeg pipe and return per-bucket RMS energies."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if bucket_sec <= 0.0:
        raise ValueError(f"bucket_sec must be > 0, got {bucket_sec}")

    bucket_samples = max(1, int(round(bucket_sec * sample_rate)))
    chunk_bytes = bucket_samples * 4
    ffmpeg_exe = ffmpeg_bin or _resolve_binary("ffmpeg")
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required executable not found: {ffmpeg_exe}") from exc

    stderr_chunks: list[bytes] = []
    stderr_thread = threading.Thread(
        target=_drain_stream_chunks,
        args=(proc.stderr, stderr_chunks),
        daemon=True,
    )
    stderr_thread.start()

    buckets: list[float] = []
    buf = bytearray(chunk_bytes)
    returncode = -1
    try:
        if proc.stdout is None:
            raise IngestError("ffmpeg stdout pipe was not opened")
        while True:
            n_read = _read_exact_into(proc.stdout, buf)
            usable = n_read - (n_read % 4)
            if usable <= 0:
                break
            samples = np.frombuffer(buf, dtype=np.float32, count=usable // 4)
            if not np.all(np.isfinite(samples)):
                samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
            rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
            buckets.append(rms)
            if n_read < chunk_bytes:
                break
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
        detail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise IngestError(f"ffmpeg 4kHz RMS pipe failed: {detail or f'exit status {returncode}'}")

    if duration_sec is not None and duration_sec > 0.0:
        max_buckets = max(1, int(math.ceil(duration_sec / bucket_sec)))
        if len(buckets) > max_buckets:
            buckets = buckets[:max_buckets]
    return buckets


def _classify_and_extract_rms_4khz(
    audio_path: Path,
    *,
    has_audio_stream: bool = True,
    sample_rate: int = AUDIO_CLASSIFICATION_SAMPLE_RATE,
    bucket_sec: float = DEFAULT_RMS_BUCKET_SEC,
    silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD,
    ffmpeg_bin: str | None = None,
) -> tuple[SourceAudioKind, list[float]]:
    """Single 4 kHz mono PCM pass returning ``(source_audio_kind, rms_buckets)``."""
    if not has_audio_stream:
        return "voiceless", []
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if bucket_sec <= 0.0:
        raise ValueError(f"bucket_sec must be > 0, got {bucket_sec}")
    if silence_rms_threshold < 0.0:
        raise ValueError(f"silence_rms_threshold must be >= 0, got {silence_rms_threshold}")

    sub_sec = 0.05
    sub_samples = max(1, int(round(sub_sec * sample_rate)))
    subs_per_bucket = max(1, int(round(bucket_sec / sub_sec)))
    chunk_bytes = sub_samples * 4
    ffmpeg_exe = ffmpeg_bin or _resolve_binary("ffmpeg")
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required executable not found: {ffmpeg_exe}") from exc

    stderr_chunks: list[bytes] = []
    stderr_thread = threading.Thread(
        target=_drain_stream_chunks,
        args=(proc.stderr, stderr_chunks),
        daemon=True,
    )
    stderr_thread.start()

    sub_rms_vals: list[float] = []
    buf = bytearray(chunk_bytes)
    returncode = -1
    try:
        if proc.stdout is None:
            raise IngestError("ffmpeg stdout pipe was not opened")
        while True:
            n_read = _read_exact_into(proc.stdout, buf)
            usable = n_read - (n_read % 4)
            if usable <= 0:
                break
            samples = np.frombuffer(buf, dtype=np.float32, count=usable // 4)
            if not np.all(np.isfinite(samples)):
                samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
            sub_rms_vals.append(float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))))
            if n_read < chunk_bytes:
                break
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
        detail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise IngestError(
            f"ffmpeg audio classification failed: {detail or f'exit status {returncode}'}"
        )

    if not sub_rms_vals:
        return "voiceless", []

    sub_arr = np.asarray(sub_rms_vals, dtype=np.float64)
    n_full_buckets = sub_arr.size // subs_per_bucket
    if n_full_buckets >= 1:
        reshaped = sub_arr[: n_full_buckets * subs_per_bucket].reshape(
            n_full_buckets, subs_per_bucket
        )
        bucket_arr = np.sqrt(np.mean(np.square(reshaped), axis=1))
        rem = sub_arr.size % subs_per_bucket
        if rem > 0:
            tail = float(np.sqrt(np.mean(np.square(sub_arr[n_full_buckets * subs_per_bucket :]))))
            bucket_arr = np.append(bucket_arr, tail)
    else:
        bucket_arr = np.array([float(np.sqrt(np.mean(np.square(sub_arr))))], dtype=np.float64)

    rms_buckets = [round(float(v), 6) for v in bucket_arr]

    max_rms = float(np.max(sub_arr))
    if max_rms <= max(silence_rms_threshold, 1e-6):
        return "voiceless", rms_buckets

    active_thresh = max(silence_rms_threshold, max_rms * 0.12)
    active_subs = sub_arr[sub_arr > active_thresh]
    if active_subs.size == 0:
        return "voiceless", rms_buckets

    active_mean = float(np.mean(active_subs))
    sub_cv = float(np.std(active_subs) / active_mean) if active_mean > 0.0 else 0.0
    bucket_mean = float(np.mean(bucket_arr))
    bucket_cv = float(np.std(bucket_arr) / bucket_mean) if bucket_mean > 0.0 else 0.0
    silent_bucket_frac = float(np.mean(bucket_arr <= active_thresh))

    # Flat constant-envelope audio (pure sine tones, steady drones, static ambient noise).
    if sub_cv < 0.12 and bucket_cv < 0.15 and silent_bucket_frac < 0.05:
        return "non_speech_audio", rms_buckets

    return "speech", rms_buckets


def classify_source_audio(
    audio_path: Path,
    *,
    has_audio_stream: bool = True,
    sample_rate: int = AUDIO_CLASSIFICATION_SAMPLE_RATE,
    bucket_sec: float = DEFAULT_RMS_BUCKET_SEC,
    silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD,
    ffmpeg_bin: str | None = None,
) -> SourceAudioKind:
    """Classify audio via 4 kHz mono PCM RMS energy into speech, non_speech_audio, or voiceless.

    Never trusts ``has_audio_stream`` alone because silent AAC tracks exist in real media.
    """
    kind, _ = _classify_and_extract_rms_4khz(
        audio_path,
        has_audio_stream=has_audio_stream,
        sample_rate=sample_rate,
        bucket_sec=bucket_sec,
        silence_rms_threshold=silence_rms_threshold,
        ffmpeg_bin=ffmpeg_bin,
    )
    return kind


def _download_lightest_audio(
    url: str,
    work_dir: Path,
    stem: str,
    *,
    ingest_cfg: IngestConfig | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> Path:
    """Download the lightest audio-only stream (or trimmed section) with ``yt-dlp``."""
    raw_prefix = f"{stem}_raw."
    for stale in work_dir.glob(f"{raw_prefix}*"):
        if stale.is_file():
            stale.unlink(missing_ok=True)

    section_args: list[str] = []
    if start_sec is not None or end_sec is not None:
        eff_start = max(0.0, float(start_sec or 0.0))
        end_spec = f"{float(end_sec):.3f}" if end_sec is not None else "inf"
        section_args = ["--download-sections", f"*{eff_start:.3f}-{end_spec}", "--force-overwrites"]

    raw_template = work_dir / f"{stem}_raw.%(ext)s"
    cmd = [
        _resolve_binary("yt-dlp"),
        "--no-playlist",
        *_build_ytdlp_cookie_args(ingest_cfg),
        "-f",
        _LIGHTEST_AUDIO_FORMAT,
        *section_args,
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


def _validate_analysis_bounds(
    analyze_start_sec: float | None,
    analyze_end_sec: float | None,
) -> tuple[float, float | None, bool]:
    """Validate optional ``analyze_start_sec`` / ``analyze_end_sec`` bounds."""
    is_trimmed = analyze_start_sec is not None or analyze_end_sec is not None

    if analyze_start_sec is not None:
        if (
            isinstance(analyze_start_sec, bool)
            or not math.isfinite(analyze_start_sec)
            or analyze_start_sec < 0.0
        ):
            raise ValueError(
                f"analyze_start_sec must be finite and >= 0, got {analyze_start_sec!r}"
            )
    if analyze_end_sec is not None:
        if (
            isinstance(analyze_end_sec, bool)
            or not math.isfinite(analyze_end_sec)
            or analyze_end_sec <= 0.0
        ):
            raise ValueError(
                f"analyze_end_sec must be finite and > 0, got {analyze_end_sec!r}"
            )

    eff_start = float(analyze_start_sec) if analyze_start_sec is not None else 0.0
    eff_end = float(analyze_end_sec) if analyze_end_sec is not None else None
    if eff_end is not None and eff_end <= eff_start:
        raise ValueError(
            f"analyze_end_sec ({eff_end}) must be > analyze_start_sec ({eff_start})"
        )
    return eff_start, eff_end, is_trimmed


def _resolve_trimmed_window(
    eff_start: float,
    eff_end: float | None,
    source_duration_sec: float,
    is_trimmed: bool,
) -> tuple[float, float | None]:
    """Clamp optional trim end against known ``source_duration_sec`` and verify bounds."""
    if not is_trimmed:
        return 0.0, None
    if source_duration_sec > 0.0:
        if eff_start >= source_duration_sec:
            raise ValueError(
                f"analyze_start_sec ({eff_start}) must be < source duration_sec "
                f"({source_duration_sec})"
            )
        if eff_end is not None:
            clamped_end = min(eff_end, source_duration_sec)
            if clamped_end <= eff_start:
                raise ValueError(
                    f"analyze_end_sec ({clamped_end}) must be > analyze_start_sec ({eff_start})"
                )
            return eff_start, clamped_end
        return eff_start, source_duration_sec
    return eff_start, eff_end


def _offset_vocal_peaks(peaks: list[VocalPeak], offset_sec: float) -> list[VocalPeak]:
    """Shift extracted relative ``VocalPeak`` intervals into original source-clip time."""
    if offset_sec <= 0.0:
        return peaks
    return [
        peak.model_copy(
            update={
                "start": round(peak.start + offset_sec, 6),
                "end": round(peak.end + offset_sec, 6),
            }
        )
        for peak in peaks
    ]


def _meta_has_audio_stream(meta: Mapping[str, Any]) -> bool | None:
    """Inspect ``yt-dlp`` metadata JSON for audio stream availability.

    Returns ``False`` when format metadata explicitly reports zero audio streams,
    ``True`` when an audio stream is present, or ``None`` when format info is absent.
    """
    raw_formats = meta.get("formats")
    if isinstance(raw_formats, list) and raw_formats:
        format_dicts = [fmt for fmt in raw_formats if isinstance(fmt, Mapping)]
        if format_dicts:
            for fmt in format_dicts:
                acodec = fmt.get("acodec")
                vcodec = fmt.get("vcodec")
                acodec_norm = str(acodec).strip().lower() if acodec is not None else ""
                vcodec_norm = str(vcodec).strip().lower() if vcodec is not None else ""
                if acodec_norm and acodec_norm != "none":
                    return True
                if acodec is None and vcodec_norm == "none":
                    return True
            return False

    if "acodec" in meta:
        top_acodec = str(meta.get("acodec") or "").strip().lower()
        if top_acodec == "none":
            return False
        if top_acodec:
            return True
    return None


def _is_missing_audio_format_error(exc: IngestError) -> bool:
    """Return True when ``yt-dlp`` failed specifically due to lacking an audio-only stream."""
    msg = str(exc).lower()
    markers = (
        "requested format is not available",
        "no audio",
        "does not have an audio",
        "does not contain any audio",
        "no such format",
        "only images are available",
    )
    return any(marker in msg for marker in markers)


def fetch_audio_and_signals(
    source: str,
    work_dir: Path,
    settings: AppSettings | None = None,
    analyze_start_sec: float | None = None,
    analyze_end_sec: float | None = None,
) -> IngestResult:
    """Ingest 16kHz mono 32kbps MP3 audio and extract heatmap/vocal signals in source-clip time."""
    eff_start, eff_end, is_trimmed = _validate_analysis_bounds(
        analyze_start_sec, analyze_end_sec
    )
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = settings if settings is not None else load_settings()

    kind, resolved = _resolve_source(source)

    if kind == "local":
        local_path = Path(resolved)
        title, duration_sec = probe_media_metadata(local_path)
        eff_start, resolved_end = _resolve_trimmed_window(
            eff_start, eff_end, duration_sec, is_trimmed
        )
        stem = _sanitize_stem(local_path.stem) or "audio"
        audio_path = work_dir / f"{stem}_16k.{cfg.ingest.audio_format}"
        if audio_path.resolve() == local_path:
            audio_path = work_dir / f"{stem}_ingest_16k.{cfg.ingest.audio_format}"

        has_audio = probe_has_audio_stream(local_path)
        if has_audio:
            transcode_to_whisper_mp3(
                local_path,
                audio_path,
                cfg.ingest,
                start_sec=eff_start if is_trimmed else None,
                end_sec=resolved_end if is_trimmed else None,
            )
            if is_trimmed:
                if resolved_end is not None:
                    analyzed_duration = max(0.0, resolved_end - eff_start)
                else:
                    _, analyzed_duration = probe_media_metadata(audio_path)
                    resolved_end = (
                        eff_start + analyzed_duration if analyzed_duration > 0.0 else None
                    )
            else:
                if duration_sec <= 0.0:
                    _, duration_sec = probe_media_metadata(audio_path)
                analyzed_duration = duration_sec

            source_audio_kind, rms_buckets = _classify_and_extract_rms_4khz(
                audio_path, has_audio_stream=True
            )
            if source_audio_kind == "voiceless":
                vocal_peaks = []
            else:
                vocal_peaks = extract_vocal_peaks(
                    audio_path,
                    sample_rate=cfg.ingest.audio_sample_rate,
                    duration_sec=analyzed_duration if analyzed_duration > 0.0 else None,
                )
                vocal_peaks = _offset_vocal_peaks(vocal_peaks, eff_start)
        else:
            if is_trimmed:
                if resolved_end is not None:
                    analyzed_duration = max(0.0, resolved_end - eff_start)
                elif duration_sec > eff_start:
                    analyzed_duration = max(0.0, duration_sec - eff_start)
                else:
                    analyzed_duration = 1.0
            else:
                analyzed_duration = duration_sec

            _synthesize_silent_mp3(
                audio_path,
                cfg.ingest,
                analyzed_duration if analyzed_duration > 0.0 else 1.0,
            )
            if not is_trimmed and duration_sec <= 0.0:
                _, duration_sec = probe_media_metadata(audio_path)
                analyzed_duration = duration_sec
            vocal_peaks = []
            source_audio_kind = "voiceless"
            rms_buckets = []

        return IngestResult(
            source_id=local_path.stem,
            source_url="",
            source_path=str(local_path),
            audio_path=audio_path,
            title=title,
            duration_sec=duration_sec,
            analysis_start_sec=eff_start,
            analysis_end_sec=resolved_end,
            analyzed_duration_sec=analyzed_duration,
            heatmap_peaks=[],
            vocal_peaks=vocal_peaks,
            has_audio=has_audio,
            source_audio_kind=source_audio_kind,
            rms_buckets=rms_buckets,
        )

    meta = fetch_youtube_metadata(resolved, ingest_cfg=cfg.ingest)
    raw_id = str(meta.get("id") or "").strip()
    stem = _sanitize_stem(raw_id) or _url_hash_stem(resolved)
    title = str(meta.get("title") or meta.get("fulltitle") or stem)
    duration_sec = _parse_finite_float(meta.get("duration")) or 0.0
    duration_sec = max(0.0, duration_sec)
    eff_start, resolved_end = _resolve_trimmed_window(
        eff_start, eff_end, duration_sec, is_trimmed
    )

    if is_trimmed:
        if resolved_end is not None:
            pre_analyzed_dur = max(0.0, resolved_end - eff_start)
        elif duration_sec > eff_start:
            pre_analyzed_dur = max(0.0, duration_sec - eff_start)
        else:
            pre_analyzed_dur = 1.0
    else:
        pre_analyzed_dur = duration_sec

    audio_path = work_dir / f"{stem}.{cfg.ingest.audio_format}"
    meta_audio = _meta_has_audio_stream(meta)
    has_audio = True
    raw_audio_path: Path | None = None

    if meta_audio is False:
        has_audio = False
        _synthesize_silent_mp3(
            audio_path,
            cfg.ingest,
            pre_analyzed_dur if pre_analyzed_dur > 0.0 else 1.0,
        )
    else:
        try:
            raw_audio_path = _download_lightest_audio(
                resolved,
                work_dir,
                stem,
                ingest_cfg=cfg.ingest,
                start_sec=eff_start if is_trimmed else None,
                end_sec=resolved_end if is_trimmed else None,
            )
            if probe_has_audio_stream(raw_audio_path):
                transcode_to_whisper_mp3(raw_audio_path, audio_path, cfg.ingest)
            else:
                has_audio = False
                _synthesize_silent_mp3(
                    audio_path,
                    cfg.ingest,
                    pre_analyzed_dur if pre_analyzed_dur > 0.0 else 1.0,
                )
        except IngestError as exc:
            if _is_missing_audio_format_error(exc):
                has_audio = False
                _synthesize_silent_mp3(
                    audio_path,
                    cfg.ingest,
                    pre_analyzed_dur if pre_analyzed_dur > 0.0 else 1.0,
                )
            else:
                raise
        finally:
            if raw_audio_path is not None and raw_audio_path != audio_path:
                raw_audio_path.unlink(missing_ok=True)

    if is_trimmed:
        if resolved_end is not None:
            analyzed_duration = max(0.0, resolved_end - eff_start)
        else:
            _, analyzed_duration = probe_media_metadata(audio_path)
            resolved_end = eff_start + analyzed_duration if analyzed_duration > 0.0 else None
    else:
        if duration_sec <= 0.0:
            _, duration_sec = probe_media_metadata(audio_path)
        analyzed_duration = duration_sec

    dur_bound = duration_sec if duration_sec > 0.0 else None
    heatmap_peaks = parse_heatmap_peaks(meta.get("heatmap"), duration_sec=dur_bound)
    if is_trimmed:
        heatmap_peaks = [
            peak
            for peak in heatmap_peaks
            if peak.end > eff_start and (resolved_end is None or peak.start < resolved_end)
        ]

    if has_audio:
        source_audio_kind, rms_buckets = _classify_and_extract_rms_4khz(
            audio_path, has_audio_stream=True
        )
        if source_audio_kind == "voiceless":
            vocal_peaks = []
        else:
            vocal_peaks = extract_vocal_peaks(
                audio_path,
                sample_rate=cfg.ingest.audio_sample_rate,
                duration_sec=analyzed_duration if analyzed_duration > 0.0 else None,
            )
            vocal_peaks = _offset_vocal_peaks(vocal_peaks, eff_start)
    else:
        source_audio_kind = "voiceless"
        vocal_peaks = []
        rms_buckets = []

    return IngestResult(
        source_id=raw_id or stem,
        source_url=resolved,
        source_path="",
        audio_path=audio_path,
        title=title,
        duration_sec=duration_sec,
        analysis_start_sec=eff_start,
        analysis_end_sec=resolved_end,
        analyzed_duration_sec=analyzed_duration,
        heatmap_peaks=heatmap_peaks,
        vocal_peaks=vocal_peaks,
        has_audio=has_audio,
        source_audio_kind=source_audio_kind,
        rms_buckets=rms_buckets,
    )


def fetch_visual_analysis_proxy(
    source: str,
    work_dir: Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    settings: AppSettings | None = None,
) -> Path:
    """Return local media directly or download a <=360p visual proxy for remote URLs."""
    eff_start, eff_end, is_trimmed = _validate_analysis_bounds(start_sec, end_sec)
    kind, resolved = _resolve_source(source)
    if kind == "local":
        return Path(resolved)

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = settings if settings is not None else load_settings()
    stem = _url_hash_stem(resolved)
    proxy_prefix = f"{stem}_proxy360."
    for stale in work_dir.glob(f"{proxy_prefix}*"):
        if stale.is_file():
            stale.unlink(missing_ok=True)

    section_args: list[str] = []
    if is_trimmed:
        end_spec = f"{float(eff_end):.3f}" if eff_end is not None else "inf"
        section_args = [
            "--download-sections",
            f"*{eff_start:.3f}-{end_spec}",
            "--force-overwrites",
        ]

    proxy_template = work_dir / f"{stem}_proxy360.%(ext)s"
    cmd = [
        _resolve_binary("yt-dlp"),
        "--no-playlist",
        *_build_ytdlp_cookie_args(cfg.ingest),
        "-f",
        _VISUAL_PROXY_FORMAT,
        *section_args,
        "-o",
        str(proxy_template),
        resolved,
    ]
    _run_subprocess(cmd, text=True)

    candidates = [
        p
        for p in sorted(work_dir.glob(f"{proxy_prefix}*"))
        if p.is_file() and p.suffix.lower() not in _INCOMPLETE_SUFFIXES and p.stat().st_size > 0
    ]
    if not candidates:
        raise IngestError(f"yt-dlp did not produce a visual proxy file for {resolved}")
    return candidates[0]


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

    cache_dir = settings.resolve_path(settings.paths.raw) / "section_cache" if settings else None
    cache_key = compute_section_cache_key(resolved, padded_start, padded_end)

    if kind == "local":
        source_file = Path(resolved)
        if target.resolve() == source_file:
            raise ValueError("out_path must differ from source media path.")
        cache_suffix = target.suffix.lower() or source_file.suffix.lower() or ".mp4"
        cache_path = cache_dir / f"{cache_key}{cache_suffix}" if cache_dir is not None else None
        if (
            cache_path is not None
            and cache_path.is_file()
            and cache_path.stat().st_size > 0
            and cache_path.stat().st_mtime >= source_file.stat().st_mtime
        ):
            if target.resolve() != cache_path.resolve():
                shutil.copy2(cache_path, target)
            return _require_non_empty_file(target, "trimmed clip section")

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
        _require_non_empty_file(target, "trimmed clip section")
        if (
            cache_dir is not None
            and cache_path is not None
            and target.resolve() != cache_path.resolve()
        ):
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=cache_dir, prefix=f".{cache_key}.", suffix=cache_suffix
            )
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            try:
                shutil.copy2(target, tmp_path)
                os.replace(tmp_path, cache_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        return target

    cache_path = cache_dir / f"{cache_key}.mp4" if cache_dir is not None else None
    if cache_path is not None and cache_path.is_file() and cache_path.stat().st_size > 0:
        if target.resolve() != cache_path.resolve():
            shutil.copy2(cache_path, target)
        return _require_non_empty_file(target, "downloaded clip section")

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
    _require_non_empty_file(target, "downloaded clip section")
    if (
        cache_dir is not None
        and cache_path is not None
        and target.resolve() != cache_path.resolve()
    ):
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(dir=cache_dir, prefix=f".{cache_key}.", suffix=".mp4")
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            shutil.copy2(target, tmp_path)
            os.replace(tmp_path, cache_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return target


__all__ = [
    "AUDIO_CLASSIFICATION_SAMPLE_RATE",
    "DEFAULT_RMS_BUCKET_SEC",
    "DEFAULT_SILENCE_RMS_THRESHOLD",
    "IngestError",
    "IngestResult",
    "classify_source_audio",
    "compute_section_cache_key",
    "download_clip_section",
    "extract_rms_buckets",
    "extract_vocal_peaks",
    "fetch_audio_and_signals",
    "fetch_visual_analysis_proxy",
    "fetch_youtube_metadata",
    "is_remote_url",
    "parse_heatmap_peaks",
    "probe_has_audio_stream",
    "probe_media_metadata",
    "transcode_to_whisper_mp3",
]
