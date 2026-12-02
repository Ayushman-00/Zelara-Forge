"""Cloud audio transcription with FFmpeg silence-aware MP3 chunking via Groq."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import groq
from groq import Groq  # noqa: F401 - allows patching groq.Groq or src.transcribe.Groq
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppSettings
from src.contracts import Transcript, TranscriptSegment, WordToken

GROQ_TRANSCRIPTION_MODEL = "whisper-large-v3-turbo"
GROQ_RESPONSE_FORMAT = "verbose_json"
GROQ_TIMESTAMP_GRANULARITIES: tuple[str, str] = ("word", "segment")

DEFAULT_MAX_FILE_BYTES = 24 * 1024 * 1024
DEFAULT_TARGET_CHUNK_BYTES = 22 * 1024 * 1024
DEFAULT_SILENCE_NOISE_DB = -30.0
DEFAULT_SILENCE_MIN_DURATION_SEC = 0.4

_DEFAULT_GROQ_CLS = groq.Groq
_SILENCE_START_RE = re.compile(r"silence_start:\s*([-+]?\d+(?:\.\d+)?)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([-+]?\d+(?:\.\d+)?)(?:\s*\|\s*silence_duration:\s*([-+]?\d+(?:\.\d+)?))?"
)


class SilenceSpan(BaseModel):
    """Detected silence interval in source-clip seconds."""

    model_config = ConfigDict(frozen=True)

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> SilenceSpan:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        """Return silence duration in seconds."""
        return self.end - self.start

    @property
    def midpoint(self) -> float:
        """Return midpoint timestamp in source-clip seconds."""
        return (self.start + self.end) / 2.0


class AudioChunk(BaseModel):
    """Sliced audio chunk paired with its verified source-clip offset."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    path: Path
    planned_start_sec: float = Field(ge=0.0)
    planned_end_sec: float = Field(gt=0.0)
    offset_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    size_bytes: int = Field(gt=0)


def _run_subprocess(cmd: list[str], tool_name: str) -> subprocess.CompletedProcess[str]:
    """Run an external binary without shell interpolation and raise on failure."""
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"{tool_name} failed (exit {result.returncode}): {detail}")
    return result


def probe_audio_info(audio_path: Path) -> tuple[float, int, float]:
    """Return ``(duration_sec, size_bytes, start_time_sec)`` via ``ffprobe``."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size,start_time",
        "-of",
        "json",
        str(path),
    ]
    result = _run_subprocess(cmd, "ffprobe")
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid ffprobe JSON output for {path}: {exc}") from exc

    fmt = payload.get("format") or {}
    raw_duration = fmt.get("duration")
    if raw_duration is None:
        raise RuntimeError(f"ffprobe did not return duration for {path}")

    duration_sec = float(raw_duration)
    if duration_sec <= 0.0:
        raise RuntimeError(f"Audio file has non-positive duration ({duration_sec}s): {path}")

    raw_size = fmt.get("size")
    size_bytes = int(raw_size) if raw_size is not None else path.stat().st_size
    start_time_sec = max(0.0, float(fmt.get("start_time") or 0.0))
    return duration_sec, size_bytes, start_time_sec


def detect_silences(
    audio_path: Path,
    noise_db: float = DEFAULT_SILENCE_NOISE_DB,
    min_duration_sec: float = DEFAULT_SILENCE_MIN_DURATION_SEC,
) -> list[SilenceSpan]:
    """Detect silence intervals in ``audio_path`` using FFmpeg ``silencedetect``."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if min_duration_sec <= 0.0:
        raise ValueError(f"min_duration_sec must be > 0, got {min_duration_sec}")

    filter_expr = f"silencedetect=noise={noise_db:g}dB:d={min_duration_sec:g}"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-af",
        filter_expr,
        "-f",
        "null",
        "-",
    ]
    result = _run_subprocess(cmd, "ffmpeg silencedetect")

    silences: list[SilenceSpan] = []
    pending_start: float | None = None
    for line in (result.stderr or "").splitlines():
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            pending_start = max(0.0, float(start_match.group(1)))
            continue

        end_match = _SILENCE_END_RE.search(line)
        if end_match:
            end_ts = max(0.0, float(end_match.group(1)))
            if pending_start is None:
                raw_dur = end_match.group(2)
                start_ts = max(0.0, end_ts - float(raw_dur)) if raw_dur is not None else end_ts
            else:
                start_ts = pending_start
            pending_start = None
            silences.append(SilenceSpan(start=start_ts, end=max(start_ts, end_ts)))

    return silences


def _resolve_effective_target_bytes(max_file_bytes: int, target_chunk_bytes: int) -> int:
    """Validate byte budgets and clamp target below ``max_file_bytes`` when needed."""
    if max_file_bytes <= 0:
        raise ValueError(f"max_file_bytes must be > 0, got {max_file_bytes}")
    if target_chunk_bytes <= 0:
        raise ValueError(f"target_chunk_bytes must be > 0, got {target_chunk_bytes}")
    if target_chunk_bytes > max_file_bytes:
        return max(1, int(max_file_bytes * 0.9))
    return target_chunk_bytes


def plan_silence_chunks(
    total_duration_sec: float,
    total_size_bytes: int,
    silences: list[SilenceSpan],
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    target_chunk_bytes: int = DEFAULT_TARGET_CHUNK_BYTES,
    max_chunk_duration_sec: float | None = None,
) -> list[tuple[float, float]]:
    """Plan chunk ``(start_sec, end_sec)`` spans aligned near silence midpoints.

    Selects the silence midpoint closest to each target split boundary while ensuring
    estimated chunk sizes remain below ``max_file_bytes``. Falls back to balanced
    time-budget split boundaries when no suitable silence exists.
    """
    if total_duration_sec <= 0.0:
        raise ValueError(f"total_duration_sec must be > 0, got {total_duration_sec}")
    if total_size_bytes <= 0:
        raise ValueError(f"total_size_bytes must be > 0, got {total_size_bytes}")
    if max_chunk_duration_sec is not None and max_chunk_duration_sec <= 0.0:
        raise ValueError(f"max_chunk_duration_sec must be > 0, got {max_chunk_duration_sec}")

    effective_target_bytes = _resolve_effective_target_bytes(max_file_bytes, target_chunk_bytes)
    needs_duration_split = (
        max_chunk_duration_sec is not None and total_duration_sec > max_chunk_duration_sec
    )
    if total_size_bytes <= max_file_bytes and not needs_duration_split:
        return [(0.0, total_duration_sec)]

    bytes_per_sec = total_size_bytes / total_duration_sec
    target_dur = effective_target_bytes / bytes_per_sec
    hard_dur = (max_file_bytes * 0.96) / bytes_per_sec
    if max_chunk_duration_sec is not None:
        target_dur = min(target_dur, max_chunk_duration_sec)
        hard_dur = min(hard_dur, max_chunk_duration_sec)
    hard_dur = max(hard_dur, target_dur)

    ordered_midpoints = sorted(
        span.midpoint for span in silences if 0.0 < span.midpoint < total_duration_sec
    )
    min_chunk_dur = target_dur * 0.25
    min_tail_dur = min(0.5, target_dur * 0.1)

    boundaries: list[tuple[float, float]] = []
    cursor = 0.0
    while total_duration_sec - cursor > target_dur:
        remaining = total_duration_sec - cursor
        ideal = cursor + target_dur
        min_split = cursor + min_chunk_dur
        max_split = min(total_duration_sec - min_tail_dur, cursor + hard_dur)

        candidates = [mid for mid in ordered_midpoints if min_split <= mid <= max_split]
        if candidates:
            next_split = min(candidates, key=lambda mid: (abs(mid - ideal), -mid))
        elif remaining <= 2.0 * target_dur:
            next_split = cursor + remaining / 2.0
        else:
            next_split = min(total_duration_sec, ideal)

        if next_split <= cursor + 1e-6:
            next_split = min(total_duration_sec, cursor + target_dur)
        if total_duration_sec - next_split <= 1e-6:
            break

        boundaries.append((cursor, next_split))
        cursor = next_split

    if total_duration_sec - cursor > 1e-6:
        boundaries.append((cursor, total_duration_sec))
    return boundaries


def _slice_single_chunk(
    audio_path: Path,
    start_sec: float,
    end_sec: float,
    chunk_path: Path,
) -> tuple[float, int]:
    """Slice ``[start_sec, end_sec]`` via FFmpeg ``-c copy`` and return ``(duration, size)``."""
    suffix = chunk_path.suffix.lower()
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-ss",
        f"{start_sec:.6f}",
        "-to",
        f"{end_sec:.6f}",
        "-c",
        "copy",
    ]
    # Suppress FFmpeg's automatic Xing seek preroll metadata on MP3 stream copies so
    # subsequent chunks do not drop initial samples via spurious skip_samples headers.
    if suffix == ".mp3":
        cmd.extend(["-write_xing", "0"])
    cmd.append(str(chunk_path))

    _run_subprocess(cmd, "ffmpeg split")
    if not chunk_path.is_file():
        raise RuntimeError(f"FFmpeg did not create chunk file: {chunk_path}")

    duration_sec, size_bytes, start_time_sec = probe_audio_info(chunk_path)
    playable_duration = (
        max(0.0, duration_sec - start_time_sec) if suffix != ".mp3" else duration_sec
    )
    return (playable_duration if playable_duration > 0.0 else duration_sec), size_bytes


def _refine_oversized_boundary(
    start_sec: float,
    end_sec: float,
    silences: list[SilenceSpan],
) -> float:
    """Pick an interior split timestamp to bisect an oversized chunk."""
    span = end_sec - start_sec
    if span < 0.1:
        raise RuntimeError(
            f"Cannot split audio span [{start_sec:.3f}, {end_sec:.3f}] under byte limit."
        )
    midpoint = (start_sec + end_sec) / 2.0
    low = start_sec + span * 0.2
    high = end_sec - span * 0.2
    candidates = [s.midpoint for s in silences if low <= s.midpoint <= high]
    if candidates:
        return min(candidates, key=lambda mid: abs(mid - midpoint))
    return midpoint


def split_audio_chunks(
    audio_path: Path,
    chunk_boundaries: list[tuple[float, float]],
    output_dir: Path,
    *,
    max_file_bytes: int | None = None,
    silences: list[SilenceSpan] | None = None,
) -> list[AudioChunk]:
    """Slice ``audio_path`` losslessly along ``chunk_boundaries`` and verify offsets."""
    src = Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")
    if not chunk_boundaries:
        raise ValueError("chunk_boundaries must not be empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower() or ".mp3"
    pending = list(chunk_boundaries)
    known_silences = silences or []

    sliced: list[tuple[Path, float, float, float, int]] = []
    chunk_idx = 0
    while pending:
        start_sec, end_sec = pending.pop(0)
        if end_sec <= start_sec:
            raise ValueError(f"Invalid chunk boundary ({start_sec}, {end_sec})")

        chunk_path = output_dir / f"chunk_{chunk_idx:04d}{suffix}"
        duration_sec, size_bytes = _slice_single_chunk(src, start_sec, end_sec, chunk_path)

        if max_file_bytes is not None and size_bytes > max_file_bytes:
            chunk_path.unlink(missing_ok=True)
            split_mid = _refine_oversized_boundary(start_sec, end_sec, known_silences)
            pending.insert(0, (split_mid, end_sec))
            pending.insert(0, (start_sec, split_mid))
            continue

        sliced.append((chunk_path, start_sec, end_sec, duration_sec, size_bytes))
        chunk_idx += 1

    # Accumulate verified chunk durations for contiguous chunks so MP3 frame-boundary
    # rounding never causes cumulative timestamp drift across chunk merges.
    chunks: list[AudioChunk] = []
    running_offset = sliced[0][1]
    prev_planned_end: float | None = None
    for idx, (chunk_path, start_sec, end_sec, duration_sec, size_bytes) in enumerate(sliced):
        if prev_planned_end is not None and abs(start_sec - prev_planned_end) > 1e-3:
            running_offset = start_sec

        chunks.append(
            AudioChunk(
                index=idx,
                path=chunk_path,
                planned_start_sec=start_sec,
                planned_end_sec=end_sec,
                offset_sec=running_offset,
                duration_sec=duration_sec,
                size_bytes=size_bytes,
            )
        )
        running_offset += duration_sec
        prev_planned_end = end_sec

    return chunks


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a mapping, Pydantic model (including extra fields), or namespace."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, dict) and key in model_extra:
        return model_extra[key]
    return default


def _parse_word_token(
    raw_word: Any,
    offset_sec: float,
    min_start: float,
) -> WordToken | None:
    """Convert a raw Groq word payload into a monotonic ``WordToken``."""
    text = str(_extract_attr_or_key(raw_word, "word", "") or "").strip()
    if not text:
        return None

    raw_start = float(_extract_attr_or_key(raw_word, "start", 0.0) or 0.0)
    raw_end = float(_extract_attr_or_key(raw_word, "end", raw_start) or raw_start)
    start = max(0.0, min_start, offset_sec + raw_start)
    end = max(start, offset_sec + raw_end)

    raw_prob = _extract_attr_or_key(raw_word, "probability", None)
    prob = float(raw_prob) if raw_prob is not None else None
    return WordToken(word=text, start=start, end=end, probability=prob)


def _assign_words_to_segments(
    segments: list[TranscriptSegment],
    chunk_words: list[WordToken],
) -> list[TranscriptSegment]:
    """Attach top-level chunk words to segments lacking nested word lists."""
    if not segments or not chunk_words:
        return segments

    word_cursor = 0
    total_words = len(chunk_words)
    populated: list[TranscriptSegment] = []

    for seg_idx, seg in enumerate(segments):
        if seg.words:
            populated.append(seg)
            continue

        seg_words: list[WordToken] = []
        is_last_seg = seg_idx == len(segments) - 1
        while word_cursor < total_words:
            word = chunk_words[word_cursor]
            midpoint = (word.start + word.end) / 2.0
            if is_last_seg or midpoint <= seg.end + 0.05:
                seg_words.append(word)
                word_cursor += 1
            else:
                break

        populated.append(
            TranscriptSegment(
                id=seg.id,
                start=seg.start,
                end=seg.end,
                text=seg.text,
                words=seg_words,
            )
        )
    return populated


def _parse_chunk_segments(
    raw_segments: list[Any],
    chunk_words: list[WordToken],
    offset_sec: float,
    *,
    prev_seg_start: float,
    prev_word_start: float,
    chunk_word_floor: float,
    next_seg_id: int,
    multi_chunk: bool,
) -> tuple[list[TranscriptSegment], list[WordToken], float, float, float, int]:
    """Parse segment objects for one chunk, preserving monotonic bounds and word links."""
    chunk_segments: list[TranscriptSegment] = []
    extra_words: list[WordToken] = []
    seg_word_floor = prev_word_start if not chunk_words else chunk_word_floor
    max_end = 0.0

    for raw_seg in raw_segments:
        raw_seg_start = float(_extract_attr_or_key(raw_seg, "start", 0.0) or 0.0)
        raw_seg_end = float(_extract_attr_or_key(raw_seg, "end", raw_seg_start) or raw_seg_start)
        seg_start = max(0.0, prev_seg_start, offset_sec + raw_seg_start)
        seg_end = max(seg_start, offset_sec + raw_seg_end)
        prev_seg_start = seg_start
        max_end = max(max_end, seg_end)

        seg_text = str(_extract_attr_or_key(raw_seg, "text", "") or "").strip()
        raw_seg_id = _extract_attr_or_key(raw_seg, "id", None)
        seg_id = next_seg_id if multi_chunk or raw_seg_id is None else int(raw_seg_id)
        next_seg_id += 1

        nested_raw_words = _extract_attr_or_key(raw_seg, "words", None) or []
        nested_words: list[WordToken] = []
        if nested_raw_words:
            local_floor = prev_word_start if not chunk_words else seg_word_floor
            for raw_word in nested_raw_words:
                token = _parse_word_token(raw_word, offset_sec, local_floor)
                if token is not None:
                    nested_words.append(token)
                    local_floor = token.start
            if not chunk_words and nested_words:
                prev_word_start = nested_words[-1].start
                extra_words.extend(nested_words)
            elif nested_words:
                seg_word_floor = nested_words[-1].start

        chunk_segments.append(
            TranscriptSegment(
                id=seg_id,
                start=seg_start,
                end=seg_end,
                text=seg_text,
                words=nested_words,
            )
        )

    if chunk_words and chunk_segments:
        chunk_segments = _assign_words_to_segments(chunk_segments, chunk_words)

    return chunk_segments, extra_words, prev_seg_start, prev_word_start, max_end, next_seg_id


def merge_chunk_transcripts(
    chunk_responses: list[tuple[AudioChunk | float, Any]],
    *,
    source_id: str = "",
    total_duration_sec: float | None = None,
    default_language: str = "en",
) -> Transcript:
    """Merge chunk Groq transcription responses into one source-clip ``Transcript``."""
    all_words: list[WordToken] = []
    all_segments: list[TranscriptSegment] = []
    text_parts: list[str] = []
    detected_language = ""
    max_observed_duration = 0.0

    prev_word_start = 0.0
    prev_seg_start = 0.0
    multi_chunk = len(chunk_responses) > 1
    next_seg_id = 0

    for chunk_meta, response in chunk_responses:
        if isinstance(chunk_meta, AudioChunk):
            offset_sec = chunk_meta.offset_sec
            max_observed_duration = max(
                max_observed_duration, chunk_meta.offset_sec + chunk_meta.duration_sec
            )
        else:
            offset_sec = max(0.0, float(chunk_meta))

        resp_lang = str(_extract_attr_or_key(response, "language", "") or "").strip()
        if resp_lang and not detected_language:
            detected_language = resp_lang

        resp_duration = _extract_attr_or_key(response, "duration", None)
        if resp_duration is None:
            resp_duration = _extract_attr_or_key(response, "duration_sec", None)
        if resp_duration is not None:
            max_observed_duration = max(max_observed_duration, offset_sec + float(resp_duration))

        raw_text = str(_extract_attr_or_key(response, "text", "") or "").strip()
        if raw_text:
            text_parts.append(raw_text)

        chunk_word_floor = prev_word_start
        raw_words = _extract_attr_or_key(response, "words", None) or []
        chunk_words: list[WordToken] = []
        for raw_word in raw_words:
            token = _parse_word_token(raw_word, offset_sec, prev_word_start)
            if token is not None:
                chunk_words.append(token)
                prev_word_start = token.start
        all_words.extend(chunk_words)

        raw_segments = _extract_attr_or_key(response, "segments", None) or []
        (
            chunk_segments,
            extra_words,
            prev_seg_start,
            prev_word_start,
            seg_max_end,
            next_seg_id,
        ) = _parse_chunk_segments(
            raw_segments,
            chunk_words,
            offset_sec,
            prev_seg_start=prev_seg_start,
            prev_word_start=prev_word_start,
            chunk_word_floor=chunk_word_floor,
            next_seg_id=next_seg_id,
            multi_chunk=multi_chunk,
        )
        max_observed_duration = max(max_observed_duration, seg_max_end)
        all_words.extend(extra_words)
        all_segments.extend(chunk_segments)

    if all_words:
        max_observed_duration = max(max_observed_duration, all_words[-1].end)

    merged_text = " ".join(text_parts).strip()
    if not merged_text and all_segments:
        merged_text = " ".join(seg.text for seg in all_segments if seg.text).strip()

    final_duration = (
        max(0.0, float(total_duration_sec))
        if total_duration_sec is not None
        else max(0.0, max_observed_duration)
    )
    return Transcript(
        source_id=source_id,
        language=detected_language or default_language,
        duration_sec=final_duration,
        segments=all_segments,
        words=all_words,
        text=merged_text,
    )


def _build_groq_client(api_key: str) -> Any:
    """Instantiate the Groq client, honoring module-level or SDK-level patches."""
    client_cls = Groq if Groq is not _DEFAULT_GROQ_CLS else groq.Groq
    return client_cls(api_key=api_key)


def _transcribe_single_file(
    client: Any,
    file_path: Path,
    *,
    language: str | None = None,
) -> Any:
    """Submit one audio file strictly to Groq ``whisper-large-v3-turbo``."""
    kwargs: dict[str, Any] = {
        "model": GROQ_TRANSCRIPTION_MODEL,
        "response_format": GROQ_RESPONSE_FORMAT,
        "timestamp_granularities": list(GROQ_TIMESTAMP_GRANULARITIES),
    }
    if language:
        kwargs["language"] = language

    with file_path.open("rb") as audio_file:
        return client.audio.transcriptions.create(file=audio_file, **kwargs)


def transcribe_audio(
    audio_path: Path,
    api_key: str,
    *,
    language: str | None = None,
    source_id: str = "",
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    target_chunk_bytes: int = DEFAULT_TARGET_CHUNK_BYTES,
    settings: AppSettings | None = None,
    client: Any | None = None,
) -> Transcript:
    """Transcribe ``audio_path`` via Groq ``whisper-large-v3-turbo`` with silence chunking.

    Audio files exceeding ``max_file_bytes`` are automatically split along FFmpeg
    ``silencedetect`` midpoints via lossless stream copy, transcribed per chunk, and
    merged back into unified **source-clip time** with monotonic word/segment bounds.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise ValueError("GROQ_API_KEY is required and must be a non-empty string.")

    effective_target_bytes = target_chunk_bytes
    if settings is not None and target_chunk_bytes == DEFAULT_TARGET_CHUNK_BYTES:
        effective_target_bytes = int(settings.ingest.chunk_max_mb * 1024 * 1024)
    effective_target_bytes = _resolve_effective_target_bytes(
        max_file_bytes, effective_target_bytes
    )

    effective_language = language
    if effective_language is None and settings is not None:
        effective_language = settings.transcription.language
    if effective_language is not None:
        effective_language = effective_language.strip() or None

    noise_db = (
        settings.ingest.silence_noise_db if settings is not None else DEFAULT_SILENCE_NOISE_DB
    )
    silence_min_dur = (
        settings.ingest.silence_min_duration_sec
        if settings is not None
        else DEFAULT_SILENCE_MIN_DURATION_SEC
    )
    max_chunk_duration_sec = (
        settings.ingest.chunk_max_minutes * 60.0 if settings is not None else None
    )

    groq_client = client if client is not None else _build_groq_client(cleaned_key)
    file_size_bytes = path.stat().st_size
    if file_size_bytes <= 0:
        raise ValueError(f"Audio file is empty: {path}")

    needs_duration_split = False
    duration_sec: float | None = None
    if (
        max_chunk_duration_sec is not None
        and settings is not None
        and settings.ingest.chunk_max_minutes < 90.0
    ):
        duration_sec, _, _ = probe_audio_info(path)
        needs_duration_split = duration_sec > max_chunk_duration_sec

    if file_size_bytes <= max_file_bytes and not needs_duration_split:
        response = _transcribe_single_file(groq_client, path, language=effective_language)
        return merge_chunk_transcripts(
            [(0.0, response)],
            source_id=source_id,
            total_duration_sec=duration_sec,
            default_language=effective_language or "en",
        )

    if duration_sec is None:
        duration_sec, _, _ = probe_audio_info(path)

    silences = detect_silences(path, noise_db=noise_db, min_duration_sec=silence_min_dur)
    boundaries = plan_silence_chunks(
        duration_sec,
        file_size_bytes,
        silences,
        max_file_bytes=max_file_bytes,
        target_chunk_bytes=effective_target_bytes,
        max_chunk_duration_sec=max_chunk_duration_sec,
    )

    with tempfile.TemporaryDirectory(prefix="transcribe_chunks_") as tmp_dir:
        chunks = split_audio_chunks(
            path,
            boundaries,
            Path(tmp_dir),
            max_file_bytes=max_file_bytes,
            silences=silences,
        )
        chunk_responses: list[tuple[AudioChunk | float, Any]] = []
        for chunk in chunks:
            response = _transcribe_single_file(
                groq_client,
                chunk.path,
                language=effective_language,
            )
            chunk_responses.append((chunk, response))

    return merge_chunk_transcripts(
        chunk_responses,
        source_id=source_id,
        total_duration_sec=duration_sec,
        default_language=effective_language or "en",
    )


__all__ = [
    "AudioChunk",
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_SILENCE_MIN_DURATION_SEC",
    "DEFAULT_SILENCE_NOISE_DB",
    "DEFAULT_TARGET_CHUNK_BYTES",
    "GROQ_RESPONSE_FORMAT",
    "GROQ_TIMESTAMP_GRANULARITIES",
    "GROQ_TRANSCRIPTION_MODEL",
    "SilenceSpan",
    "detect_silences",
    "merge_chunk_transcripts",
    "plan_silence_chunks",
    "probe_audio_info",
    "split_audio_chunks",
    "transcribe_audio",
]
