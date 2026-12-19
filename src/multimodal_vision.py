"""Low-CPU 320px multimodal visual Shorts curation (Gemini vision + FFmpeg motion fallback)."""

from __future__ import annotations

import base64
import inspect
import math
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.config import AppSettings, load_settings
from src.contracts import (
    BRollCue,
    ClipCandidate,
    CurationMode,
    Transcript,
    ViralityBreakdown,
)
from src.curator import compute_target_clip_count, deduplicate_candidates
from src.ffmpeg_utils import resolve_ffmpeg_binary
from src.vision_probe import (
    ShotInterval,
    _drain_stream_text,
    _read_exact_frame,
    build_shot_intervals,
    compute_frame_motion,
    compute_scaled_height,
    parse_showinfo_pts_times,
    probe_video_metadata,
)

DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_SCENE_THRESHOLD = 0.30
DEFAULT_GEMINI_TIMEOUT_SEC = 60.0
_MIN_CANDIDATE_SPAN_SEC = 0.50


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
    """Single 320px JPEG keyframe anchored in source-clip seconds."""

    timestamp_sec: float = Field(ge=0.0)
    jpeg_bytes: bytes = Field(min_length=1)


class MotionSample(_FrozenVisionCuratorModel):
    """Per-frame 320px motion telemetry anchored in source-clip seconds."""

    timestamp_sec: float = Field(ge=0.0)
    motion_energy: float = Field(ge=0.0, le=1.0)


class VisualSamplingResult(_FrozenVisionCuratorModel):
    """Combined 320px keyframes, shot boundaries, and motion over ``[eff_start, eff_end]``."""

    keyframes: list[SampledKeyframe]
    shots: list[ShotInterval]
    shot_cuts: list[float]
    motion_samples: list[MotionSample]


def _validate_finite_nonneg(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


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
    """Decode a 320px pipe once via FFmpeg to collect motion energy and shot boundaries."""
    span_dur = max(0.1, file_end - file_start)
    eff_start = file_start + time_offset
    pipe_height = compute_scaled_height(src_width, src_height, frame_width)
    sample_fps = min(2.5, max(0.5, 180.0 / span_dur))
    frame_bytes = frame_width * pipe_height * 3

    ffmpeg_exe = resolve_ffmpeg_binary(explicit=ffmpeg_bin)
    filter_complex = (
        f"[0:v]setpts=PTS-STARTPTS,scale={frame_width}:{pipe_height}:flags=fast_bilinear,"
        f"split=2[vshot][vpipe];"
        f"[vshot]select='gt(scene,{scene_threshold:g})',showinfo,nullsink;"
        f"[vpipe]fps={sample_fps:g}[vout]"
    )
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "info",
        "-ss",
        f"{file_start:.3f}",
        "-t",
        f"{span_dur:.3f}",
        "-i",
        str(media_path),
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
    returncode = -1
    try:
        if proc.stdout is None:
            raise MultimodalVisionError("FFmpeg stdout pipe was not opened.")
        frame_idx = 0
        prev_frame_i16: np.ndarray | None = None
        while True:
            raw_frame = _read_exact_frame(proc.stdout, frame_bytes)
            if not raw_frame or len(raw_frame) < frame_bytes:
                break
            frame_view = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                (pipe_height, frame_width, 3)
            )
            _, energy, prev_frame_i16 = compute_frame_motion(frame_view, prev_frame_i16)
            src_ts = round(eff_start + (frame_idx / sample_fps), 3)
            motion_samples.append(MotionSample(timestamp_sec=src_ts, motion_energy=energy))
            frame_idx += 1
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
        raise MultimodalVisionError(f"FFmpeg 320px motion/shot probe failed: {detail}")

    local_cuts = [
        ts for ts in parse_showinfo_pts_times(stderr_text) if 0.0 < ts < span_dur - 1e-4
    ]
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


def _extract_keyframes_320p(
    media_path: Path,
    *,
    file_start: float,
    file_end: float,
    time_offset: float,
    frame_width: int,
    max_keyframes: int,
    ffmpeg_bin: str | None = None,
) -> list[SampledKeyframe]:
    """Sample up to ``max_keyframes`` 320px JPEG frames via FFmpeg ``scale={w}:-2``."""
    span_dur = max(0.1, file_end - file_start)
    eff_start = file_start + time_offset
    eff_end = file_end + time_offset
    target_kf = min(max_keyframes, max(4, int(math.ceil(span_dur * 2.0))))
    kf_fps = max(0.05, target_kf / span_dur)
    ffmpeg_exe = resolve_ffmpeg_binary(explicit=ffmpeg_bin)

    with tempfile.TemporaryDirectory(prefix="mm_keyframes_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        out_pattern = tmp_dir / "kf_%03d.jpg"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "info",
            "-ss",
            f"{file_start:.3f}",
            "-t",
            f"{span_dur:.3f}",
            "-i",
            str(media_path),
            "-vf",
            f"fps={kf_fps:.6f},scale={frame_width}:-2,showinfo",
            "-frames:v",
            str(target_kf),
            "-q:v",
            "4",
            "-an",
            "-sn",
            "-dn",
            str(out_pattern),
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
            raise FileNotFoundError(f"Required executable not found: {ffmpeg_exe}") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit status {proc.returncode}"
            raise MultimodalVisionError(f"FFmpeg keyframe extraction failed: {detail}")

        kf_files = sorted(tmp_dir.glob("kf_*.jpg"))
        if not kf_files:
            raise MultimodalVisionError(f"No keyframes extracted from {media_path}")

        pts_times = parse_showinfo_pts_times(proc.stderr or "")
        keyframes: list[SampledKeyframe] = []
        for idx, jpg_path in enumerate(kf_files):
            raw_bytes = jpg_path.read_bytes()
            if not raw_bytes:
                continue
            if idx < len(pts_times):
                src_ts = eff_start + pts_times[idx]
            else:
                src_ts = eff_start + (idx / max(1, len(kf_files))) * span_dur
            clamped_ts = round(max(eff_start, min(eff_end, src_ts)), 3)
            keyframes.append(SampledKeyframe(timestamp_sec=clamped_ts, jpeg_bytes=raw_bytes))

        if not keyframes:
            raise MultimodalVisionError(f"Extracted keyframes were all empty for {media_path}")
        return keyframes


def _sample_visual_context(
    media_path: Path,
    *,
    file_start: float,
    file_end: float,
    time_offset: float,
    frame_width: int,
    max_keyframes: int,
    src_width: int,
    src_height: int,
    include_keyframes: bool,
    ffmpeg_bin: str | None = None,
) -> VisualSamplingResult:
    """Extract 320px motion/shots and (when Gemini is active) 320px JPEG keyframes."""
    shots, shot_cuts, motion_samples = _extract_motion_and_shots_320p(
        media_path,
        file_start=file_start,
        file_end=file_end,
        time_offset=time_offset,
        frame_width=frame_width,
        src_width=src_width,
        src_height=src_height,
        ffmpeg_bin=ffmpeg_bin,
    )
    keyframes = (
        _extract_keyframes_320p(
            media_path,
            file_start=file_start,
            file_end=file_end,
            time_offset=time_offset,
            frame_width=frame_width,
            max_keyframes=max_keyframes,
            ffmpeg_bin=ffmpeg_bin,
        )
        if include_keyframes
        else []
    )
    return VisualSamplingResult(
        keyframes=keyframes,
        shots=shots,
        shot_cuts=shot_cuts,
        motion_samples=motion_samples,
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
    visual: VisualSamplingResult,
    custom_prompt: str | None,
    imported_transcript: Transcript | None,
) -> tuple[str, str]:
    """Build compact system and user prompts for Gemini multimodal visual curation."""
    cleaned_filter = _normalize_optional_text(custom_prompt)
    filter_rule = (
        f"- Apply FILTER FOCUS strictly ({cleaned_filter}); return ONLY matching moments "
        f"or `{{\"clips\": []}}` if none match.\n"
        if cleaned_filter
        else ""
    )
    system_prompt = (
        "You are a viral short-form video editor curating vertical Shorts from timestamped "
        "visual keyframes, shot cuts, and motion telemetry.\n"
        f"Select up to {target_clips} distinct non-overlapping highlights lasting "
        f"{eff_min_dur:.1f}-{eff_max_dur:.1f}s within [{eff_start:.2f}s, {eff_end:.2f}s].\n"
        "Rules:\n"
        "- Emit exact `start_sec` and `end_sec` in **source-clip seconds** inside the window.\n"
        f"{filter_rule}"
        "- Score `virality_score` (0-99) and 4 sub-scores `hook`, `flow`, `emotion`, "
        "`shareability` (0-25 each) with a 1-line `rationale`.\n"
        "- Include `hook_banner` (3-6 punchy words), `title`, `description`, `hashtags` "
        "(3-5 `#tags`), and `broll_queries` (0-2 concise stock footage search queries).\n"
        '- Return strict JSON matching: {"clips": [{"start_sec": float, "end_sec": float, '
        '"virality_score": int, "hook": int, "flow": int, "emotion": int, "shareability": int, '
        '"rationale": str, "hook_banner": str, "title": str, "description": str, '
        '"hashtags": [str], "broll_queries": [str]}]}.'
    )

    kf_times = ", ".join(f"{kf.timestamp_sec:.2f}s" for kf in visual.keyframes)
    cuts_str = (
        ", ".join(f"{cut:.2f}s" for cut in visual.shot_cuts)
        if visual.shot_cuts
        else "none detected"
    )
    if visual.motion_samples:
        peak_sample = max(visual.motion_samples, key=lambda s: s.motion_energy)
        mean_motion = sum(s.motion_energy for s in visual.motion_samples) / len(
            visual.motion_samples
        )
        motion_str = (
            f"mean_energy={mean_motion:.4f}, peak={peak_sample.motion_energy:.4f} "
            f"at {peak_sample.timestamp_sec:.2f}s"
        )
    else:
        motion_str = "unavailable"

    lines = [
        f"Source window: {eff_start:.2f}s - {eff_end:.2f}s "
        f"(analyzed duration: {eff_end - eff_start:.2f}s)",
        f"Target clip duration: {eff_min_dur:.1f}s - {eff_max_dur:.1f}s | "
        f"Target count: up to {target_clips} clips",
        f"Keyframes ({len(visual.keyframes)} frames): {kf_times}",
        f"Shot boundaries (cuts): {cuts_str}",
        f"Motion activity: {motion_str}",
    ]
    if cleaned_filter:
        lines.append(f"FILTER FOCUS: {cleaned_filter}")
    transcript_summary = _format_imported_transcript_summary(imported_transcript)
    if transcript_summary:
        lines.append(transcript_summary)
    lines.append("Analyze the attached keyframes below and respond with JSON only.")
    return system_prompt, "\n".join(lines)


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
    """Build ``contents`` and ``config`` for ``google.genai`` or compatible mocks."""
    contents: list[Any] = [{"text": user_prompt}]
    for kf in keyframes:
        contents.append({"text": f"Keyframe at {kf.timestamp_sec:.2f}s:"})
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
) -> MultimodalClipBatch:
    """Invoke injected client, lazy ``google.genai`` SDK, or Gemini v1beta REST endpoint."""
    cleaned_model = model.strip()
    if not cleaned_model or "2.5-flash" in cleaned_model.lower():
        raise MultimodalVisionError(
            "multimodal.model must specify a non-empty supported Gemini multimodal model."
        )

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

    # Lazily try google.genai if installed; otherwise call Gemini v1beta REST via httpx.post.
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
        parts.append({"text": f"Keyframe at {kf.timestamp_sec:.2f}s:"})
        parts.append(
            {
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(kf.jpeg_bytes).decode("ascii"),
                }
            }
        )

    rest_url = f"{DEFAULT_GEMINI_API_BASE}/models/{cleaned_model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_output_tokens),
            "responseMimeType": "application/json",
        },
    }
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
        http_resp.raise_for_status()
        body = http_resp.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = exc.response.text[:400] if exc.response is not None else str(exc)
        raise MultimodalVisionError(
            f"Gemini REST HTTP {status} for model '{cleaned_model}': {detail}"
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise MultimodalVisionError(
            f"Gemini REST request failed for model '{cleaned_model}': {exc}"
        ) from exc

    return _parse_multimodal_batch_response(body, cleaned_model)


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


def _batch_to_candidates(
    batch: MultimodalClipBatch,
    *,
    eff_start: float,
    eff_end: float,
    eff_max_dur: float,
    target_clips: int,
) -> list[ClipCandidate]:
    """Clamp Gemini clips cleanly inside ``[eff_start, eff_end]`` and deduplicate."""
    raw_candidates: list[ClipCandidate] = []
    for item in batch.clips:
        start = round(max(eff_start, min(eff_end, float(item.start_sec))), 3)
        end = round(max(eff_start, min(eff_end, float(item.end_sec))), 3)
        if end - start > eff_max_dur:
            end = round(min(eff_end, start + eff_max_dur), 3)
        if end - start < _MIN_CANDIDATE_SPAN_SEC:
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
            )
        )

    deduped = deduplicate_candidates(raw_candidates, max_candidates=target_clips)
    return [
        cand.model_copy(update={"curation_mode": "multimodal_vision"})
        for cand in deduped
    ]


def _score_motion_window(
    start: float,
    end: float,
    *,
    motion_samples: Sequence[MotionSample],
    shot_cuts: Sequence[float],
) -> tuple[int, int, int, int, int]:
    """Deterministically score a window by 320px motion energy and shot-boundary density."""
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

    interior_cuts = sum(1 for cut in shot_cuts if start + 0.25 < cut < end - 0.25)
    cut_rate = interior_cuts / max(1.0, span / 6.0)

    # Normalize 320px motion energy (typically ~0.005-0.12 for real action) into [0, 1].
    norm_mean = min(1.0, mean_energy / 0.06)
    norm_peak = min(1.0, peak_energy / 0.10)
    norm_hook = min(1.0, hook_energy / 0.08)
    norm_cuts = min(1.0, cut_rate)

    hook_score = min(25, max(8, int(round(10 + 9 * norm_hook + 6 * norm_cuts))))
    flow_score = min(25, max(8, int(round(10 + 8 * norm_cuts + 7 * norm_mean))))
    emotion_score = min(25, max(8, int(round(9 + 10 * norm_peak + 6 * norm_mean))))
    share_score = min(25, max(8, int(round(9 + 8 * norm_mean + 8 * norm_cuts))))
    virality = min(99, max(35, hook_score + flow_score + emotion_score + share_score))
    return virality, hook_score, flow_score, emotion_score, share_score


def _curate_by_motion_and_shots(
    *,
    eff_start: float,
    eff_end: float,
    eff_min_dur: float,
    eff_max_dur: float,
    target_clips: int,
    visual: VisualSamplingResult,
) -> list[ClipCandidate]:
    """Score sliding & shot-aligned windows purely via 320px motion + shot cuts."""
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
        # Always include trailing anchored window.
        tail_s = round(max(eff_start, eff_end - win_len), 3)
        tail_e = round(eff_end, 3)
        if tail_e - tail_s >= min(eff_min_dur, analyzed_dur) - 0.1:
            windows.add((tail_s, tail_e))

    for cut in visual.shot_cuts:
        for win_len in win_lengths:
            w_s = round(max(eff_start, min(eff_end - win_len, cut)), 3)
            w_e = round(min(eff_end, w_s + win_len), 3)
            if w_e - w_s >= min(eff_min_dur, analyzed_dur) - 0.1:
                windows.add((w_s, w_e))

    if not windows:
        windows.add((round(eff_start, 3), round(eff_end, 3)))

    raw_candidates: list[ClipCandidate] = []
    for w_s, w_e in sorted(windows):
        virality, hook_s, flow_s, emo_s, share_s = _score_motion_window(
            w_s,
            w_e,
            motion_samples=visual.motion_samples,
            shot_cuts=visual.shot_cuts,
        )
        cuts_in_win = sum(1 for c in visual.shot_cuts if w_s < c < w_e)
        rationale = (
            f"Offline visual motion score ({cuts_in_win} shot cut(s), "
            f"{w_e - w_s:.1f}s span)."
        )
        raw_candidates.append(
            ClipCandidate(
                clip_id="pending",
                start=w_s,
                end=w_e,
                hook_line="HIGH MOTION MOMENT",
                hook_banner="HIGH MOTION MOMENT",
                title=f"Visual Highlight ({w_s:.0f}s-{w_e:.0f}s)",
                description="Auto-curated from 320px visual motion energy and shot pacing.",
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
            )
        )

    deduped = deduplicate_candidates(raw_candidates, max_candidates=target_clips)
    return [
        cand.model_copy(update={"curation_mode": "visual_motion"})
        for cand in deduped
    ]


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
) -> tuple[list[ClipCandidate], CurationMode]:
    """Curate Shorts from voiceless or vision-first media via 320px FFmpeg sampling.

    Uses Gemini multimodal vision reasoning (``curation_mode="multimodal_vision"``) when
    ``cfg.gemini_api_key`` or ``multimodal_client`` is provided, failing loudly on API or
    schema errors. Falls back to pure FFmpeg 320px motion + shot-cut scoring
    (``curation_mode="visual_motion"``) ONLY when no Gemini key or client is configured.
    """
    path = Path(media_path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")
    if max_clips is not None and (
        isinstance(max_clips, bool) or not isinstance(max_clips, int) or max_clips <= 0
    ):
        raise ValueError(f"max_clips must be a positive integer, got {max_clips!r}")

    cfg = settings if settings is not None else load_settings()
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

    api_key = cfg.gemini_api_key.strip()
    use_gemini = bool(api_key) or multimodal_client is not None

    visual = _sample_visual_context(
        path,
        file_start=file_start,
        file_end=file_end,
        time_offset=time_offset,
        frame_width=int(cfg.multimodal.frame_width),
        max_keyframes=int(cfg.multimodal.max_keyframes),
        src_width=src_w,
        src_height=src_h,
        include_keyframes=use_gemini,
    )

    if use_gemini:
        system_prompt, user_prompt = _build_gemini_prompts(
            eff_start=eff_start,
            eff_end=eff_end,
            eff_min_dur=eff_min_dur,
            eff_max_dur=eff_max_dur,
            target_clips=target_clips,
            visual=visual,
            custom_prompt=custom_prompt,
            imported_transcript=imported_transcript,
        )
        batch = _invoke_gemini_multimodal(
            api_key=api_key,
            model=cfg.multimodal.model,
            temperature=float(cfg.multimodal.temperature),
            max_output_tokens=int(cfg.multimodal.max_output_tokens),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            keyframes=visual.keyframes,
            multimodal_client=multimodal_client,
        )
        candidates = _batch_to_candidates(
            batch,
            eff_start=eff_start,
            eff_end=eff_end,
            eff_max_dur=eff_max_dur,
            target_clips=target_clips,
        )
        return candidates, "multimodal_vision"

    candidates = _curate_by_motion_and_shots(
        eff_start=eff_start,
        eff_end=eff_end,
        eff_min_dur=eff_min_dur,
        eff_max_dur=eff_max_dur,
        target_clips=target_clips,
        visual=visual,
    )
    return candidates, "visual_motion"


__all__ = [
    "DEFAULT_GEMINI_API_BASE",
    "DEFAULT_GEMINI_TIMEOUT_SEC",
    "DEFAULT_SCENE_THRESHOLD",
    "MotionSample",
    "MultimodalClipBatch",
    "MultimodalClipItem",
    "MultimodalVisionError",
    "SampledKeyframe",
    "VisualSamplingResult",
    "curate_visual_shorts",
]
