"""Pure-Python FCPXML v1.10 timeline exporter for DaVinci Resolve and Premiere Pro.

Generates valid FCPXML ``v1.10`` documents using frame-quantized rational
timestamps (``fractions.Fraction``), cross-platform ``Path.resolve().as_uri()``
media references, post-jump-cut ``KeepInterval`` spine clips, and ``<marker>``
annotations for Hook Banner, B-Roll cues, and caption phrase groups.
"""

from __future__ import annotations

import math
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from src.ass_builder import chunk_words
from src.contracts import AspectRatio, BRollCue, ClipCandidate, KeepInterval, WordToken

FCPXML_VERSION = "1.10"
DEFAULT_FPS = 30
DEFAULT_HOOK_DURATION_SEC = 2.5

_ASPECT_DIMENSIONS: dict[AspectRatio, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "16:9": (1920, 1080),
}


class FCPXMLExportError(ValueError):
    """Raised when FCPXML export inputs are missing or invalid."""


def _resolve_frame_base(fps: int | float = DEFAULT_FPS) -> tuple[int, int]:
    """Return rational ``(frame_num, frame_den)`` for FCPXML ``frameDuration``."""
    val = float(fps)
    if not math.isfinite(val) or val <= 0.0:
        raise FCPXMLExportError(f"fps must be finite and > 0, got {fps!r}")

    if abs(val - round(val)) < 1e-6:
        fps_int = int(round(val))
        return 100, fps_int * 100

    for ntsc_rate, base in (
        (23.976, (1001, 24000)),
        (29.97, (1001, 30000)),
        (59.94, (1001, 60000)),
    ):
        if abs(val - ntsc_rate) < 0.01:
            return base

    frac = Fraction(1, 1) / Fraction(str(val)).limit_denominator(10000)
    return frac.numerator, frac.denominator


def frame_duration_for_fps(fps: int | float = DEFAULT_FPS) -> Fraction:
    """Return exact rational frame duration ``Fraction`` for ``fps``."""
    num, den = _resolve_frame_base(fps)
    return Fraction(num, den)


def format_frame_duration(fps: int | float = DEFAULT_FPS) -> str:
    """Format FCPXML ``frameDuration`` attribute string (e.g. ``'100/3000s'`` at 30fps)."""
    num, den = _resolve_frame_base(fps)
    return f"{num}/{den}s"


def quantize_frames(
    seconds: float,
    fps: int | float = DEFAULT_FPS,
    *,
    min_frames: int = 0,
) -> int:
    """Quantize non-negative seconds onto the exact integer frame grid."""
    val = float(seconds)
    if not math.isfinite(val):
        raise FCPXMLExportError(f"Timestamp must be finite, got {seconds!r}")
    num, den = _resolve_frame_base(fps)
    sec_frac = Fraction(str(round(max(0.0, val), 9)))
    frames = int(round(sec_frac * den / num))
    return max(min_frames, frames)


def frames_to_fcpxml_time(frames: int, fps: int | float = DEFAULT_FPS) -> str:
    """Format a non-negative frame count as an FCPXML rational time string."""
    if frames <= 0:
        return "0s"
    num, den = _resolve_frame_base(fps)
    return f"{frames * num}/{den}s"


def format_rational_time(
    seconds: float,
    fps: int | float = DEFAULT_FPS,
    *,
    min_frames: int = 0,
) -> str:
    """Quantize ``seconds`` to ``fps`` frame grid and format as FCPXML rational ``'...s'``."""
    frames = quantize_frames(seconds, fps, min_frames=min_frames)
    return frames_to_fcpxml_time(frames, fps)


def _resolve_media_uri(
    source_path: Path | str,
    source_url: str = "",
) -> tuple[str, str]:
    raw_path = str(source_path or "").strip()
    if raw_path:
        resolved = Path(raw_path).resolve()
        return resolved.as_uri(), resolved.name or "media.mp4"

    cleaned_url = str(source_url or "").strip()
    if cleaned_url:
        return cleaned_url, "source_media"

    raise FCPXMLExportError("source_path is required to generate an FCPXML media URI.")


def _resolve_keep_spans(
    clip: ClipCandidate,
    keep_intervals: Sequence[KeepInterval],
) -> list[KeepInterval]:
    raw = list(keep_intervals) if keep_intervals else list(clip.keep_intervals)
    if not raw and clip.end > clip.start:
        raw = [KeepInterval(start=clip.start, end=clip.end)]
    valid = sorted(
        (seg for seg in raw if seg.end > seg.start),
        key=lambda seg: (seg.start, seg.end),
    )
    if not valid:
        raise FCPXMLExportError(
            f"Clip {clip.clip_id!r} has no positive-duration KeepInterval spans to export."
        )
    return valid


def _format_fps_name_suffix(fps: int | float) -> str:
    val = float(fps)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.3f}".rstrip("0").rstrip(".")


def _quantize_marker_span(
    ov_start: float,
    ov_end: float,
    start_f: int,
    end_f: int,
    fps: int | float,
) -> tuple[int, int]:
    """Quantize an overlapping marker span inside ``[start_f, end_f]``."""
    raw_start_f = quantize_frames(ov_start, fps, min_frames=start_f)
    m_start_f = min(end_f - 1, max(start_f, raw_start_f))
    m_end_f = min(end_f, quantize_frames(ov_end, fps, min_frames=m_start_f + 1))
    return m_start_f, max(1, m_end_f - m_start_f)


def build_fcpxml_document(
    clip: ClipCandidate,
    *,
    source_path: Path | str = "",
    source_url: str = "",
    keep_intervals: Sequence[KeepInterval] = (),
    words: Sequence[WordToken] = (),
    broll_cues: Sequence[BRollCue] = (),
    aspect_ratio: AspectRatio | None = None,
    fps: int | float = DEFAULT_FPS,
    project_name: str | None = None,
    event_name: str = "Zelara Forge",
    source_width: int | None = None,
    source_height: int | None = None,
    source_duration_sec: float | None = None,
    hook_duration_sec: float = DEFAULT_HOOK_DURATION_SEC,
    has_audio: bool = True,
) -> str:
    """Build a complete FCPXML ``v1.10`` XML string for ``clip``."""
    target_aspect: AspectRatio = aspect_ratio or clip.aspect_ratio
    if target_aspect not in _ASPECT_DIMENSIONS:
        supported = ", ".join(sorted(_ASPECT_DIMENSIONS))
        raise FCPXMLExportError(
            f"Unsupported aspect_ratio {target_aspect!r}; expected one of: {supported}"
        )

    seq_w, seq_h = _ASPECT_DIMENSIONS[target_aspect]
    frame_dur_str = format_frame_duration(fps)
    fps_suffix = _format_fps_name_suffix(fps)

    media_uri, asset_name = _resolve_media_uri(source_path, source_url=source_url)
    kept_spans = _resolve_keep_spans(clip, keep_intervals)
    eff_words = list(words) if words else list(clip.words)
    eff_cues = list(broll_cues) if broll_cues else list(clip.broll_cues)

    # Quantize every kept interval onto exact rational frames so spine offsets never drift.
    quantized_spans: list[tuple[KeepInterval, int, int, int, int]] = []
    offset_frames = 0
    max_source_end_frames = 0
    for seg in kept_spans:
        start_f = quantize_frames(seg.start, fps, min_frames=0)
        end_f = quantize_frames(seg.end, fps, min_frames=start_f + 1)
        dur_f = end_f - start_f
        quantized_spans.append((seg, start_f, end_f, dur_f, offset_frames))
        offset_frames += dur_f
        max_source_end_frames = max(max_source_end_frames, end_f)

    total_seq_frames = offset_frames
    asset_dur_frames = max(
        max_source_end_frames,
        quantize_frames(source_duration_sec, fps, min_frames=1)
        if source_duration_sec is not None and source_duration_sec > 0.0
        else max_source_end_frames,
    )

    root = ET.Element("fcpxml", {"version": FCPXML_VERSION})
    resources = ET.SubElement(root, "resources")

    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{seq_w}x{seq_h}p{fps_suffix}",
            "frameDuration": frame_dur_str,
            "width": str(seq_w),
            "height": str(seq_h),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    asset_format_id = "r1"
    if (
        source_width is not None
        and source_height is not None
        and source_width > 0
        and source_height > 0
        and (source_width != seq_w or source_height != seq_h)
    ):
        asset_format_id = "r3"
        ET.SubElement(
            resources,
            "format",
            {
                "id": asset_format_id,
                "name": f"FFVideoFormat{source_width}x{source_height}p{fps_suffix}",
                "frameDuration": frame_dur_str,
                "width": str(source_width),
                "height": str(source_height),
                "colorSpace": "1-1-1 (Rec. 709)",
            },
        )

    asset_uid = uuid.uuid5(uuid.NAMESPACE_URL, media_uri).hex.upper()
    asset_attrs: dict[str, str] = {
        "id": "r2",
        "name": asset_name,
        "uid": asset_uid,
        "start": "0s",
        "duration": frames_to_fcpxml_time(asset_dur_frames, fps),
        "hasVideo": "1",
        "format": asset_format_id,
    }
    if has_audio:
        asset_attrs.update(
            {
                "hasAudio": "1",
                "audioSources": "1",
                "audioChannels": "2",
                "audioRate": "48000",
            }
        )
    asset_el = ET.SubElement(resources, "asset", asset_attrs)
    ET.SubElement(
        asset_el,
        "media-rep",
        {
            "kind": "original-media",
            "src": media_uri,
        },
    )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", {"name": event_name.strip() or "Zelara Forge"})
    resolved_project_name = (project_name or clip.title or clip.clip_id or "Zelara Clip").strip()
    project = ET.SubElement(event, "project", {"name": resolved_project_name})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": frames_to_fcpxml_time(total_seq_frames, fps),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    caption_chunks = chunk_words(eff_words, uppercase=False) if eff_words else []
    hook_text = (clip.hook_banner or clip.hook_line or "").strip()
    hook_frames_desired = max(1, quantize_frames(max(0.1, hook_duration_sec), fps, min_frames=1))

    clip_display_name = (clip.title or clip.clip_id or asset_name).strip()
    multi_span = len(quantized_spans) > 1
    for span_idx, (seg, start_f, end_f, dur_f, off_f) in enumerate(quantized_spans):
        span_name = f"{clip_display_name}_{span_idx + 1}" if multi_span else clip_display_name
        clip_el = ET.SubElement(
            spine,
            "asset-clip",
            {
                "ref": "r2",
                "offset": frames_to_fcpxml_time(off_f, fps),
                "name": span_name,
                "start": frames_to_fcpxml_time(start_f, fps),
                "duration": frames_to_fcpxml_time(dur_f, fps),
                "format": asset_format_id,
                "tcFormat": "NDF",
            },
        )

        markers: list[tuple[int, int, int, str, str | None]] = []

        if span_idx == 0 and hook_text:
            m_dur_f = min(dur_f, hook_frames_desired)
            markers.append((start_f, 0, m_dur_f, f"Hook: {hook_text}", None))

        for cue in eff_cues:
            if cue.end <= seg.start or cue.start >= seg.end:
                continue
            ov_start = max(seg.start, cue.start)
            ov_end = min(seg.end, cue.end)
            if ov_end <= ov_start:
                continue
            m_start_f, m_dur_f = _quantize_marker_span(ov_start, ov_end, start_f, end_f, fps)
            markers.append(
                (
                    m_start_f,
                    1,
                    m_dur_f,
                    f"B-Roll: {cue.query.strip()}",
                    f"opacity={cue.opacity:.2f}",
                )
            )

        for chunk in caption_chunks:
            if chunk.end <= seg.start or chunk.start >= seg.end:
                continue
            ov_start = max(seg.start, chunk.start)
            ov_end = min(seg.end, chunk.end)
            if ov_end <= ov_start:
                continue
            m_start_f, m_dur_f = _quantize_marker_span(ov_start, ov_end, start_f, end_f, fps)
            markers.append((m_start_f, 2, m_dur_f, f"Caption: {chunk.text}", None))

        markers.sort(key=lambda item: (item[0], item[1], item[3]))
        for m_start_f, _, m_dur_f, value, note in markers:
            marker_attrs = {
                "start": frames_to_fcpxml_time(m_start_f, fps),
                "duration": frames_to_fcpxml_time(m_dur_f, fps),
                "value": value,
            }
            if note:
                marker_attrs["note"] = note
            ET.SubElement(clip_el, "marker", marker_attrs)

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{xml_body}\n'


def export_fcpxml(
    clip: ClipCandidate,
    output_path: Path | str,
    *,
    source_path: Path | str = "",
    source_url: str = "",
    keep_intervals: Sequence[KeepInterval] = (),
    words: Sequence[WordToken] = (),
    broll_cues: Sequence[BRollCue] = (),
    aspect_ratio: AspectRatio | None = None,
    fps: int | float = DEFAULT_FPS,
    project_name: str | None = None,
    event_name: str = "Zelara Forge",
    source_width: int | None = None,
    source_height: int | None = None,
    source_duration_sec: float | None = None,
    hook_duration_sec: float = DEFAULT_HOOK_DURATION_SEC,
    has_audio: bool = True,
) -> Path:
    """Write FCPXML ``v1.10`` timeline to ``output_path`` and return the resolved path."""
    xml_text = build_fcpxml_document(
        clip,
        source_path=source_path,
        source_url=source_url,
        keep_intervals=keep_intervals,
        words=words,
        broll_cues=broll_cues,
        aspect_ratio=aspect_ratio,
        fps=fps,
        project_name=project_name,
        event_name=event_name,
        source_width=source_width,
        source_height=source_height,
        source_duration_sec=source_duration_sec,
        hook_duration_sec=hook_duration_sec,
        has_audio=has_audio,
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(xml_text, encoding="utf-8", newline="\n")
    return target


__all__ = [
    "DEFAULT_FPS",
    "DEFAULT_HOOK_DURATION_SEC",
    "FCPXMLExportError",
    "FCPXML_VERSION",
    "build_fcpxml_document",
    "export_fcpxml",
    "format_frame_duration",
    "format_rational_time",
    "frame_duration_for_fps",
    "frames_to_fcpxml_time",
    "quantize_frames",
]
