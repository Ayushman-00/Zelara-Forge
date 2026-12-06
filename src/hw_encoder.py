"""Hardware H.264 encoder probing via 1-frame FFmpeg null-mux verification."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import AppSettings, RenderConfig
from src.ffmpeg_utils import resolve_ffmpeg_binary

HARDWARE_ENCODER_ORDER: tuple[str, ...] = (
    "h264_nvenc",
    "h264_qsv",
    "h264_amf",
    "h264_videotoolbox",
)
SOFTWARE_ENCODER = "libx264"
DEFAULT_PROBE_TIMEOUT_SEC = 15.0


class EncoderSelection(BaseModel):
    """Immutable H.264 encoder selection and FFmpeg output arguments."""

    model_config = ConfigDict(frozen=True)

    codec: str
    is_hardware: bool
    output_args: list[str]
    probed_encoders: list[str] = Field(default_factory=list)


def _build_output_args(
    codec: str,
    *,
    is_hardware: bool,
    preset: str,
    crf: int,
    threads: int,
) -> list[str]:
    if is_hardware:
        return ["-c:v", codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    return [
        "-c:v",
        codec,
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-threads",
        str(threads),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]


def is_encoder_usable(
    encoder: str,
    *,
    ffmpeg_bin: str | None = None,
    timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
) -> bool:
    """Validate ``encoder`` with a real 1-frame FFmpeg null-mux probe using ``os.devnull``."""
    cleaned = encoder.strip()
    if not cleaned:
        return False

    resolved_ffmpeg = resolve_ffmpeg_binary(explicit=ffmpeg_bin)
    cmd = [
        resolved_ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1",
        "-frames:v",
        "1",
        "-c:v",
        cleaned,
        "-f",
        "null",
        os.devnull,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False

    return proc.returncode == 0


def probe_h264_encoder(
    *,
    ffmpeg_bin: str | None = None,
    render_config: RenderConfig | None = None,
    settings: AppSettings | None = None,
    preset: str | None = None,
    crf: int | None = None,
    threads: int | None = None,
    timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
    candidates: Sequence[str] = HARDWARE_ENCODER_ORDER,
) -> EncoderSelection:
    """Probe hardware H.264 encoders in strict priority order, falling back to ``libx264``."""
    r_cfg = render_config or (settings.render if settings is not None else RenderConfig())
    resolved_preset = preset if preset is not None else r_cfg.cpu_preset
    resolved_crf = crf if crf is not None else r_cfg.crf
    resolved_threads = threads if threads is not None else r_cfg.cpu_threads
    resolved_ffmpeg = resolve_ffmpeg_binary(explicit=ffmpeg_bin)

    probed: list[str] = []
    for candidate in candidates:
        probed.append(candidate)
        if is_encoder_usable(
            candidate,
            ffmpeg_bin=resolved_ffmpeg,
            timeout_sec=timeout_sec,
        ):
            return EncoderSelection(
                codec=candidate,
                is_hardware=True,
                output_args=_build_output_args(
                    candidate,
                    is_hardware=True,
                    preset=resolved_preset,
                    crf=resolved_crf,
                    threads=resolved_threads,
                ),
                probed_encoders=probed,
            )

    return EncoderSelection(
        codec=SOFTWARE_ENCODER,
        is_hardware=False,
        output_args=_build_output_args(
            SOFTWARE_ENCODER,
            is_hardware=False,
            preset=resolved_preset,
            crf=resolved_crf,
            threads=resolved_threads,
        ),
        probed_encoders=probed,
    )


__all__ = [
    "DEFAULT_PROBE_TIMEOUT_SEC",
    "EncoderSelection",
    "HARDWARE_ENCODER_ORDER",
    "SOFTWARE_ENCODER",
    "is_encoder_usable",
    "probe_h264_encoder",
]
