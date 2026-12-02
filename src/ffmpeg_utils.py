"""FFmpeg/FFprobe binary resolution, Windows filtergraph path escaping, and crop math helpers."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

_MIN_EVEN_DIM = 2


def resolve_binary(name: str, explicit: str | None = None) -> str:
    """Resolve an external executable from ``explicit``, PATH, or the active env Scripts dir."""
    if explicit is not None:
        cleaned = explicit.strip()
        if cleaned:
            return cleaned

    found = shutil.which(name)
    if found:
        return found

    exe_dir = Path(sys.executable).resolve().parent
    for candidate_name in (f"{name}.exe", name):
        candidate = exe_dir / candidate_name
        if candidate.is_file():
            return str(candidate)

    return name


def resolve_ffmpeg_binary(explicit: str | None = None) -> str:
    """Resolve the ``ffmpeg`` executable path consistently with ``src.ingest``."""
    return resolve_binary("ffmpeg", explicit=explicit)


def resolve_ffprobe_binary(explicit: str | None = None) -> str:
    """Resolve the ``ffprobe`` executable path consistently with ``src.ingest``."""
    return resolve_binary("ffprobe", explicit=explicit)


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a filesystem path for FFmpeg filter options (``sendcmd=f=...``, ``ass=...``).

    Normalizes Windows backslashes to forward slashes, escapes colons (``\\:``),
    escapes embedded single quotes, and wraps the value in single quotes so
    Windows drive letters (``D:\\``), spaces, commas, semicolons, and brackets
    survive FFmpeg's two-stage filtergraph option parser cleanly.
    """
    raw = str(path).strip()
    if not raw:
        raise ValueError("path must be a non-empty filesystem path.")

    normalized = raw.replace("\\", "/")
    # Inside FFmpeg filtergraph single quotes `'...'`, backslashes are preserved for
    # the filter's second-level option parser (`av_opt_set_from_string`), which splits
    # on `:` and strips `'`. Escape `:` as `\:` and literal `'` via `'\\\''`
    # (close quote, `\\` -> `\` + `\'` -> `'` for level 1 producing `\'` for level 2, reopen `'`).
    escaped = normalized.replace(":", r"\:").replace("'", r"'\\\''")
    return f"'{escaped}'"


def ensure_even(value: int | float, *, minimum: int = _MIN_EVEN_DIM) -> int:
    """Round ``value`` to the nearest even integer >= ``minimum`` (which must be even >= 2)."""
    if not math.isfinite(float(value)):
        raise ValueError(f"value must be finite, got {value}")
    min_even = max(2, minimum if minimum % 2 == 0 else minimum + 1)
    rounded = int(round(float(value) / 2.0)) * 2
    return max(min_even, rounded)


def compute_scaled_width(
    source_width: int,
    source_height: int,
    target_height: int,
) -> int:
    """Compute the even pixel width produced by FFmpeg ``scale=-2:<target_height>``."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError(
            f"source dimensions must be > 0, got {source_width}x{source_height}"
        )
    if target_height <= 0:
        raise ValueError(f"target_height must be > 0, got {target_height}")

    raw_width = (source_width * target_height) / source_height
    return ensure_even(raw_width, minimum=_MIN_EVEN_DIM)


def compute_scaled_height(
    source_width: int,
    source_height: int,
    target_width: int,
) -> int:
    """Compute the even pixel height produced by FFmpeg ``scale=<target_width>:-2``."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError(
            f"source dimensions must be > 0, got {source_width}x{source_height}"
        )
    if target_width <= 0:
        raise ValueError(f"target_width must be > 0, got {target_width}")

    raw_height = (target_width * source_height) / source_width
    return ensure_even(raw_height, minimum=_MIN_EVEN_DIM)


def compute_vertical_crop_width(
    scaled_height: int,
    *,
    aspect_num: int = 9,
    aspect_den: int = 16,
) -> int:
    """Compute constant crop width matching FFmpeg ``crop=w=ih*<num>/<den>:h=ih``."""
    if scaled_height <= 0:
        raise ValueError(f"scaled_height must be > 0, got {scaled_height}")
    if aspect_num <= 0 or aspect_den <= 0:
        raise ValueError(f"aspect ratio must be > 0, got {aspect_num}/{aspect_den}")

    return max(2, int(round((scaled_height * aspect_num) / aspect_den)))


def clamp_crop_x(
    x_px: float,
    scaled_width: int,
    crop_width: int,
) -> int:
    """Clamp horizontal crop offset ``x_px`` into ``[0, max(0, scaled_width - crop_width)]``."""
    if not math.isfinite(float(x_px)):
        raise ValueError(f"x_px must be finite, got {x_px}")
    if scaled_width <= 0 or crop_width <= 0:
        raise ValueError(
            f"scaled_width and crop_width must be > 0, got {scaled_width}, {crop_width}"
        )

    max_x = max(0, scaled_width - crop_width)
    rounded = int(round(float(x_px)))
    return max(0, min(max_x, rounded))


def center_x_to_crop_x(
    center_x: float,
    scaled_width: int,
    crop_width: int,
) -> int:
    """Map normalized ``center_x`` in ``[0.0, 1.0]`` to a clamped pixel crop ``x`` offset."""
    if not math.isfinite(center_x):
        raise ValueError(f"center_x must be finite, got {center_x}")
    clamped_center = max(0.0, min(1.0, float(center_x)))
    raw_x = clamped_center * scaled_width - (crop_width / 2.0)
    return clamp_crop_x(raw_x, scaled_width, crop_width)


__all__ = [
    "center_x_to_crop_x",
    "clamp_crop_x",
    "compute_scaled_height",
    "compute_scaled_width",
    "compute_vertical_crop_width",
    "ensure_even",
    "escape_ffmpeg_filter_path",
    "resolve_binary",
    "resolve_ffmpeg_binary",
    "resolve_ffprobe_binary",
]
