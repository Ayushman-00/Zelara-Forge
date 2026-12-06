"""Free Pixabay Video API stock B-roll search, 24h atomic caching, and cue resolution."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.config import AppSettings, BRollConfig
from src.contracts import BRollCue

logger = logging.getLogger(__name__)

PIXABAY_VIDEO_SEARCH_URL = "https://pixabay.com/api/videos/"
DEFAULT_CACHE_TTL_SEC = 86400
_PIXABAY_TIERS: tuple[str, ...] = ("large", "medium", "small", "tiny")
_PIXABAY_TIER_ORDER: dict[str, int] = {name: idx for idx, name in enumerate(_PIXABAY_TIERS)}
_TARGET_DIMENSIONS: dict[Literal["portrait", "landscape", "square"], tuple[int, int]] = {
    "portrait": (1080, 1920),
    "landscape": (1920, 1080),
    "square": (1080, 1080),
}
_PIXABAY_KEY_QUERY_RE = re.compile(r"(?<![A-Za-z0-9_])key=[^&\s'\"]+")
_PIXABAY_KEY_PRESERVE_PRINTF_RE = re.compile(r"(?<![A-Za-z0-9_])key=(?!%)[^&\s'\"]+")
_PIXABAY_KEY_UNREDACTED_RE = re.compile(
    r"(?<![A-Za-z0-9_])key=(?!\*\*\*(?:[&\s'\"]|$))[^&\s'\"]+"
)
_HTTPX_REDACTED_LOGGERS: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)


class BRollError(RuntimeError):
    """Raised when Pixabay B-roll search or download fails."""


class PixabayVideoAsset(BaseModel):
    """Selected video stream candidate returned from Pixabay Video API."""

    model_config = ConfigDict(frozen=True)

    video_id: int = Field(default=0, ge=0)
    url: str
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    file_type: str = "video/mp4"
    tier: str = ""
    size_bytes: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    page_url: str = ""
    query: str = ""


def _resolve_broll_config(
    broll_config: BRollConfig | None,
    settings: AppSettings | None,
) -> BRollConfig:
    if broll_config is not None:
        return broll_config
    if settings is not None:
        return settings.broll
    return BRollConfig()


def _resolve_pixabay_api_key(
    api_key: str | None = None,
    settings: AppSettings | None = None,
) -> str:
    """Resolve PIXABAY_API_KEY from explicit arg, AppSettings, or os.environ."""
    if api_key is not None:
        return api_key.strip()
    if settings is not None:
        cleaned = settings.pixabay_api_key.strip()
        if cleaned:
            return cleaned
        if "pixabay_api_key" in settings.model_fields_set:
            return ""
    return os.environ.get("PIXABAY_API_KEY", "").strip()


def _resolve_cache_dir(
    cache_dir: Path | str | None,
    broll_config: BRollConfig,
    settings: AppSettings | None,
) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    if settings is not None:
        return settings.resolve_path(broll_config.cache_dir)
    return broll_config.cache_dir


def _resolve_cache_ttl_sec(
    cache_ttl_sec: float | None,
    broll_config: BRollConfig,
) -> float:
    raw = float(cache_ttl_sec) if cache_ttl_sec is not None else float(broll_config.cache_ttl_sec)
    if not math.isfinite(raw):
        return float(DEFAULT_CACHE_TTL_SEC)
    # Pixabay API terms require caching search responses and media for at least 24 hours.
    return max(float(DEFAULT_CACHE_TTL_SEC), raw)


def _scrub_pixabay_key_text(text: str, *, preserve_printf: bool = False) -> str:
    """Scrub Pixabay ``key=...`` query parameter secrets from log/error text."""
    if "key=" not in text:
        return text
    pattern = _PIXABAY_KEY_PRESERVE_PRINTF_RE if preserve_printf else _PIXABAY_KEY_QUERY_RE
    return pattern.sub("key=***", text)


def _sanitize_error_text(text: str, secret: str = "") -> str:
    """Redact Pixabay API key parameters from error text before logging or raising."""
    sanitized = _scrub_pixabay_key_text(text)
    if secret:
        sanitized = sanitized.replace(secret, "***")
    return sanitized


def _scrub_log_arg(arg: Any) -> Any:
    """Redact ``key=`` secrets inside log args without stringifying numeric values."""
    if isinstance(arg, str):
        return _scrub_pixabay_key_text(arg)
    if arg is None or isinstance(arg, (bool, int, float)):
        return arg
    if isinstance(arg, Mapping):
        return {k: _scrub_log_arg(v) for k, v in arg.items()}
    if isinstance(arg, tuple):
        return tuple(_scrub_log_arg(item) for item in arg)
    try:
        text = str(arg)
    except Exception:
        return arg
    if "key=" in text:
        return _scrub_pixabay_key_text(text)
    return arg


class _PixabayKeyRedactingFilter(logging.Filter):
    """Idempotent log filter that scrubs Pixabay ``key=...`` secrets from HTTP logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        has_args = bool(record.args)
        if isinstance(record.msg, str):
            record.msg = _scrub_pixabay_key_text(record.msg, preserve_printf=has_args)
        elif record.msg is not None and not isinstance(record.msg, (bool, int, float)):
            try:
                msg_text = str(record.msg)
            except Exception:
                msg_text = ""
            if "key=" in msg_text:
                record.msg = _scrub_pixabay_key_text(msg_text, preserve_printf=has_args)

        if isinstance(record.args, tuple):
            record.args = tuple(_scrub_log_arg(arg) for arg in record.args)
        elif isinstance(record.args, Mapping):
            record.args = {k: _scrub_log_arg(v) for k, v in record.args.items()}

        try:
            formatted = record.getMessage()
        except Exception:
            return True

        if _PIXABAY_KEY_UNREDACTED_RE.search(formatted):
            record.msg = _scrub_pixabay_key_text(formatted)
            record.args = None
        return True


_PIXABAY_KEY_LOG_FILTER = _PixabayKeyRedactingFilter()


def _ensure_pixabay_log_redaction() -> None:
    """Attach ``_PixabayKeyRedactingFilter`` idempotently to httpx/httpcore loggers."""
    for logger_name in _HTTPX_REDACTED_LOGGERS:
        target_logger = logging.getLogger(logger_name)
        if not any(isinstance(f, _PixabayKeyRedactingFilter) for f in target_logger.filters):
            target_logger.addFilter(_PIXABAY_KEY_LOG_FILTER)


_ensure_pixabay_log_redaction()


def _parse_non_negative_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _parse_non_negative_float(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) and parsed > 0.0 else 0.0


def _matches_orientation(
    width: int,
    height: int,
    orientation: Literal["portrait", "landscape", "square"],
) -> tuple[bool, bool]:
    """Return ``(loose_match, strict_match)`` for ``width`` and ``height``."""
    if width <= 0 or height <= 0:
        return (False, False)
    if orientation == "portrait":
        return (height >= width, height > width)
    if orientation == "landscape":
        return (width >= height, width > height)
    tolerance = 0.1 * max(width, height)
    return (abs(width - height) <= tolerance, width == height)


def _url_mp4_rank(url: str) -> int:
    path_lower = urlsplit(url).path.lower()
    if path_lower.endswith(".mp4"):
        return 0
    if "." not in Path(path_lower).name:
        return 1
    return 2


def _file_type_from_url(url: str) -> str:
    path_lower = urlsplit(url).path.lower()
    if path_lower.endswith(".webm"):
        return "video/webm"
    if path_lower.endswith(".mov"):
        return "video/quicktime"
    return "video/mp4"


def _video_entry_rank(
    tier_name: str,
    entry: dict[str, Any],
    orientation: Literal["portrait", "landscape", "square"],
) -> tuple[Any, ...]:
    """Rank Pixabay ``videos`` tier entries so best MP4 in target orientation sorts lowest."""
    url = str(entry.get("url") or "").strip()
    not_mp4 = _url_mp4_rank(url)

    width = _parse_non_negative_int(entry.get("width"))
    height = _parse_non_negative_int(entry.get("height"))
    loose_orient, strict_orient = _matches_orientation(width, height, orientation)
    missing_dims = 0 if (width > 0 and height > 0) else 1

    tier_key = tier_name.strip().lower()
    # Prefer large/medium HD tiers; fall back to small/tiny only when large/medium are unavailable.
    not_primary_tier = 0 if tier_key in {"large", "medium"} else 1
    tier_rank = _PIXABAY_TIER_ORDER.get(tier_key, 99)

    target_w, target_h = _TARGET_DIMENSIONS[orientation]
    not_hd = 0 if (min(width, height) >= 720) else 1
    dist = (
        abs(width - target_w) + abs(height - target_h)
        if (width > 0 and height > 0)
        else 10**9
    )
    oversized = 0 if (width <= target_w and height <= target_h) else 1

    return (
        not_mp4,
        0 if loose_orient else 1,
        0 if strict_orient else 1,
        not_primary_tier,
        missing_dims,
        not_hd,
        dist,
        oversized,
        tier_rank,
        -(width * height),
    )


def _select_best_video_entry(
    hit: dict[str, Any],
    orientation: Literal["portrait", "landscape", "square"],
) -> tuple[str, dict[str, Any]] | None:
    """Select the optimal downloadable video tier entry from a Pixabay hit object."""
    raw_videos = hit.get("videos")
    if not isinstance(raw_videos, dict):
        return None

    valid_entries = [
        (str(tier_name), entry)
        for tier_name, entry in raw_videos.items()
        if isinstance(entry, dict)
        and isinstance(entry.get("url"), str)
        and entry["url"].strip()
    ]
    if not valid_entries:
        return None

    return min(
        valid_entries,
        key=lambda pair: _video_entry_rank(pair[0], pair[1], orientation),
    )


def _asset_from_hit_dict(
    hit: dict[str, Any],
    *,
    orientation: Literal["portrait", "landscape", "square"],
    query: str,
) -> PixabayVideoAsset | None:
    selected = _select_best_video_entry(hit, orientation)
    if selected is None:
        return None
    tier_name, best_entry = selected
    url = str(best_entry["url"]).strip()

    return PixabayVideoAsset(
        video_id=_parse_non_negative_int(hit.get("id")),
        url=url,
        width=_parse_non_negative_int(best_entry.get("width")),
        height=_parse_non_negative_int(best_entry.get("height")),
        file_type=_file_type_from_url(url),
        tier=tier_name.strip().lower(),
        size_bytes=_parse_non_negative_int(best_entry.get("size")),
        duration_sec=_parse_non_negative_float(hit.get("duration")),
        page_url=str(hit.get("pageURL") or "").strip(),
        query=query,
    )


def _search_cache_path(
    cache_dir: Path,
    *,
    query: str,
    orientation: Literal["portrait", "landscape", "square"],
    per_page: int,
) -> Path:
    key_payload = json.dumps(
        {
            "q": query.casefold(),
            "orientation": orientation,
            "per_page": per_page,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
    return cache_dir / "search_cache" / f"{digest}.json"


def _read_search_cache(cache_file: Path, ttl_sec: float) -> dict[str, Any] | None:
    if not cache_file.is_file():
        return None
    try:
        stat = cache_file.stat()
        if stat.st_size <= 0:
            return None
        now = time.time()
        if (now - stat.st_mtime) >= ttl_sec:
            return None
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    if not isinstance(raw, dict):
        return None
    cached_at = raw.get("cached_at")
    if isinstance(cached_at, bool) or not isinstance(cached_at, (int, float)):
        return None
    if not math.isfinite(float(cached_at)) or (now - float(cached_at)) >= ttl_sec:
        return None
    payload = raw.get("payload")
    return payload if isinstance(payload, dict) else None


def _write_search_cache(
    cache_file: Path,
    *,
    query: str,
    orientation: Literal["portrait", "landscape", "square"],
    per_page: int,
    payload: dict[str, Any],
) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "cached_at": time.time(),
        "query": query,
        "orientation": orientation,
        "per_page": per_page,
        "payload": payload,
    }
    serialized = json.dumps(envelope, ensure_ascii=False)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_file.parent,
            prefix=f".{cache_file.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
        os.replace(tmp_path, cache_file)
        tmp_path = None
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        logger.warning("Failed to write B-roll search cache %s: %s", cache_file, exc)


def search_pixabay_videos(
    query: str,
    *,
    api_key: str | None = None,
    settings: AppSettings | None = None,
    broll_config: BRollConfig | None = None,
    cache_dir: Path | str | None = None,
    cache_ttl_sec: float | None = None,
    orientation: Literal["portrait", "landscape", "square"] | None = None,
    per_page: int | None = None,
    timeout_sec: float | None = None,
    client: httpx.Client | None = None,
) -> list[PixabayVideoAsset]:
    """Search Pixabay Video API for stock B-roll matching ``query`` with 24h JSON cache.

    Returns ``[]`` with zero HTTP requests when ``broll.enabled`` is ``False``,
    ``PIXABAY_API_KEY`` is unset/empty, or ``query`` is blank.
    """
    cfg = _resolve_broll_config(broll_config, settings)
    if not cfg.enabled:
        return []

    resolved_key = _resolve_pixabay_api_key(api_key=api_key, settings=settings)
    if not resolved_key:
        return []

    cleaned_query = " ".join(query.split())
    if not cleaned_query:
        return []

    resolved_orientation = orientation or cfg.orientation
    raw_per_page = per_page if per_page is not None else cfg.per_page
    resolved_per_page = max(3, min(200, raw_per_page))
    resolved_timeout = timeout_sec if timeout_sec is not None else cfg.timeout_sec
    resolved_ttl = _resolve_cache_ttl_sec(cache_ttl_sec, cfg)
    target_dir = _resolve_cache_dir(cache_dir, cfg, settings)

    cache_file = _search_cache_path(
        target_dir,
        query=cleaned_query,
        orientation=resolved_orientation,
        per_page=resolved_per_page,
    )
    payload = _read_search_cache(cache_file, resolved_ttl)

    if payload is None:
        params: dict[str, str | int] = {
            "key": resolved_key,
            "q": cleaned_query,
            "video_type": "all",
            "safesearch": "true",
            "per_page": resolved_per_page,
        }

        def _query_with(http_client: httpx.Client) -> dict[str, Any]:
            _ensure_pixabay_log_redaction()
            response = http_client.get(PIXABAY_VIDEO_SEARCH_URL, params=params)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise BRollError("Unexpected non-object JSON payload from Pixabay video search.")
            return data

        try:
            if client is not None:
                payload = _query_with(client)
            else:
                with httpx.Client(follow_redirects=True, timeout=resolved_timeout) as owned_client:
                    payload = _query_with(owned_client)
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, BRollError):
                raise
            safe_err = _sanitize_error_text(str(exc), resolved_key)
            raise BRollError(
                f"Pixabay video search failed for {cleaned_query!r}: {safe_err}"
            ) from None

        _write_search_cache(
            cache_file,
            query=cleaned_query,
            orientation=resolved_orientation,
            per_page=resolved_per_page,
            payload=payload,
        )

    raw_hits = payload.get("hits")
    if not isinstance(raw_hits, list):
        return []

    assets: list[PixabayVideoAsset] = []
    for raw_hit in raw_hits:
        if not isinstance(raw_hit, dict):
            continue
        asset = _asset_from_hit_dict(
            raw_hit,
            orientation=resolved_orientation,
            query=cleaned_query,
        )
        if asset is not None:
            assets.append(asset)

    # Preserve Pixabay search relevance order while preferring MP4 files in target orientation.
    assets.sort(
        key=lambda asset: (
            _url_mp4_rank(asset.url),
            0 if _matches_orientation(asset.width, asset.height, resolved_orientation)[1] else 1,
            0 if _matches_orientation(asset.width, asset.height, resolved_orientation)[0] else 1,
        )
    )
    return assets


def _cache_stem_for_asset(asset: PixabayVideoAsset | str, url: str) -> str:
    if isinstance(asset, PixabayVideoAsset) and asset.video_id > 0:
        return str(asset.video_id)
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def download_broll_asset(
    asset: PixabayVideoAsset | str,
    *,
    cache_dir: Path | str | None = None,
    settings: AppSettings | None = None,
    broll_config: BRollConfig | None = None,
    cache_ttl_sec: float | None = None,
    timeout_sec: float | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Download and cache a stock B-roll MP4 atomically under ``cache_dir``.

    Existing non-empty ``.mp4`` files within the 24-hour TTL (``>= 86400s``) are
    reused immediately without network I/O.
    """
    url = asset.url.strip() if isinstance(asset, PixabayVideoAsset) else asset.strip()
    if not url:
        raise ValueError("B-roll asset URL must be non-empty.")

    cfg = _resolve_broll_config(broll_config, settings)
    resolved_timeout = timeout_sec if timeout_sec is not None else cfg.timeout_sec
    resolved_ttl = _resolve_cache_ttl_sec(cache_ttl_sec, cfg)
    target_dir = _resolve_cache_dir(cache_dir, cfg, settings)
    cache_stem = _cache_stem_for_asset(asset, url)
    target_path = target_dir / f"{cache_stem}.mp4"

    if target_path.is_file():
        stat = target_path.stat()
        if stat.st_size > 0 and (time.time() - stat.st_mtime) < resolved_ttl:
            return target_path

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target_dir,
            prefix=f".{cache_stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            total_bytes = 0

            def _download_with(http_client: httpx.Client) -> None:
                nonlocal total_bytes
                _ensure_pixabay_log_redaction()
                with http_client.stream("GET", url) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes():
                        if chunk:
                            tmp_file.write(chunk)
                            total_bytes += len(chunk)

            if client is not None:
                _download_with(client)
            else:
                with httpx.Client(follow_redirects=True, timeout=resolved_timeout) as owned_client:
                    _download_with(owned_client)

            if total_bytes <= 0:
                raise BRollError(f"Downloaded empty B-roll file from {_sanitize_error_text(url)}")
            tmp_file.flush()

        os.replace(tmp_path, target_path)
        tmp_path = None
        return target_path
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, BRollError):
            raise
        safe_url = _sanitize_error_text(url)
        safe_err = _sanitize_error_text(str(exc))
        raise BRollError(f"Failed to download B-roll asset from {safe_url}: {safe_err}") from None


def resolve_broll_cues(
    cues: Sequence[BRollCue],
    *,
    api_key: str | None = None,
    settings: AppSettings | None = None,
    broll_config: BRollConfig | None = None,
    cache_dir: Path | str | None = None,
    client: httpx.Client | None = None,
) -> list[BRollCue]:
    """Resolve ``BRollCue`` queries against Pixabay and return frozen cues with local paths.

    Gracefully returns ``[]`` with zero HTTP calls when B-roll is disabled or
    ``PIXABAY_API_KEY`` is missing/empty, and skips individual failed or empty queries.
    """
    if not cues:
        return []

    cfg = _resolve_broll_config(broll_config, settings)
    if not cfg.enabled or cfg.max_cues_per_clip <= 0:
        return []

    resolved_key = _resolve_pixabay_api_key(api_key=api_key, settings=settings)
    if not resolved_key:
        return []

    target_dir = _resolve_cache_dir(cache_dir, cfg, settings)

    def _resolve_with(http_client: httpx.Client) -> list[BRollCue]:
        resolved_cues: list[BRollCue] = []
        for cue in cues:
            if len(resolved_cues) >= cfg.max_cues_per_clip:
                break

            query = " ".join(cue.query.split())
            if not query:
                continue

            if cue.asset_path:
                existing = Path(cue.asset_path)
                if existing.is_file() and existing.stat().st_size > 0:
                    resolved_cues.append(cue)
                    continue

            try:
                assets = search_pixabay_videos(
                    query,
                    api_key=resolved_key,
                    settings=settings,
                    broll_config=cfg,
                    cache_dir=target_dir,
                    client=http_client,
                )
            except (BRollError, httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "Skipping B-roll cue %r after search error: %s",
                    query,
                    _sanitize_error_text(str(exc), resolved_key),
                )
                continue

            if not assets:
                logger.info("No Pixabay B-roll matches found for query %r; skipping cue.", query)
                continue

            downloaded_path: Path | None = None
            selected_asset: PixabayVideoAsset | None = None
            for candidate in assets:
                try:
                    downloaded_path = download_broll_asset(
                        candidate,
                        cache_dir=target_dir,
                        settings=settings,
                        broll_config=cfg,
                        client=http_client,
                    )
                    selected_asset = candidate
                    break
                except (BRollError, httpx.HTTPError, OSError, ValueError) as exc:
                    logger.warning(
                        "Failed downloading Pixabay asset %s for %r: %s",
                        candidate.video_id,
                        query,
                        _sanitize_error_text(str(exc), resolved_key),
                    )

            if downloaded_path is None or selected_asset is None:
                continue

            updates: dict[str, Any] = {
                "asset_path": str(downloaded_path),
                "asset_url": selected_asset.url,
            }
            if "opacity" not in cue.model_fields_set and cfg.default_opacity != cue.opacity:
                updates["opacity"] = cfg.default_opacity
            resolved_cues.append(cue.model_copy(update=updates))

        return resolved_cues

    if client is not None:
        _ensure_pixabay_log_redaction()
        return _resolve_with(client)

    _ensure_pixabay_log_redaction()
    with httpx.Client(follow_redirects=True, timeout=cfg.timeout_sec) as owned_client:
        return _resolve_with(owned_client)


__all__ = [
    "BRollError",
    "DEFAULT_CACHE_TTL_SEC",
    "PIXABAY_VIDEO_SEARCH_URL",
    "PixabayVideoAsset",
    "download_broll_asset",
    "resolve_broll_cues",
    "search_pixabay_videos",
]
