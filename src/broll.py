"""Free Pexels stock B-roll search, local atomic caching, and cue resolution."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.config import AppSettings, BRollConfig
from src.contracts import BRollCue

logger = logging.getLogger(__name__)

PEXELS_VIDEO_SEARCH_URL = "https://api.pexels.com/videos/search"
_TARGET_DIMENSIONS: dict[Literal["portrait", "landscape", "square"], tuple[int, int]] = {
    "portrait": (1080, 1920),
    "landscape": (1920, 1080),
    "square": (1080, 1080),
}


class BRollError(RuntimeError):
    """Raised when Pexels B-roll search or download fails."""


class PexelsVideoAsset(BaseModel):
    """Selected video file candidate returned from Pexels Video Search."""

    model_config = ConfigDict(frozen=True)

    video_id: int = Field(default=0, ge=0)
    url: str
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    file_type: str = "video/mp4"
    quality: str = ""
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


def _resolve_pexels_api_key(
    api_key: str | None = None,
    settings: AppSettings | None = None,
) -> str:
    """Resolve PEXELS_API_KEY from explicit arg, AppSettings, or os.environ."""
    if api_key is not None:
        return api_key.strip()
    if settings is not None:
        cleaned = settings.pexels_api_key.strip()
        if cleaned:
            return cleaned
        if "pexels_api_key" in settings.model_fields_set:
            return ""
    return os.environ.get("PEXELS_API_KEY", "").strip()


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


def _video_file_rank(
    item: dict[str, Any],
    orientation: Literal["portrait", "landscape", "square"],
) -> tuple[Any, ...]:
    """Rank Pexels ``video_files`` entries so best MP4 in target orientation sorts lowest."""
    file_type = str(item.get("file_type") or "").strip().lower()
    link = str(item.get("link") or "").strip()
    not_mp4 = 0 if file_type == "video/mp4" else (1 if link.lower().endswith(".mp4") else 2)

    width = _parse_non_negative_int(item.get("width"))
    height = _parse_non_negative_int(item.get("height"))
    loose_orient, strict_orient = _matches_orientation(width, height, orientation)
    missing_dims = 0 if (width > 0 and height > 0) else 1

    target_w, target_h = _TARGET_DIMENSIONS[orientation]
    not_hd = 0 if (width >= 720 and height >= 720) else 1
    dist = (
        abs(width - target_w) + abs(height - target_h)
        if (width > 0 and height > 0)
        else 10**9
    )
    oversized = 0 if (width <= target_w and height <= target_h) else 1
    quality = str(item.get("quality") or "").strip().lower()
    not_hd_label = 0 if quality == "hd" else 1

    return (
        not_mp4,
        0 if loose_orient else 1,
        0 if strict_orient else 1,
        missing_dims,
        not_hd,
        dist,
        oversized,
        not_hd_label,
        -(width * height),
    )


def _select_best_video_file(
    video: dict[str, Any],
    orientation: Literal["portrait", "landscape", "square"],
) -> dict[str, Any] | None:
    """Select the optimal downloadable video file entry from a Pexels video object."""
    raw_files = video.get("video_files")
    if not isinstance(raw_files, list):
        return None

    valid_files = [
        item
        for item in raw_files
        if isinstance(item, dict)
        and isinstance(item.get("link"), str)
        and item["link"].strip()
    ]
    if not valid_files:
        return None

    return min(valid_files, key=lambda item: _video_file_rank(item, orientation))


def _asset_from_video_dict(
    video: dict[str, Any],
    *,
    orientation: Literal["portrait", "landscape", "square"],
    query: str,
) -> PexelsVideoAsset | None:
    best_file = _select_best_video_file(video, orientation)
    if best_file is None:
        return None

    return PexelsVideoAsset(
        video_id=_parse_non_negative_int(video.get("id")),
        url=str(best_file["link"]).strip(),
        width=_parse_non_negative_int(best_file.get("width")),
        height=_parse_non_negative_int(best_file.get("height")),
        file_type=str(best_file.get("file_type") or "video/mp4").strip(),
        quality=str(best_file.get("quality") or "").strip(),
        duration_sec=_parse_non_negative_float(video.get("duration")),
        page_url=str(video.get("url") or "").strip(),
        query=query,
    )


def search_pexels_videos(
    query: str,
    *,
    api_key: str | None = None,
    settings: AppSettings | None = None,
    broll_config: BRollConfig | None = None,
    orientation: Literal["portrait", "landscape", "square"] | None = None,
    per_page: int | None = None,
    timeout_sec: float | None = None,
    client: httpx.Client | None = None,
) -> list[PexelsVideoAsset]:
    """Search Pexels Video API for stock B-roll matching ``query``.

    Returns ``[]`` with zero HTTP requests when ``broll.enabled`` is ``False``,
    ``PEXELS_API_KEY`` is unset/empty, or ``query`` is blank.
    """
    cfg = _resolve_broll_config(broll_config, settings)
    if not cfg.enabled:
        return []

    resolved_key = _resolve_pexels_api_key(api_key=api_key, settings=settings)
    if not resolved_key:
        return []

    cleaned_query = " ".join(query.split())
    if not cleaned_query:
        return []

    resolved_orientation = orientation or cfg.orientation
    resolved_per_page = max(1, per_page if per_page is not None else cfg.per_page)
    resolved_timeout = timeout_sec if timeout_sec is not None else cfg.timeout_sec

    headers = {"Authorization": resolved_key}
    params = {
        "query": cleaned_query,
        "orientation": resolved_orientation,
        "per_page": resolved_per_page,
    }

    def _query_with(http_client: httpx.Client) -> dict[str, Any]:
        response = http_client.get(PEXELS_VIDEO_SEARCH_URL, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise BRollError("Unexpected non-object JSON payload from Pexels video search.")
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
        raise BRollError(f"Pexels video search failed for {cleaned_query!r}: {exc}") from exc

    raw_videos = payload.get("videos")
    if not isinstance(raw_videos, list):
        return []

    assets: list[PexelsVideoAsset] = []
    for raw_video in raw_videos:
        if not isinstance(raw_video, dict):
            continue
        asset = _asset_from_video_dict(
            raw_video,
            orientation=resolved_orientation,
            query=cleaned_query,
        )
        if asset is not None:
            assets.append(asset)

    # Preserve Pexels search relevance order while preferring MP4 files in target orientation.
    assets.sort(
        key=lambda asset: (
            0 if asset.file_type.lower() == "video/mp4" else 1,
            0 if _matches_orientation(asset.width, asset.height, resolved_orientation)[0] else 1,
        )
    )
    return assets


def _cache_stem_for_asset(asset: PexelsVideoAsset | str, url: str) -> str:
    if isinstance(asset, PexelsVideoAsset) and asset.video_id > 0:
        return str(asset.video_id)
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def download_broll_asset(
    asset: PexelsVideoAsset | str,
    *,
    cache_dir: Path | str | None = None,
    settings: AppSettings | None = None,
    broll_config: BRollConfig | None = None,
    timeout_sec: float | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Download and cache a stock B-roll MP4 atomically under ``cache_dir``.

    Existing non-empty ``.mp4`` files are reused immediately without network I/O.
    """
    url = asset.url.strip() if isinstance(asset, PexelsVideoAsset) else asset.strip()
    if not url:
        raise ValueError("B-roll asset URL must be non-empty.")

    cfg = _resolve_broll_config(broll_config, settings)
    resolved_timeout = timeout_sec if timeout_sec is not None else cfg.timeout_sec
    target_dir = _resolve_cache_dir(cache_dir, cfg, settings)
    cache_stem = _cache_stem_for_asset(asset, url)
    target_path = target_dir / f"{cache_stem}.mp4"

    if target_path.is_file() and target_path.stat().st_size > 0:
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
                raise BRollError(f"Downloaded empty B-roll file from {url}")
            tmp_file.flush()

        os.replace(tmp_path, target_path)
        tmp_path = None
        return target_path
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, BRollError):
            raise
        raise BRollError(f"Failed to download B-roll asset from {url}: {exc}") from exc


def resolve_broll_cues(
    cues: Sequence[BRollCue],
    *,
    api_key: str | None = None,
    settings: AppSettings | None = None,
    broll_config: BRollConfig | None = None,
    cache_dir: Path | str | None = None,
    client: httpx.Client | None = None,
) -> list[BRollCue]:
    """Resolve ``BRollCue`` queries against Pexels and return frozen cues with local paths.

    Gracefully returns ``[]`` with zero HTTP calls when B-roll is disabled or
    ``PEXELS_API_KEY`` is missing/empty, and skips individual failed or empty queries.
    """
    if not cues:
        return []

    cfg = _resolve_broll_config(broll_config, settings)
    if not cfg.enabled or cfg.max_cues_per_clip <= 0:
        return []

    resolved_key = _resolve_pexels_api_key(api_key=api_key, settings=settings)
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
                assets = search_pexels_videos(
                    query,
                    api_key=resolved_key,
                    settings=settings,
                    broll_config=cfg,
                    client=http_client,
                )
            except (BRollError, httpx.HTTPError, ValueError) as exc:
                logger.warning("Skipping B-roll cue %r after search error: %s", query, exc)
                continue

            if not assets:
                logger.info("No Pexels B-roll matches found for query %r; skipping cue.", query)
                continue

            downloaded_path: Path | None = None
            selected_asset: PexelsVideoAsset | None = None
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
                        "Failed downloading Pexels asset %s for %r: %s",
                        candidate.video_id,
                        query,
                        exc,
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
        return _resolve_with(client)

    with httpx.Client(follow_redirects=True, timeout=cfg.timeout_sec) as owned_client:
        return _resolve_with(owned_client)


__all__ = [
    "BRollError",
    "PEXELS_VIDEO_SEARCH_URL",
    "PexelsVideoAsset",
    "download_broll_asset",
    "resolve_broll_cues",
    "search_pexels_videos",
]
