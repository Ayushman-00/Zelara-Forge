"""FastAPI application and HTTP/SSE routes for the Zelara Forge Studio web interface."""

from __future__ import annotations

import asyncio
import json
import math
import mimetypes
import os
import re
import subprocess
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError
from starlette.background import BackgroundTask

import src.uploader as uploader_mod
from src.ass_builder import (
    DEFAULT_PRESETS_DIR,
    _normalize_ass_color,
    list_brand_presets,
    load_brand_preset,
)
from src.config import AppSettings, load_settings
from src.contracts import (
    BrandKit,
    CustomAudioMode,
    ExportQuality,
    MultimodalMode,
    VisionCurationMode,
)
from src.cover_extractor import CoverExtractionError
from src.fcpxml_export import FCPXMLExportError
from src.ffmpeg_utils import resolve_ffprobe_binary
from src.llm import LLMConfigError, LLMProviderError
from src.translator import TranslationError
from src.web.jobs import (
    ALLOWED_BACKGROUND_EXTENSIONS,
    ALLOWED_MUSIC_EXTENSIONS,
    ApiMode,
    ClipNotFoundError,
    JobManager,
    JobNotFoundError,
    JobValidationError,
    NoRenderedClipsError,
    RawPreviewTimeoutError,
    RenderConflictError,
    normalize_analyze_window,
    normalize_api_mode,
    normalize_collection_slug,
    normalize_cookies_from_browser,
    normalize_custom_audio_mode,
    normalize_custom_audio_volume,
    normalize_custom_vocabulary,
    normalize_default_aspect_ratio,
    normalize_default_preset,
    normalize_max_clips,
    normalize_multimodal_mode,
    normalize_optional_label,
    normalize_vision_curation_mode,
    resolve_clip_duration_bounds,
    sanitize_background_upload_filename,
    sanitize_brand_kit_name,
    sanitize_filename,
    sanitize_imported_audio_filename,
    sanitize_music_upload_filename,
)
from src.web.storage import (
    DEFAULT_COLLECTION,
    CollectionExistsError,
    CollectionNotFoundError,
    StorageLockedError,
    StorageValidationError,
    clear_raw_storage,
    create_collection,
    delete_collection,
    delete_directory_with_retry,
    get_storage_breakdown,
    is_path_within,
    list_collections,
    purge_all_storage,
)
from src.web.ui_schema import (
    API_MODES,
    CLIP_LENGTH_PRESETS,
    GENRE_CHOICES,
    SUPPORTED_LANGUAGES,
    build_ui_schema,
)

DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"

_COLOR_FIELDS = (
    "primary_color",
    "highlight_color",
    "outline_color",
    "back_color",
    "hook_back_color",
)

_FALLBACK_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Zelara Forge API</title>
</head>
<body style="background:#09090b;color:#fafafa;font-family:system-ui,sans-serif;padding:2rem;">
  <h1>Zelara Forge API Running</h1>
  <p>Static UI bundle (<code>src/web/static/index.html</code>) was not found.</p>
  <p>Inspect <a href="/health" style="color:#f59e0b;">/health</a>,
     <a href="/presets" style="color:#f59e0b;">/presets</a>, or
     <a href="/api/jobs" style="color:#f59e0b;">/api/jobs</a>.</p>
</body>
</html>
"""


class ClipPatchBody(BaseModel):
    """Partial update payload accepted by ``PATCH /api/jobs/{job_id}/clips/{clip_id}``."""

    start_word_idx: int | None = None
    end_word_idx: int | None = None
    word_index: int | None = None
    word_text: str | None = None
    word_edits: list[dict[str, Any]] | dict[str, str] | None = None
    title: str | None = None
    description: str | None = None
    hashtags: list[str] | str | None = None
    hook_banner: str | None = None
    emphasis_words: list[str] | None = None
    jump_cuts_enabled: bool | None = None
    broll_enabled: bool | None = None
    captions_enabled: bool | None = None
    layout_mode: Literal[
        "auto", "fit_blur_bg", "single", "split", "screenshare", "retention_split"
    ] | None = None
    aspect_ratio: Literal["9:16", "1:1", "4:5", "16:9"] | None = None
    retention_background: str | None = None
    punch_zoom_enabled: bool | None = None
    profanity_bleep_enabled: bool | None = None
    micro_sfx_enabled: bool | None = None
    color_polish_enabled: bool | None = None
    progress_bar_enabled: bool | None = None
    seamless_loop_enabled: bool | None = None
    export_quality: ExportQuality | None = None
    preset: str | None = None
    music_file: str | None = None
    music_volume: float | None = Field(default=None, ge=0.0, le=0.5)
    custom_audio_mode: CustomAudioMode | None = None
    custom_audio_volume: float | None = Field(default=None, ge=0.0, le=2.0)
    selected: bool | None = None


class CreateManualClipBody(BaseModel):
    """Request payload accepted by ``POST /api/jobs/{job_id}/clips``."""

    start_word_idx: int
    end_word_idx: int
    title: str | None = None
    aspect_ratio: Literal["9:16", "1:1", "4:5", "16:9"] | None = None
    preset: str | None = None


class TranslateClipBody(BaseModel):
    """Request payload accepted by ``POST /api/jobs/{job_id}/clips/{clip_id}/translate``."""

    target_language: str | None = None
    revert: bool = False
    api_mode: ApiMode | None = None


class HookVariantsBody(BaseModel):
    """Optional payload accepted by ``POST /api/jobs/{job_id}/clips/{clip_id}/hook-variants``."""

    api_mode: ApiMode | None = None


class ClipSuggestionsBody(BaseModel):
    """Optional payload accepted by ``POST /api/jobs/{job_id}/clips/{clip_id}/suggestions``."""

    api_mode: ApiMode | None = None


class CoverExtractBody(BaseModel):
    """Optional payload accepted by ``POST /api/jobs/{job_id}/clips/{clip_id}/cover``."""

    include_hook_banner: bool = True
    hook_text: str | None = None


class RenderTriggerBody(BaseModel):
    """Optional clip selection payload accepted by ``POST /api/jobs/{job_id}/render``."""

    clip_ids: list[str] | None = None


class CreateCollectionBody(BaseModel):
    """Request payload accepted by ``POST /api/collections``."""

    slug: str


class UploadTriggerBody(BaseModel):
    """YouTube upload/scheduling payload for clip upload route."""

    title: str | None = None
    description: str | None = None
    tags: list[str] | str | None = None
    privacy_status: Literal["private", "unlisted", "public"] | None = None
    publish_at: str | None = None
    category_id: str | None = None
    made_for_kids: bool | None = None


def _format_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"


def _perform_upload(
    cfg: AppSettings,
    file_path: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    uploader = uploader_mod.get_uploader(cfg)
    return uploader.upload(file_path, metadata)


def _normalize_upload_tags(
    raw_tags: list[str] | str | None, fallback_hashtags: list[str]
) -> list[str]:
    if isinstance(raw_tags, str):
        parsed = [t.lstrip("#").strip() for t in re.split(r"[\s,]+", raw_tags) if t.strip()]
    elif isinstance(raw_tags, list):
        parsed = [str(t).lstrip("#").strip() for t in raw_tags if str(t).strip()]
    else:
        parsed = [t.lstrip("#").strip() for t in fallback_hashtags if t.lstrip("#").strip()]
    return [t for t in parsed if t] or ["shorts"]


def _parse_finite_positive_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _probe_audio_duration_safe(audio_path: Path) -> float | None:
    """Probe audio track duration in seconds via ``ffprobe``, returning None if unreadable."""
    try:
        ffprobe = resolve_ffprobe_binary()
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=duration",
                "-of",
                "json",
                str(audio_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        payload = json.loads((proc.stdout or "").strip() or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
        return None

    if not isinstance(payload, dict):
        return None
    fmt = payload.get("format")
    if isinstance(fmt, dict):
        dur = _parse_finite_positive_float(fmt.get("duration"))
        if dur is not None:
            return round(dur, 3)
    streams = payload.get("streams")
    if isinstance(streams, list):
        stream_durs = [
            d
            for s in streams
            if isinstance(s, dict)
            for d in [_parse_finite_positive_float(s.get("duration"))]
            if d is not None
        ]
        if stream_durs:
            return round(max(stream_durs), 3)
    return None


def _list_media_library_files(
    media_dir: Path,
    allowed_extensions: frozenset[str],
) -> list[dict[str, Any]]:
    try:
        media_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        if not media_dir.is_dir():
            return []

    files = sorted(
        (
            entry
            for entry in media_dir.iterdir()
            if entry.is_file() and entry.suffix.lower() in allowed_extensions
        ),
        key=lambda p: p.name,
    )
    items: list[dict[str, Any]] = []
    for entry in files:
        try:
            size_bytes = entry.stat().st_size
        except OSError:
            continue
        items.append(
            {
                "filename": entry.name,
                "size_bytes": size_bytes,
                "duration_sec": _probe_audio_duration_safe(entry),
            }
        )
    return items


def _list_music_tracks(music_dir: Path) -> list[dict[str, Any]]:
    return _list_media_library_files(music_dir, ALLOWED_MUSIC_EXTENSIONS)


def _list_background_clips(backgrounds_dir: Path) -> list[dict[str, Any]]:
    return _list_media_library_files(backgrounds_dir, ALLOWED_BACKGROUND_EXTENSIONS)


def _normalize_optional_clip_ref(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail=f"{field_name} must be a string or null.")
    cleaned = value.strip()
    if not cleaned:
        return None
    if "\x00" in value or "%00" in value.lower() or ".." in Path(cleaned).parts:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name} path.")
    return cleaned


_AUDIO_MIME_BY_SUFFIX: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}


def _resolve_audio_media_type(path: Path) -> str:
    """Resolve MIME media type for an imported audio file."""
    suffix = path.suffix.lower()
    if suffix in _AUDIO_MIME_BY_SUFFIX:
        return _AUDIO_MIME_BY_SUFFIX[suffix]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


async def _stream_upload_to_target(
    file_item: Any,
    *,
    target_dir: Path,
    safe_name: str,
    media_label: str,
) -> Path:
    """Stream an uploaded multipart file atomically into ``target_dir / safe_name``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()
    dest_path = (target_root / safe_name).resolve()
    if dest_path.parent != target_root or dest_path == target_root:
        raise HTTPException(status_code=400, detail=f"Invalid {media_label} target path.")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{Path(safe_name).stem[:24]}.",
        dir=target_root,
    )
    tmp_path = Path(tmp_name)
    bytes_written = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            while True:
                chunk = await file_item.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                bytes_written += len(chunk)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        close_fn = getattr(file_item, "close", None)
        if callable(close_fn):
            await close_fn()

    if bytes_written <= 0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Uploaded {media_label} file is empty.")

    os.replace(tmp_path, dest_path)
    return dest_path


async def _save_media_library_upload(
    request: Request,
    *,
    target_dir: Path,
    sanitizer: Callable[[str], str],
    media_label: str,
) -> dict[str, Any]:
    try:
        form = await request.form()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid form payload: {exc}") from exc

    file_item = form.get("file")
    raw_filename = str(getattr(file_item, "filename", "") or "")
    if file_item is None or not hasattr(file_item, "read") or not raw_filename.strip():
        raise HTTPException(status_code=400, detail="Upload requires a non-empty 'file' field.")

    try:
        safe_name = sanitizer(raw_filename)
    except JobValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dest_path = await _stream_upload_to_target(
        file_item,
        target_dir=target_dir,
        safe_name=safe_name,
        media_label=media_label,
    )
    duration_sec = await run_in_threadpool(_probe_audio_duration_safe, dest_path)
    return {
        "filename": safe_name,
        "size_bytes": dest_path.stat().st_size,
        "duration_sec": duration_sec,
    }


def _remove_file_quietly(path: Path) -> None:
    path.unlink(missing_ok=True)


def _cleanup_failed_upload_dir(upload_dir: Path, downloads_dir: Path) -> None:
    """Best-effort cleanup of ``downloads/<job_id>/`` when request parsing or validation fails."""
    if not upload_dir.exists() or not is_path_within(upload_dir, downloads_dir, strict=True):
        return
    try:
        delete_directory_with_retry(upload_dir, remove_root=True, max_retries=2, backoff_sec=0.05)
    except OSError:
        pass


@dataclass(frozen=True)
class _ParsedAnalyzeRequest:
    job_id: str
    source: str
    source_url: str
    source_path: str
    custom_prompt: str | None
    title: str
    cookies_from_browser: str | None
    max_clips: int | None
    analyze_start_sec: float | None
    analyze_end_sec: float | None
    custom_vocabulary: list[str]
    imported_audio_path: str | None = None
    custom_audio_mode: CustomAudioMode = "replace"
    custom_audio_volume: float = 1.0
    multimodal_mode: MultimodalMode | None = None
    vision_curation_mode: VisionCurationMode = "auto"
    collection: str = DEFAULT_COLLECTION
    api_mode: ApiMode = "both"
    clip_length_preset: str = "all"
    min_duration_sec: float | None = None
    max_duration_sec: float | None = None
    language: str | None = None
    genre: str | None = None
    default_aspect_ratio: Literal["9:16", "1:1", "4:5", "16:9"] = "9:16"
    default_preset: str = "spotlight"


def _has_nonempty_upload(item: Any) -> bool:
    return (
        item is not None
        and hasattr(item, "read")
        and bool(str(getattr(item, "filename", "") or "").strip())
    )


async def _parse_analyze_request(
    request: Request,
    downloads_dir: Path,
    *,
    job_id: str | None = None,
) -> _ParsedAnalyzeRequest:
    """Parse JSON or multipart/form-data analyze request."""
    content_type = (request.headers.get("content-type") or "").lower()
    resolved_job_id = job_id if job_id else f"job-{uuid4().hex[:12]}"
    job_id = resolved_job_id

    if "application/json" in content_type:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object.")

        source_url = str(payload.get("source_url") or payload.get("source") or "").strip()
        source_path = str(payload.get("source_path") or "").strip()
        raw_prompt = payload.get("custom_prompt")
        custom_prompt = str(raw_prompt).strip() or None if raw_prompt is not None else None
        raw_audio_path = (
            payload.get("audio_path")
            if "audio_path" in payload
            else payload.get("imported_audio_path")
        )
        imported_audio_path = _normalize_optional_clip_ref(raw_audio_path, "audio_path")
        raw_audio_volume = (
            payload.get("custom_audio_volume")
            if "custom_audio_volume" in payload
            else payload.get("audio_volume")
        )
        try:
            cookies_from_browser = normalize_cookies_from_browser(
                payload.get("cookies_from_browser")
            )
            max_clips = normalize_max_clips(payload.get("max_clips"))
            analyze_start_sec, analyze_end_sec = normalize_analyze_window(
                payload.get("analyze_start_sec"),
                payload.get("analyze_end_sec"),
            )
            custom_vocabulary = normalize_custom_vocabulary(payload.get("custom_vocabulary"))
            custom_audio_mode = normalize_custom_audio_mode(
                payload.get("custom_audio_mode") or payload.get("audio_mode")
            )
            custom_audio_volume = normalize_custom_audio_volume(raw_audio_volume)
            multimodal_mode = normalize_multimodal_mode(payload.get("multimodal_mode"))
            vision_curation_mode = normalize_vision_curation_mode(
                payload.get("vision_curation_mode")
            )
            collection = normalize_collection_slug(payload.get("collection"))
            api_mode = normalize_api_mode(payload.get("api_mode"))
            clip_length_preset, min_duration_sec, max_duration_sec = resolve_clip_duration_bounds(
                payload.get("clip_length_preset"),
                payload.get("min_duration_sec"),
                payload.get("max_duration_sec"),
            )
            language = normalize_optional_label(payload.get("language"), field_name="language")
            genre = normalize_optional_label(payload.get("genre"), field_name="genre")
            raw_default_aspect = (
                payload.get("default_aspect_ratio")
                if "default_aspect_ratio" in payload
                else payload.get("aspect_ratio")
            )
            default_aspect_ratio = normalize_default_aspect_ratio(raw_default_aspect)
            raw_default_preset = (
                payload.get("default_preset")
                if "default_preset" in payload
                else payload.get("preset")
            )
            default_preset = normalize_default_preset(raw_default_preset)
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        source = source_url or source_path
        if not source:
            raise HTTPException(
                status_code=400,
                detail="Provide either 'source_url', 'source', or 'source_path'.",
            )
        return _ParsedAnalyzeRequest(
            job_id=job_id,
            source=source,
            source_url=source_url,
            source_path=source_path,
            custom_prompt=custom_prompt,
            title="",
            cookies_from_browser=cookies_from_browser,
            max_clips=max_clips,
            analyze_start_sec=analyze_start_sec,
            analyze_end_sec=analyze_end_sec,
            custom_vocabulary=custom_vocabulary,
            imported_audio_path=imported_audio_path,
            custom_audio_mode=custom_audio_mode,
            custom_audio_volume=custom_audio_volume,
            multimodal_mode=multimodal_mode,
            vision_curation_mode=vision_curation_mode,
            collection=collection,
            api_mode=api_mode,
            clip_length_preset=clip_length_preset,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            language=language,
            genre=genre,
            default_aspect_ratio=default_aspect_ratio,
            default_preset=default_preset,
        )

    try:
        form = await request.form()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid form payload: {exc}") from exc

    source_url = str(form.get("source_url") or form.get("source") or "").strip()
    source_path = str(form.get("source_path") or "").strip()
    raw_prompt = form.get("custom_prompt")
    custom_prompt = str(raw_prompt).strip() or None if raw_prompt is not None else None
    raw_vocab_items = [
        item for item in form.getlist("custom_vocabulary") if isinstance(item, str)
    ]
    raw_vocab: Any = (
        raw_vocab_items
        if len(raw_vocab_items) > 1
        else (raw_vocab_items[0] if raw_vocab_items else None)
    )
    raw_audio_path = form.get("audio_path") or form.get("imported_audio_path")
    imported_audio_path = _normalize_optional_clip_ref(raw_audio_path, "audio_path")
    raw_audio_volume = form.get("custom_audio_volume")
    if raw_audio_volume is None:
        raw_audio_volume = form.get("audio_volume")
    try:
        cookies_from_browser = normalize_cookies_from_browser(form.get("cookies_from_browser"))
        max_clips = normalize_max_clips(form.get("max_clips"))
        analyze_start_sec, analyze_end_sec = normalize_analyze_window(
            form.get("analyze_start_sec"),
            form.get("analyze_end_sec"),
        )
        custom_vocabulary = normalize_custom_vocabulary(raw_vocab)
        custom_audio_mode = normalize_custom_audio_mode(
            form.get("custom_audio_mode") or form.get("audio_mode")
        )
        custom_audio_volume = normalize_custom_audio_volume(raw_audio_volume)
        multimodal_mode = normalize_multimodal_mode(form.get("multimodal_mode"))
        vision_curation_mode = normalize_vision_curation_mode(form.get("vision_curation_mode"))
        collection = normalize_collection_slug(form.get("collection"))
        api_mode = normalize_api_mode(form.get("api_mode"))
        clip_length_preset, min_duration_sec, max_duration_sec = resolve_clip_duration_bounds(
            form.get("clip_length_preset"),
            form.get("min_duration_sec"),
            form.get("max_duration_sec"),
        )
        language = normalize_optional_label(form.get("language"), field_name="language")
        genre = normalize_optional_label(form.get("genre"), field_name="genre")
        raw_default_aspect = form.get("default_aspect_ratio")
        if raw_default_aspect is None:
            raw_default_aspect = form.get("aspect_ratio")
        default_aspect_ratio = normalize_default_aspect_ratio(raw_default_aspect)
        raw_default_preset = form.get("default_preset")
        if raw_default_preset is None:
            raw_default_preset = form.get("preset")
        default_preset = normalize_default_preset(raw_default_preset)
    except JobValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    file_item = form.get("file")
    has_upload = _has_nonempty_upload(file_item)
    source = source_url or source_path
    if not has_upload and not source:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'source_url', 'source_path', or upload a media 'file'.",
        )

    audio_file_item = form.get("audio_file")
    if _has_nonempty_upload(audio_file_item):
        try:
            safe_audio_name = sanitize_imported_audio_filename(
                getattr(audio_file_item, "filename", None)
            )
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        saved_audio_path = await _stream_upload_to_target(
            audio_file_item,
            target_dir=downloads_dir / job_id / "imported_audio",
            safe_name=safe_audio_name,
            media_label="imported audio",
        )
        imported_audio_path = str(saved_audio_path)

    if has_upload:
        safe_name = sanitize_filename(getattr(file_item, "filename", None))
        dest_path = await _stream_upload_to_target(
            file_item,
            target_dir=downloads_dir / job_id,
            safe_name=safe_name,
            media_label="media",
        )
        return _ParsedAnalyzeRequest(
            job_id=job_id,
            source=str(dest_path),
            source_url="",
            source_path=str(dest_path),
            custom_prompt=custom_prompt,
            title=Path(safe_name).stem,
            cookies_from_browser=cookies_from_browser,
            max_clips=max_clips,
            analyze_start_sec=analyze_start_sec,
            analyze_end_sec=analyze_end_sec,
            custom_vocabulary=custom_vocabulary,
            imported_audio_path=imported_audio_path,
            custom_audio_mode=custom_audio_mode,
            custom_audio_volume=custom_audio_volume,
            multimodal_mode=multimodal_mode,
            vision_curation_mode=vision_curation_mode,
            collection=collection,
            api_mode=api_mode,
            clip_length_preset=clip_length_preset,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            language=language,
            genre=genre,
            default_aspect_ratio=default_aspect_ratio,
            default_preset=default_preset,
        )

    return _ParsedAnalyzeRequest(
        job_id=job_id,
        source=source,
        source_url=source_url,
        source_path=source_path,
        custom_prompt=custom_prompt,
        title="",
        cookies_from_browser=cookies_from_browser,
        max_clips=max_clips,
        analyze_start_sec=analyze_start_sec,
        analyze_end_sec=analyze_end_sec,
        custom_vocabulary=custom_vocabulary,
        imported_audio_path=imported_audio_path,
        custom_audio_mode=custom_audio_mode,
        custom_audio_volume=custom_audio_volume,
        multimodal_mode=multimodal_mode,
        vision_curation_mode=vision_curation_mode,
        collection=collection,
        api_mode=api_mode,
        clip_length_preset=clip_length_preset,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        language=language,
        genre=genre,
        default_aspect_ratio=default_aspect_ratio,
        default_preset=default_preset,
    )


def create_app(
    settings: AppSettings | None = None,
    *,
    static_dir: Path | None = None,
    presets_dir: Path | None = None,
) -> FastAPI:
    """Construct the FastAPI Zelara Forge Studio app backed by ``JobManager``."""
    cfg = settings if settings is not None else load_settings()
    resolved_static_dir = Path(static_dir) if static_dir is not None else DEFAULT_STATIC_DIR
    resolved_presets_dir = Path(presets_dir) if presets_dir is not None else DEFAULT_PRESETS_DIR
    manager = JobManager(cfg, presets_dir=resolved_presets_dir)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        prev_handler = loop.get_exception_handler()

        def _handle_loop_exception(
            active_loop: asyncio.AbstractEventLoop,
            context: dict[str, Any],
        ) -> None:
            exc = context.get("exception")
            if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
                return
            if prev_handler is not None:
                prev_handler(active_loop, context)
            else:
                active_loop.default_exception_handler(context)

        loop.set_exception_handler(_handle_loop_exception)
        try:
            yield
        finally:
            loop.set_exception_handler(prev_handler)
            manager.shutdown()

    app = FastAPI(
        title="Zelara Forge",
        version="0.2.0",
        lifespan=_lifespan,
    )
    app.state.settings = cfg
    app.state.job_manager = manager
    app.state.static_dir = resolved_static_dir
    app.state.presets_dir = resolved_presets_dir

    app.mount(
        "/static",
        StaticFiles(directory=str(resolved_static_dir), check_dir=False),
        name="static",
    )

    @app.get("/", response_model=None)
    def index() -> FileResponse | HTMLResponse:
        index_file = resolved_static_dir / "index.html"
        if index_file.is_file():
            return FileResponse(index_file, media_type="text/html")
        return HTMLResponse(content=_FALLBACK_INDEX_HTML, status_code=200)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/presets")
    def presets() -> dict[str, list[str]]:
        return {"presets": list_brand_presets(resolved_presets_dir)}

    @app.get("/config")
    def config_summary() -> dict[str, Any]:
        has_groq_key = bool(cfg.groq_api_key.strip())
        has_gemini_key = bool(cfg.gemini_api_key.strip())
        return {
            "transcription_model": cfg.transcription.model,
            "llm_provider": cfg.llm.provider,
            "llm_model": cfg.llm.model,
            "target_width": cfg.render.target_width,
            "target_height": cfg.render.target_height,
            "fps": cfg.render.fps,
            "jump_cuts_enabled": cfg.highlight.jump_cuts_enabled,
            "broll_enabled": cfg.broll.enabled,
            "captions_enabled": cfg.captions.enabled,
            "default_privacy_status": cfg.upload.privacy_status,
            "has_groq_key": has_groq_key,
            "has_pixabay_key": bool(cfg.pixabay_api_key.strip()),
            "has_gemini_key": has_gemini_key,
            "groq_configured": has_groq_key,
            "gemini_configured": has_gemini_key,
            "max_parallel_jobs": manager.max_parallel_jobs,
            "supported_languages": list(SUPPORTED_LANGUAGES),
            "api_modes": list(API_MODES),
            "clip_length_presets": [dict(preset) for preset in CLIP_LENGTH_PRESETS],
            "genres": list(GENRE_CHOICES),
            "presets": list_brand_presets(resolved_presets_dir),
        }

    @app.post("/api/analyze", status_code=202)
    async def api_analyze(request: Request) -> JSONResponse:
        pending_job_id = f"job-{uuid4().hex[:12]}"
        manager.register_pending_upload(pending_job_id)
        upload_dir = manager.downloads_dir / pending_job_id
        try:
            parsed = await _parse_analyze_request(
                request,
                manager.downloads_dir,
                job_id=pending_job_id,
            )
            record = manager.create_analyze_job(
                job_id=parsed.job_id,
                source=parsed.source,
                source_url=parsed.source_url,
                source_path=parsed.source_path,
                title=parsed.title,
                custom_prompt=parsed.custom_prompt,
                cookies_from_browser=parsed.cookies_from_browser,
                max_clips=parsed.max_clips,
                analyze_start_sec=parsed.analyze_start_sec,
                analyze_end_sec=parsed.analyze_end_sec,
                custom_vocabulary=parsed.custom_vocabulary,
                imported_audio_path=parsed.imported_audio_path,
                custom_audio_mode=parsed.custom_audio_mode,
                custom_audio_volume=parsed.custom_audio_volume,
                multimodal_mode=parsed.multimodal_mode,
                vision_curation_mode=parsed.vision_curation_mode,
                collection=parsed.collection,
                api_mode=parsed.api_mode,
                clip_length_preset=parsed.clip_length_preset,
                min_duration_sec=parsed.min_duration_sec,
                max_duration_sec=parsed.max_duration_sec,
                language=parsed.language,
                genre=parsed.genre,
                default_aspect_ratio=parsed.default_aspect_ratio,
                default_preset=parsed.default_preset,
            )
        except JobValidationError as exc:
            _cleanup_failed_upload_dir(upload_dir, manager.downloads_dir)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BaseException:
            _cleanup_failed_upload_dir(upload_dir, manager.downloads_dir)
            raise
        finally:
            manager.unregister_pending_upload(pending_job_id)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": record.job_id,
                "status": record.status,
                "stage": record.stage,
                "progress": record.progress,
                "job": record.to_public_dict(),
            },
        )

    @app.get("/api/jobs")
    def api_list_jobs() -> dict[str, list[dict[str, Any]]]:
        return {"jobs": manager.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        try:
            record = manager.get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return record.to_public_dict()

    @app.delete("/api/jobs/{job_id}")
    def api_delete_job(job_id: str) -> JSONResponse:
        try:
            payload = manager.delete_job(job_id)
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RenderConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except StorageLockedError as exc:
            return JSONResponse(
                status_code=409,
                content={"detail": str(exc), "locked_files": exc.locked_files},
            )
        return JSONResponse(status_code=200, content=payload)

    @app.get("/api/jobs/{job_id}/events")
    async def api_job_events(job_id: str, request: Request) -> StreamingResponse:
        try:
            manager.get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def event_stream() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue = manager.subscribe(job_id, loop)
            idle_ticks = 0
            try:
                snapshot = manager.get_job(job_id).to_public_dict()
                yield _format_sse("snapshot", snapshot)

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except TimeoutError:
                        idle_ticks += 1
                        if idle_ticks >= 30:
                            idle_ticks = 0
                            yield ": keepalive\n\n"
                        continue

                    if item is None:
                        break
                    idle_ticks = 0
                    yield _format_sse(item["event"], item["data"])
            finally:
                manager.unsubscribe(job_id, loop, queue)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/clips", status_code=201)
    def api_create_manual_clip(
        job_id: str,
        body: CreateManualClipBody,
    ) -> JSONResponse:
        try:
            existing_ids = {c.clip_id for c in manager.get_job(job_id).candidates}
            _state, updated_job = manager.create_manual_clip(
                job_id,
                start_word_idx=body.start_word_idx,
                end_word_idx=body.end_word_idx,
                title=body.title,
                aspect_ratio=body.aspect_ratio,
                preset=body.preset,
            )
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        new_clip = next(
            (c for c in reversed(updated_job.candidates) if c.clip_id not in existing_ids),
            updated_job.candidates[-1],
        )
        return JSONResponse(
            status_code=201,
            content={
                "clip": updated_job.clip_to_dict(new_clip),
                "job": updated_job.to_public_dict(),
            },
        )

    @app.delete("/api/jobs/{job_id}/clips/{clip_id}")
    def api_delete_clip(
        job_id: str,
        clip_id: str,
    ) -> dict[str, Any]:
        try:
            deleted_clip_id, updated_job = manager.delete_clip(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RenderConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "deleted_clip_id": deleted_clip_id,
            "job": updated_job.to_public_dict(),
        }

    @app.patch("/api/jobs/{job_id}/clips/{clip_id}")
    def api_patch_clip(
        job_id: str,
        clip_id: str,
        body: ClipPatchBody,
    ) -> dict[str, Any]:
        updates = body.model_dump(exclude_unset=True)
        try:
            return manager.patch_clip(job_id, clip_id, updates)
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/render", status_code=202)
    def api_render_job(
        job_id: str,
        body: RenderTriggerBody | None = Body(default=None),
    ) -> JSONResponse:
        clip_ids = body.clip_ids if body is not None else None
        try:
            queued_ids, updated_job = manager.queue_render(job_id, clip_ids=clip_ids)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RenderConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "queued_clip_ids": queued_ids,
                "status": "queued",
                "job": updated_job.to_public_dict(),
            },
        )

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/video")
    def api_stream_clip_video(
        job_id: str,
        clip_id: str,
        download: bool = False,
    ) -> FileResponse:
        try:
            video_path = manager.get_clip_video_path(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if download:
            return FileResponse(
                path=video_path,
                media_type="video/mp4",
                filename=f"{job_id}_{clip_id}.mp4",
                content_disposition_type="attachment",
            )
        return FileResponse(
            path=video_path,
            media_type="video/mp4",
            content_disposition_type="inline",
        )

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/raw-video")
    def api_stream_clip_raw_video(job_id: str, clip_id: str) -> FileResponse:
        try:
            video_path = manager.get_clip_raw_video_path(job_id, clip_id)
        except (RawPreviewTimeoutError, subprocess.TimeoutExpired) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (JobNotFoundError, ClipNotFoundError, FileNotFoundError, JobValidationError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(
            path=video_path,
            media_type="video/mp4",
            content_disposition_type="inline",
        )

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/thumbnail")
    def api_get_clip_thumbnail(job_id: str, clip_id: str) -> FileResponse:
        try:
            thumb_path = manager.get_clip_thumbnail_path(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError, FileNotFoundError, JobValidationError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(
            path=thumb_path,
            media_type="image/jpeg",
            content_disposition_type="inline",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/subtitles")
    def api_export_clip_subtitles(
        job_id: str,
        clip_id: str,
        fmt: str = Query(default="srt", alias="format"),
    ) -> Response:
        try:
            content, filename = manager.export_clip_subtitles(job_id, clip_id, fmt=fmt)
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=content,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/fcpxml")
    def api_export_clip_fcpxml(job_id: str, clip_id: str) -> Response:
        try:
            content, filename = manager.export_clip_fcpxml(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (JobValidationError, FCPXMLExportError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=content,
            media_type="application/xml; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/translate")
    async def api_translate_clip(
        job_id: str,
        clip_id: str,
        body: TranslateClipBody,
    ) -> dict[str, Any]:
        try:
            clip_dict = await run_in_threadpool(
                manager.translate_clip_words,
                job_id,
                clip_id,
                target_language=body.target_language,
                revert=body.revert,
                api_mode=body.api_mode,
            )
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LLMConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (JobValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (LLMProviderError, TranslationError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "translated_language": clip_dict.get("translated_language"),
            "clip": clip_dict,
        }

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/hook-variants")
    async def api_generate_hook_variants(
        job_id: str,
        clip_id: str,
        body: HookVariantsBody | None = Body(default=None),
    ) -> dict[str, Any]:
        try:
            variants, clip_dict = await run_in_threadpool(
                manager.generate_clip_hook_variants,
                job_id,
                clip_id,
                api_mode=(body.api_mode if body is not None else None),
            )
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LLMConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (JobValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (LLMProviderError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "variants": variants,
            "hook_variants": variants,
            "clip": clip_dict,
        }

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/suggestions")
    async def api_generate_clip_suggestions(
        job_id: str,
        clip_id: str,
        body: ClipSuggestionsBody | None = Body(default=None),
    ) -> dict[str, Any]:
        try:
            report_dict, _state, updated_job = await run_in_threadpool(
                manager.generate_clip_improvements,
                job_id,
                clip_id,
                api_mode=(body.api_mode if body is not None else None),
            )
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LLMConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (JobValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (LLMProviderError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        clip_obj = next(c for c in updated_job.candidates if c.clip_id == clip_id)
        return {
            "improvement_report": report_dict,
            "clip": updated_job.clip_to_dict(clip_obj),
        }

    @app.get("/api/jobs/{job_id}/export-zip")
    async def api_export_job_zip(job_id: str) -> FileResponse:
        try:
            zip_path, filename = await run_in_threadpool(manager.build_export_zip, job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NoRenderedClipsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return FileResponse(
            path=zip_path,
            media_type="application/zip",
            filename=filename,
            content_disposition_type="attachment",
            background=BackgroundTask(_remove_file_quietly, zip_path),
        )

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/cover")
    async def api_extract_clip_cover(
        job_id: str,
        clip_id: str,
        body: CoverExtractBody | None = Body(default=None),
    ) -> dict[str, Any]:
        payload = body or CoverExtractBody()
        try:
            extraction, clip_dict = await run_in_threadpool(
                manager.extract_clip_cover,
                job_id,
                clip_id,
                include_hook_banner=payload.include_hook_banner,
                hook_text=payload.hook_text,
            )
        except (JobNotFoundError, ClipNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (JobValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CoverExtractionError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "cover_image_path": extraction.output_path,
            "cover_url": clip_dict.get("cover_url"),
            "timestamp": extraction.timestamp,
            "width": extraction.width,
            "height": extraction.height,
            "file_size_bytes": extraction.file_size_bytes,
            "score": extraction.score,
            "has_face": extraction.has_face,
            "hook_text_applied": extraction.hook_text_applied,
            "clip": clip_dict,
        }

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/cover")
    def api_get_clip_cover(
        job_id: str,
        clip_id: str,
        download: bool = False,
    ) -> FileResponse:
        try:
            cover_path = manager.get_clip_cover_path(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError, FileNotFoundError, JobValidationError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if download:
            return FileResponse(
                path=cover_path,
                media_type="image/jpeg",
                filename=f"{job_id}_{clip_id}_cover.jpg",
                content_disposition_type="attachment",
            )
        return FileResponse(
            path=cover_path,
            media_type="image/jpeg",
            content_disposition_type="inline",
        )

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/audio")
    async def api_attach_clip_audio(
        job_id: str,
        clip_id: str,
        request: Request,
    ) -> dict[str, Any]:
        try:
            manager.get_clip_and_state(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        content_type = (request.headers.get("content-type") or "").lower()
        saved_upload: Path | None = None
        audio_name: str | None = None
        audio_path: str | Path

        if "application/json" in content_type:
            try:
                payload = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
            if not isinstance(payload, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object.")
            raw_audio_path = _normalize_optional_clip_ref(payload.get("audio_path"), "audio_path")
            if not raw_audio_path:
                raise HTTPException(
                    status_code=400,
                    detail="JSON body requires a non-empty 'audio_path'.",
                )
            audio_path = raw_audio_path
            raw_name = payload.get("audio_name")
            if raw_name is not None:
                if not isinstance(raw_name, str):
                    raise HTTPException(
                        status_code=400, detail="audio_name must be a string or null."
                    )
                audio_name = raw_name.strip() or None
            raw_volume = (
                payload.get("audio_volume")
                if "audio_volume" in payload
                else payload.get("custom_audio_volume")
            )
            raw_mode = payload.get("audio_mode") or payload.get("custom_audio_mode")
            try:
                audio_mode = normalize_custom_audio_mode(raw_mode)
                audio_volume = normalize_custom_audio_volume(raw_volume)
            except JobValidationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            try:
                form = await request.form()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid form payload: {exc}") from exc

            file_item = form.get("file")
            if not _has_nonempty_upload(file_item):
                raise HTTPException(
                    status_code=400,
                    detail="Audio upload requires a non-empty 'file' field.",
                )
            raw_volume = form.get("audio_volume")
            if raw_volume is None:
                raw_volume = form.get("custom_audio_volume")
            raw_mode = form.get("audio_mode") or form.get("custom_audio_mode")
            try:
                audio_mode = normalize_custom_audio_mode(raw_mode)
                audio_volume = normalize_custom_audio_volume(raw_volume)
                safe_name = sanitize_imported_audio_filename(
                    getattr(file_item, "filename", None)
                )
            except JobValidationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            safe_job_dir = Path(job_id).name
            safe_clip_dir = Path(clip_id).name
            clip_audio_dir = (
                manager.downloads_dir / safe_job_dir / "clip_audio" / safe_clip_dir / "source"
            )
            saved_upload = await _stream_upload_to_target(
                file_item,
                target_dir=clip_audio_dir,
                safe_name=safe_name,
                media_label="imported audio",
            )
            audio_path = saved_upload
            audio_name = safe_name

        try:
            clip_dict = await run_in_threadpool(
                manager.attach_clip_audio,
                job_id,
                clip_id,
                audio_path,
                audio_name=audio_name,
                audio_mode=audio_mode,
                audio_volume=audio_volume,
            )
        except (JobNotFoundError, ClipNotFoundError, FileNotFoundError) as exc:
            if saved_upload is not None:
                saved_upload.unlink(missing_ok=True)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (JobValidationError, ValueError) as exc:
            if saved_upload is not None:
                saved_upload.unlink(missing_ok=True)
            status_code = 503 if "GROQ_API_KEY" in str(exc) else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        except RuntimeError as exc:
            if saved_upload is not None:
                saved_upload.unlink(missing_ok=True)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "clip": clip_dict,
            "job": manager.get_job(job_id).to_public_dict(),
        }

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/audio")
    def api_get_clip_audio(
        job_id: str,
        clip_id: str,
        download: bool = False,
    ) -> FileResponse:
        try:
            audio_path = manager.get_clip_audio_path(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError, FileNotFoundError, JobValidationError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        media_type = _resolve_audio_media_type(audio_path)
        if download:
            return FileResponse(
                path=audio_path,
                media_type=media_type,
                filename=audio_path.name,
                content_disposition_type="attachment",
            )
        return FileResponse(
            path=audio_path,
            media_type=media_type,
            content_disposition_type="inline",
        )

    @app.delete("/api/jobs/{job_id}/clips/{clip_id}/audio")
    async def api_delete_clip_audio(
        job_id: str,
        clip_id: str,
    ) -> dict[str, Any]:
        try:
            clip_dict = await run_in_threadpool(manager.remove_clip_audio, job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (JobValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "clip": clip_dict,
            "job": manager.get_job(job_id).to_public_dict(),
        }

    @app.get("/api/music")
    async def api_list_music() -> dict[str, list[dict[str, Any]]]:
        tracks = await run_in_threadpool(_list_music_tracks, manager.music_dir)
        return {"tracks": tracks}

    @app.post("/api/music", status_code=201)
    async def api_upload_music(request: Request) -> JSONResponse:
        track_info = await _save_media_library_upload(
            request,
            target_dir=manager.music_dir,
            sanitizer=sanitize_music_upload_filename,
            media_label="music",
        )
        return JSONResponse(
            status_code=201,
            content={"track": track_info, "filename": track_info["filename"]},
        )

    @app.get("/api/backgrounds")
    async def api_list_backgrounds() -> dict[str, list[dict[str, Any]]]:
        backgrounds = await run_in_threadpool(
            _list_background_clips, manager.backgrounds_dir
        )
        return {"backgrounds": backgrounds}

    @app.post("/api/backgrounds", status_code=201)
    async def api_upload_background(request: Request) -> JSONResponse:
        bg_info = await _save_media_library_upload(
            request,
            target_dir=manager.backgrounds_dir,
            sanitizer=sanitize_background_upload_filename,
            media_label="background",
        )
        return JSONResponse(
            status_code=201,
            content={"background": bg_info, "filename": bg_info["filename"]},
        )

    @app.get("/api/brand-kits")
    def api_list_brand_kits() -> dict[str, Any]:
        kits: list[dict[str, Any]] = []
        for preset_name in list_brand_presets(resolved_presets_dir):
            try:
                kit = load_brand_preset(preset_name, presets_dir=resolved_presets_dir)
                kits.append(kit.model_dump())
            except (FileNotFoundError, ValueError, PydanticValidationError):
                continue
        return {
            "brand_kits": kits,
            "presets": [item["name"] for item in kits],
        }

    @app.post("/api/brand-kits")
    def api_save_brand_kit(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw_name = payload.get("name")
        if not isinstance(raw_name, str):
            raise HTTPException(status_code=400, detail="Brand kit 'name' must be a string.")
        try:
            safe_name = sanitize_brand_kit_name(raw_name)
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        for color_field in _COLOR_FIELDS:
            if color_field in payload and payload[color_field] is not None:
                try:
                    _normalize_ass_color(str(payload[color_field]))
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

        normalized_payload: dict[str, Any] = {**payload, "name": safe_name}
        for clip_field in ("intro_clip", "outro_clip"):
            if clip_field in normalized_payload:
                normalized_payload[clip_field] = _normalize_optional_clip_ref(
                    normalized_payload[clip_field], clip_field
                )

        try:
            kit = BrandKit.model_validate(normalized_payload)
        except PydanticValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        resolved_presets_dir.mkdir(parents=True, exist_ok=True)
        target_path = (resolved_presets_dir / f"{safe_name}.json").resolve()
        if target_path.parent != resolved_presets_dir.resolve():
            raise HTTPException(status_code=400, detail="Invalid brand kit target path.")

        serialized = kit.model_dump_json(indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_name}.", dir=resolved_presets_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        os.replace(tmp_path, target_path)

        return {
            "brand_kit": kit.model_dump(),
            "name": kit.name,
            "presets": list_brand_presets(resolved_presets_dir),
        }

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/upload")
    async def api_upload_clip(
        job_id: str,
        clip_id: str,
        body: UploadTriggerBody | None = Body(default=None),
    ) -> dict[str, Any]:
        try:
            record, clip, state = manager.get_clip_and_state(job_id, clip_id)
        except (JobNotFoundError, ClipNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if (
            state.render_status != "rendered"
            or state.render_result is None
            or not state.render_result.output_path
            or not Path(state.render_result.output_path).is_file()
        ):
            raise HTTPException(
                status_code=400,
                detail="Clip must be rendered to an existing .mp4 file before uploading.",
            )

        payload = body or UploadTriggerBody()
        privacy_status = payload.privacy_status or cfg.upload.privacy_status
        publish_at = (payload.publish_at or "").strip() or None
        if publish_at and privacy_status != "private":
            raise HTTPException(
                status_code=400,
                detail="Scheduled publishing (publish_at) requires privacy_status='private'.",
            )

        metadata = {
            "title": (payload.title or clip.title or record.title or "My Short #Shorts").strip(),
            "description": (
                payload.description
                if payload.description is not None
                else (clip.description or "#Shorts")
            ),
            "tags": _normalize_upload_tags(payload.tags, clip.hashtags),
            "category_id": payload.category_id or cfg.upload.category_id,
            "privacy_status": privacy_status,
            "publish_at": publish_at,
            "made_for_kids": (
                payload.made_for_kids
                if payload.made_for_kids is not None
                else cfg.upload.made_for_kids
            ),
        }

        manager.set_upload_state(
            job_id,
            clip_id,
            upload_status="uploading",
            upload_result=None,
            emit_event=False,
        )

        try:
            result = await run_in_threadpool(
                _perform_upload,
                cfg,
                state.render_result.output_path,
                metadata,
            )
        except (FileNotFoundError, ImportError) as exc:
            manager.set_upload_state(
                job_id,
                clip_id,
                upload_status="failed",
                upload_result={"error": str(exc)},
                emit_event=False,
            )
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            manager.set_upload_state(
                job_id,
                clip_id,
                upload_status="failed",
                upload_result={"error": str(exc)},
                emit_event=False,
            )
            raise HTTPException(status_code=502, detail=f"Upload failed: {exc}") from exc

        updated_clip = manager.set_upload_state(
            job_id,
            clip_id,
            upload_status="uploaded",
            upload_result=result,
            emit_event=True,
        )
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "upload_status": "uploaded",
            "upload_result": result,
            "clip": updated_clip,
        }

    @app.get("/api/ui-schema")
    def api_ui_schema() -> dict[str, Any]:
        return build_ui_schema(
            cfg,
            presets_dir=resolved_presets_dir,
            max_parallel_jobs=manager.max_parallel_jobs,
        )

    @app.get("/api/storage")
    def api_storage() -> dict[str, Any]:
        return get_storage_breakdown(
            cfg,
            ram_cache_count=manager.ram_cache_count,
            ram_cache_limit=manager.ram_cache_limit,
        )

    @app.post("/api/storage/clear-raw")
    def api_storage_clear_raw() -> JSONResponse:
        try:
            payload = clear_raw_storage(cfg, job_manager=manager)
        except StorageLockedError as exc:
            return JSONResponse(
                status_code=409,
                content={"detail": str(exc), "locked_files": exc.locked_files},
            )
        return JSONResponse(status_code=200, content=payload)

    @app.post("/api/storage/purge-all")
    def api_storage_purge_all() -> JSONResponse:
        try:
            payload = purge_all_storage(cfg, job_manager=manager)
        except StorageLockedError as exc:
            return JSONResponse(
                status_code=409,
                content={"detail": str(exc), "locked_files": exc.locked_files},
            )
        return JSONResponse(status_code=200, content=payload)

    @app.get("/api/collections")
    def api_list_collections() -> dict[str, Any]:
        return {"collections": list_collections(cfg)}

    @app.post("/api/collections", status_code=201)
    def api_create_collection(body: CreateCollectionBody) -> JSONResponse:
        try:
            item = create_collection(cfg, body.slug)
        except StorageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CollectionExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(status_code=201, content=item)

    @app.delete("/api/collections/{slug}")
    def api_delete_collection(slug: str) -> JSONResponse:
        try:
            result = delete_collection(cfg, slug, job_manager=manager)
        except StorageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CollectionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except StorageLockedError as exc:
            return JSONResponse(
                status_code=409,
                content={"detail": str(exc), "locked_files": exc.locked_files},
            )
        return JSONResponse(status_code=200, content=result)

    return app


app = create_app()

__all__ = ["app", "create_app"]
