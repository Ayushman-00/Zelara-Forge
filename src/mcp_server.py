"""Stdio Model Context Protocol (MCP) server for Zelara Forge.

Exposes the audio-first analysis, transcript editing, single-pass FFmpeg
rendering, subtitle export, and YouTube scheduling workflow over MCP stdio
JSON-RPC transport by wrapping ``src.pipeline``, ``src.web.jobs.JobManager``,
and ``src.uploader``.

All Python logging is routed strictly to ``sys.stderr`` so ``sys.stdout``
remains pure JSON-RPC 2.0 traffic.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import sys
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

import anyio

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ModuleNotFoundError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[import-not-found,no-redef]
    from mcp.server.fastmcp.exceptions import (  # type: ignore[import-not-found,no-redef]
        ToolError,
    )

import src.uploader as uploader_mod
from src.config import AppSettings, load_settings
from src.contracts import AspectRatio
from src.web.jobs import ClipUIState, JobManager

logger = logging.getLogger(__name__)

_FnT = TypeVar("_FnT", bound=Callable[..., Any])

_VALID_PRIVACY_STATUSES = frozenset({"private", "public", "unlisted"})
_MCP_INSTRUCTIONS = (
    "Zelara Forge turns long-form YouTube URLs or local videos into social "
    "9:16, 1:1, 4:5, or 16:9 clips. Typical workflow: call zelara_analyze (with optional "
    "max_clips, analyze_start_sec/analyze_end_sec, custom_vocabulary, audio_path, "
    "and multimodal_mode) -> inspect word-indexed transcripts via zelara_get_job -> "
    "optionally attach or remove per-clip imported audio tracks via "
    "zelara_import_clip_audio / zelara_remove_clip_audio, generate A/B hook "
    "variants via zelara_generate_hook_variants, or refine clip boundaries, brand kit "
    "preset, aspect ratio, layout mode, retention background, hook banner, jump cuts, "
    "B-roll, punch zooms, profanity bleep, micro-SFX, color polish, progress bar, "
    "seamless loop, export quality, custom audio mode/volume, or background music via "
    "zelara_update_clip -> optionally translate via zelara_translate_clip -> render "
    "via zelara_render_clips -> extract cover via zelara_extract_cover, export "
    "subtitles/FCPXML via zelara_export_subtitles or zelara_export_fcpxml, or "
    "upload/schedule via zelara_schedule_youtube."
)


def configure_stderr_logging(level: int | str = logging.INFO) -> None:
    """Route all Python logging handlers strictly to ``sys.stderr``."""
    resolved_level = (
        getattr(logging, level.upper(), logging.INFO)
        if isinstance(level, str)
        else level
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logging.basicConfig(level=resolved_level, handlers=[handler], force=True)

    for maybe_logger in logging.Logger.manager.loggerDict.values():
        if not isinstance(maybe_logger, logging.Logger):
            continue
        for existing in maybe_logger.handlers:
            if isinstance(existing, logging.StreamHandler) and existing.stream is sys.stdout:
                existing.setStream(sys.stderr)


def _surface_tool_errors(fn: _FnT) -> _FnT:
    """Convert domain/validation/runtime exceptions into MCP ``ToolError`` messages."""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await fn(*args, **kwargs)
            except ToolError:
                raise
            except Exception as exc:
                logger.warning("Tool %s failed: %s", fn.__name__, exc)
                raise ToolError(str(exc)) from exc

        return _async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as exc:
            logger.warning("Tool %s failed: %s", fn.__name__, exc)
            raise ToolError(str(exc)) from exc

    return _sync_wrapper  # type: ignore[return-value]


class _MCPServerState:
    """Lazily holds the shared ``JobManager`` instance for one MCP server."""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        job_manager: JobManager | None = None,
    ) -> None:
        self._settings = settings
        self._manager = job_manager
        self._owns_manager = job_manager is None
        self._lock = threading.RLock()

    def get_manager(self) -> JobManager:
        with self._lock:
            if self._manager is None:
                cfg = self._settings if self._settings is not None else load_settings()
                self._manager = JobManager(cfg)
            return self._manager

    def shutdown(self) -> None:
        with self._lock:
            if self._owns_manager and self._manager is not None:
                self._manager.shutdown()


def create_mcp_server(
    *,
    settings: AppSettings | None = None,
    job_manager: JobManager | None = None,
) -> MCPServer:
    """Construct the Zelara Forge MCP server wrapping ``JobManager`` and ``uploader``."""
    configure_stderr_logging()
    state = _MCPServerState(settings=settings, job_manager=job_manager)

    @asynccontextmanager
    async def _lifespan(_server: Any) -> AsyncIterator[None]:
        try:
            yield
        finally:
            state.shutdown()

    server = MCPServer(
        name="zelara-forge",
        instructions=_MCP_INSTRUCTIONS,
        lifespan=_lifespan,
        log_level="WARNING",
    )
    # Re-apply strict stderr logging after MCPServer.__init__ calls configure_logging.
    configure_stderr_logging()

    @server.tool()
    @_surface_tool_errors
    async def zelara_analyze(
        source: str,
        custom_prompt: str | None = None,
        cookies_from_browser: str | None = None,
        max_clips: int | None = None,
        analyze_start_sec: float | None = None,
        analyze_end_sec: float | None = None,
        custom_vocabulary: list[str] | str | None = None,
        audio_path: str | None = None,
        multimodal_mode: str | None = None,
    ) -> dict[str, Any]:
        """Ingest 16kHz audio or visual keyframes, transcribe via Groq, and score ranked clips.

        Args:
            source: YouTube URL or local media file path.
            custom_prompt: Optional highlight curation focus prompt.
            cookies_from_browser: Optional browser name for yt-dlp cookies
                (e.g. chrome, edge, firefox, brave).
            max_clips: Optional explicit candidate cap (defaults to Auto duration scaling).
            analyze_start_sec: Optional start offset in seconds for timeframe trimming.
            analyze_end_sec: Optional end offset in seconds for timeframe trimming.
            custom_vocabulary: Optional domain jargon/proper nouns for Groq Whisper prompt.
            audio_path: Optional local audio track (.mp3/.wav/.m4a/.aac/.ogg/.flac)
                for voiceover/music narration analysis on silent or speech clips.
            multimodal_mode: Optional visual curation policy ('auto', 'always', or 'off').
        """
        cleaned_source = (source or "").strip()
        if not cleaned_source:
            raise ValueError("source must be a non-empty URL or local media file path.")

        cleaned_audio = audio_path.strip() or None if isinstance(audio_path, str) else None
        if audio_path is not None and not isinstance(audio_path, str):
            raise ValueError("audio_path must be a local file path string or null.")

        manager = state.get_manager()
        job_id = f"job-{uuid4().hex[:12]}"
        loop = asyncio.get_running_loop()
        queue = manager.subscribe(job_id, loop)
        try:
            create_kwargs: dict[str, Any] = {
                "job_id": job_id,
                "source": cleaned_source,
                "custom_prompt": custom_prompt,
                "cookies_from_browser": cookies_from_browser,
                "max_clips": max_clips,
                "analyze_start_sec": analyze_start_sec,
                "analyze_end_sec": analyze_end_sec,
                "custom_vocabulary": custom_vocabulary,
            }
            if cleaned_audio is not None:
                create_kwargs["imported_audio_path"] = cleaned_audio
            if multimodal_mode is not None:
                create_kwargs["multimodal_mode"] = multimodal_mode
            manager.create_analyze_job(**create_kwargs)
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                except TimeoutError:
                    current = manager.get_job(job_id)
                    if current.status in {"ready", "failed"}:
                        break
                    if manager._closed:
                        raise RuntimeError("JobManager closed before analysis completed.")
                    continue
                if item is None:
                    break
                data = item.get("data", {})
                if data.get("status") in {"ready", "failed"}:
                    break
        finally:
            manager.unsubscribe(job_id, loop, queue)

        record = manager.get_job(job_id)
        if record.status != "ready":
            raise RuntimeError(record.error or f"Analysis failed (status={record.status}).")

        ranked = record.sorted_candidates()
        return {
            "job_id": record.job_id,
            "status": record.status,
            "title": record.title,
            "duration_sec": record.duration_sec,
            "source_url": record.source_url,
            "source_path": record.source_path,
            "max_clips": record.max_clips,
            "analyze_start_sec": record.analyze_start_sec,
            "analyze_end_sec": record.analyze_end_sec,
            "analyzed_duration_sec": record.analyzed_duration_sec,
            "custom_vocabulary": list(record.custom_vocabulary),
            "has_voice": record.has_voice,
            "curation_mode": record.curation_mode,
            "imported_audio_path": record.imported_audio_path,
            "imported_audio_duration_sec": record.imported_audio_duration_sec,
            "clips_count": len(ranked),
            "clips": [
                {
                    "clip_id": clip.clip_id,
                    "title": clip.title,
                    "hook_banner": clip.hook_banner or clip.hook_line,
                    "start": clip.start,
                    "end": clip.end,
                    "duration_sec": round(clip.duration, 3),
                    "start_word_idx": clip.start_word_idx,
                    "end_word_idx": clip.end_word_idx,
                    "virality_score": clip.virality_score,
                    "selected": record.clip_states.get(clip.clip_id, ClipUIState()).selected,
                    "curation_mode": clip.curation_mode,
                    "custom_audio_path": clip.custom_audio_path,
                    "hook_rationale": (
                        clip.breakdown.rationale if clip.breakdown is not None else ""
                    ),
                    "breakdown": (
                        clip.breakdown.model_dump() if clip.breakdown is not None else None
                    ),
                }
                for clip in ranked
            ],
        }

    @server.tool()
    @_surface_tool_errors
    def zelara_list_jobs() -> dict[str, Any]:
        """List all persisted and active Zelara Forge jobs newest-first."""
        manager = state.get_manager()
        jobs = manager.list_jobs()
        return {
            "jobs_count": len(jobs),
            "jobs": jobs,
        }

    @server.tool()
    @_surface_tool_errors
    def zelara_get_job(job_id: str) -> dict[str, Any]:
        """Return full clip states and word-indexed transcript for a job."""
        manager = state.get_manager()
        record = manager.get_job(job_id)
        payload = record.to_public_dict()

        transcript = payload.get("transcript")
        if isinstance(transcript, dict):
            raw_words = transcript.get("words")
            if isinstance(raw_words, list):
                transcript["words"] = [
                    {"word_index": idx, **word}
                    for idx, word in enumerate(raw_words)
                ]

        for clip_dict in payload.get("clips", []):
            if not isinstance(clip_dict, dict):
                continue
            start_idx = clip_dict.get("start_word_idx")
            clip_words = clip_dict.get("words")
            if isinstance(start_idx, int) and isinstance(clip_words, list):
                clip_dict["words"] = [
                    {"word_index": start_idx + offset, **word}
                    for offset, word in enumerate(clip_words)
                ]

        return payload

    @server.tool()
    @_surface_tool_errors
    def zelara_update_clip(
        job_id: str,
        clip_id: str,
        start_word_idx: int | None = None,
        end_word_idx: int | None = None,
        preset: str | None = None,
        aspect_ratio: AspectRatio | None = None,
        layout_mode: str | None = None,
        retention_background: str | None = None,
        hook_banner: str | None = None,
        jump_cuts_enabled: bool | None = None,
        broll_enabled: bool | None = None,
        punch_zoom_enabled: bool | None = None,
        profanity_bleep_enabled: bool | None = None,
        music_file: str | None = None,
        music_volume: float | None = None,
        micro_sfx_enabled: bool | None = None,
        color_polish_enabled: bool | None = None,
        progress_bar_enabled: bool | None = None,
        seamless_loop_enabled: bool | None = None,
        export_quality: str | None = None,
        custom_audio_mode: str | None = None,
        custom_audio_volume: float | None = None,
    ) -> dict[str, Any]:
        """Update frozen clip contracts and UI/render settings via ``JobManager``.

        Supported ``aspect_ratio`` values: ``"9:16"``, ``"1:1"``, ``"4:5"``, ``"16:9"``.
        Pass an empty string ``""`` for ``music_file`` or ``retention_background``
        to clear those configured library files.
        """
        updates: dict[str, Any] = {}
        raw_fields: dict[str, Any] = {
            "start_word_idx": start_word_idx,
            "end_word_idx": end_word_idx,
            "preset": preset,
            "aspect_ratio": aspect_ratio,
            "layout_mode": layout_mode,
            "retention_background": retention_background,
            "hook_banner": hook_banner,
            "jump_cuts_enabled": jump_cuts_enabled,
            "broll_enabled": broll_enabled,
            "punch_zoom_enabled": punch_zoom_enabled,
            "profanity_bleep_enabled": profanity_bleep_enabled,
            "music_file": music_file,
            "music_volume": music_volume,
            "micro_sfx_enabled": micro_sfx_enabled,
            "color_polish_enabled": color_polish_enabled,
            "progress_bar_enabled": progress_bar_enabled,
            "seamless_loop_enabled": seamless_loop_enabled,
            "export_quality": export_quality,
            "custom_audio_mode": custom_audio_mode,
            "custom_audio_volume": custom_audio_volume,
        }
        for key, value in raw_fields.items():
            if value is not None:
                updates[key] = value

        manager = state.get_manager()
        updated_clip = manager.patch_clip(job_id, clip_id, updates)
        return {
            "job_id": job_id,
            "clip": updated_clip,
        }

    @server.tool()
    @_surface_tool_errors
    async def zelara_generate_hook_variants(
        job_id: str,
        clip_id: str,
    ) -> dict[str, Any]:
        """Generate 3 A/B hook banner & title variants (Contrarian/Curiosity/Outcome)."""
        manager = state.get_manager()
        variants, clip_dict = await anyio.to_thread.run_sync(
            functools.partial(manager.generate_clip_hook_variants, job_id, clip_id)
        )
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "variants": variants,
            "hook_variants": variants,
            "clip": clip_dict,
        }

    @server.tool()
    @_surface_tool_errors
    async def zelara_render_clips(job_id: str, clip_ids: list[str]) -> dict[str, Any]:
        """Trigger single-pass FFmpeg rendering for ``clip_ids`` and return MP4 metrics."""
        if not clip_ids:
            raise ValueError("clip_ids must contain at least one clip_id.")

        manager = state.get_manager()
        manager.get_job(job_id)

        loop = asyncio.get_running_loop()
        queue = manager.subscribe(job_id, loop)
        try:
            queued_ids, _ = manager.queue_render(job_id, clip_ids=clip_ids)
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                except TimeoutError:
                    if manager._closed:
                        raise RuntimeError("JobManager closed before rendering completed.")
                    snapshot = manager.get_job(job_id)
                    if all(
                        snapshot.clip_states.get(cid, ClipUIState()).render_status
                        in {"rendered", "failed"}
                        for cid in queued_ids
                    ):
                        break
                    continue
                if item is None:
                    raise RuntimeError("JobManager closed before rendering completed.")
                if item.get("event") == "render_complete":
                    data = item.get("data", {})
                    if data.get("clip_ids") == queued_ids:
                        break
        finally:
            manager.unsubscribe(job_id, loop, queue)

        rendered_clips: list[dict[str, Any]] = []
        for cid in queued_ids:
            _, _, clip_state = manager.get_clip_and_state(job_id, cid)
            if clip_state.render_status != "rendered" or clip_state.render_result is None:
                raise RuntimeError(
                    clip_state.render_error or f"Render failed for clip {cid!r}."
                )
            rr = clip_state.render_result
            rendered_clips.append(
                {
                    "clip_id": cid,
                    "output_path": rr.output_path,
                    "duration_sec": rr.duration_sec,
                    "encoder_used": rr.encoder_used,
                    "file_size_bytes": rr.file_size_bytes,
                    "cover_image_path": rr.cover_image_path,
                    "render_status": clip_state.render_status,
                }
            )

        return {
            "job_id": job_id,
            "rendered_count": len(rendered_clips),
            "rendered_clips": rendered_clips,
        }

    def _write_export_artifact(manager: JobManager, filename: str, content: str) -> Path:
        out_dir = manager.settings.resolve_path(manager.settings.paths.final)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        out_path.write_text(content, encoding="utf-8", newline="\n")
        return out_path

    @server.tool()
    @_surface_tool_errors
    def zelara_export_subtitles(
        job_id: str,
        clip_id: str,
        fmt: str = "srt",
    ) -> dict[str, Any]:
        """Export jump-cut-remapped ``.srt`` or ``.ass`` subtitles to file and return content."""
        manager = state.get_manager()
        content, filename = manager.export_clip_subtitles(job_id, clip_id, fmt=fmt)
        out_path = _write_export_artifact(manager, filename, content)
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "format": fmt.strip().lower(),
            "filename": filename,
            "subtitle_path": str(out_path),
            "content": content,
        }

    @server.tool()
    @_surface_tool_errors
    def zelara_export_fcpxml(
        job_id: str,
        clip_id: str,
    ) -> dict[str, Any]:
        """Export an NLE-ready ``.fcpxml`` timeline (DaVinci Resolve / Final Cut Pro)."""
        manager = state.get_manager()
        content, filename = manager.export_clip_fcpxml(job_id, clip_id)
        out_path = _write_export_artifact(manager, filename, content)
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "filename": filename,
            "fcpxml_path": str(out_path),
            "content": content,
        }

    @server.tool()
    @_surface_tool_errors
    async def zelara_translate_clip(
        job_id: str,
        clip_id: str,
        target_language: str | None = None,
        revert: bool = False,
    ) -> dict[str, Any]:
        """Translate a clip's transcript/title/hook or revert back to preserved originals."""
        manager = state.get_manager()
        clip_dict = await anyio.to_thread.run_sync(
            functools.partial(
                manager.translate_clip_words,
                job_id,
                clip_id,
                target_language=target_language,
                revert=revert,
            )
        )
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "translated_language": clip_dict.get("translated_language"),
            "clip": clip_dict,
        }

    @server.tool()
    @_surface_tool_errors
    async def zelara_extract_cover(
        job_id: str,
        clip_id: str,
        include_hook_banner: bool = True,
        hook_text: str | None = None,
    ) -> dict[str, Any]:
        """Score clip frames via MediaPipe/sharpness and extract a crisp cover ``.jpg``."""
        manager = state.get_manager()
        extraction, clip_dict = await anyio.to_thread.run_sync(
            functools.partial(
                manager.extract_clip_cover,
                job_id,
                clip_id,
                include_hook_banner=include_hook_banner,
                hook_text=hook_text,
            )
        )
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "cover_image_path": extraction.output_path,
            "timestamp": extraction.timestamp,
            "width": extraction.width,
            "height": extraction.height,
            "file_size_bytes": extraction.file_size_bytes,
            "score": extraction.score,
            "has_face": extraction.has_face,
            "hook_text_applied": extraction.hook_text_applied,
            "clip": clip_dict,
        }

    @server.tool()
    @_surface_tool_errors
    async def zelara_schedule_youtube(
        job_id: str,
        clip_id: str,
        publish_at: str | None = None,
        privacy: str = "private",
    ) -> dict[str, Any]:
        """Upload a rendered clip to YouTube via OAuth 2.0 with optional scheduled publish."""
        normalized_privacy = (privacy or "private").strip().lower()
        if normalized_privacy not in _VALID_PRIVACY_STATUSES:
            allowed = ", ".join(sorted(_VALID_PRIVACY_STATUSES))
            raise ValueError(f"Invalid privacy {privacy!r}; expected one of: {allowed}.")

        cleaned_publish_at = (publish_at or "").strip() or None
        if cleaned_publish_at and normalized_privacy != "private":
            raise ValueError("Scheduled publishing (publish_at) requires privacy='private'.")

        manager = state.get_manager()
        record, clip, clip_state = manager.get_clip_and_state(job_id, clip_id)
        if (
            clip_state.render_status != "rendered"
            or clip_state.render_result is None
            or not clip_state.render_result.output_path
            or not Path(clip_state.render_result.output_path).is_file()
        ):
            raise FileNotFoundError(
                f"Clip {clip_id!r} in job {job_id!r} must be rendered to an existing .mp4 "
                "file before uploading."
            )

        output_path = clip_state.render_result.output_path
        cfg = manager.settings
        tags = [
            tag.lstrip("#").strip()
            for tag in clip.hashtags
            if tag.lstrip("#").strip()
        ] or ["shorts"]
        metadata: dict[str, Any] = {
            "title": (clip.title or record.title or "My Short #Shorts").strip(),
            "description": clip.description or "#Shorts",
            "tags": tags,
            "category_id": cfg.upload.category_id,
            "privacy_status": normalized_privacy,
            "publish_at": cleaned_publish_at,
            "made_for_kids": cfg.upload.made_for_kids,
        }

        manager.set_upload_state(
            job_id,
            clip_id,
            upload_status="uploading",
            upload_result=None,
            emit_event=False,
        )
        try:
            def _do_upload() -> dict[str, Any]:
                uploader = uploader_mod.get_uploader(cfg)
                return uploader.upload(output_path, metadata)

            result = await anyio.to_thread.run_sync(_do_upload)
        except Exception as exc:
            manager.set_upload_state(
                job_id,
                clip_id,
                upload_status="failed",
                upload_result={"error": str(exc)},
                emit_event=False,
            )
            raise

        manager.set_upload_state(
            job_id,
            clip_id,
            upload_status="uploaded",
            upload_result=result,
            emit_event=True,
        )
        video_id = str(result.get("id") or "")
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "upload_status": "uploaded",
            "privacy": normalized_privacy,
            "publish_at": cleaned_publish_at,
            "video_id": video_id,
            "youtube_url": f"https://youtube.com/watch?v={video_id}" if video_id else "",
            "upload_result": result,
        }

    @server.tool()
    @_surface_tool_errors
    async def zelara_import_clip_audio(
        job_id: str,
        clip_id: str,
        audio_path: str,
        audio_mode: str = "replace",
        audio_volume: float = 1.0,
    ) -> dict[str, Any]:
        """Attach a local audio track to a Short clip, transcribe via Groq, and align subtitles."""
        cleaned_audio = (audio_path or "").strip() if isinstance(audio_path, str) else ""
        if not cleaned_audio:
            raise ValueError("audio_path must be a non-empty local audio file path.")
        manager = state.get_manager()
        clip_dict = await anyio.to_thread.run_sync(
            functools.partial(
                manager.attach_clip_audio,
                job_id,
                clip_id,
                cleaned_audio,
                audio_mode=audio_mode,  # type: ignore[arg-type]
                audio_volume=audio_volume,
            )
        )
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "clip": clip_dict,
        }

    @server.tool()
    @_surface_tool_errors
    def zelara_remove_clip_audio(
        job_id: str,
        clip_id: str,
    ) -> dict[str, Any]:
        """Detach an imported audio track from a Short clip and restore original subtitles."""
        manager = state.get_manager()
        clip_dict = manager.remove_clip_audio(job_id, clip_id)
        return {
            "job_id": job_id,
            "clip_id": clip_id,
            "clip": clip_dict,
        }

    return server


mcp = create_mcp_server()


def run_stdio_server(
    *,
    settings: AppSettings | None = None,
    job_manager: JobManager | None = None,
) -> int:
    """Launch the Zelara Forge MCP server over stdio transport."""
    configure_stderr_logging()
    if settings is None and job_manager is None:
        server = mcp
    else:
        server = create_mcp_server(settings=settings, job_manager=job_manager)
    configure_stderr_logging()
    logger.info("Starting Zelara Forge MCP stdio server")
    server.run(transport="stdio")
    return 0


__all__ = [
    "configure_stderr_logging",
    "create_mcp_server",
    "mcp",
    "run_stdio_server",
]


if __name__ == "__main__":
    raise SystemExit(run_stdio_server())
