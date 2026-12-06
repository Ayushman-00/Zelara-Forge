"""Headless CLI entry point for Zelara Forge."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import time
import traceback
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import uvicorn

from src.ass_builder import list_brand_presets
from src.config import AppSettings, load_settings
from src.contracts import AnalyzeResult, RenderResult
from src.pipeline import analyze, render_selected, resolve_brand_kit
from src.uploader import get_uploader


def _split_csv_or_list(raw_items: Sequence[str] | None) -> list[str] | None:
    if not raw_items:
        return None
    parsed: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    return parsed or None


def create_server_app(*, settings: AppSettings | None = None) -> Any:
    """Create a minimal FastAPI ASGI app when ``src.server`` is not present."""
    from fastapi import FastAPI

    cfg = settings if settings is not None else load_settings()
    app = FastAPI(title="Zelara Forge", version="0.2.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/presets")
    def presets() -> dict[str, list[str]]:
        return {"presets": list_brand_presets()}

    @app.get("/config")
    def config_summary() -> dict[str, Any]:
        return {
            "transcription_model": cfg.transcription.model,
            "llm_provider": cfg.llm.provider,
            "llm_model": cfg.llm.model,
            "target_width": cfg.render.target_width,
            "target_height": cfg.render.target_height,
            "fps": cfg.render.fps,
        }

    return app


def _resolve_serve_app(settings: AppSettings) -> Any:
    try:
        server_mod = importlib.import_module("src.web.server")
    except ModuleNotFoundError as exc:
        if exc.name not in {"src.web", "src.web.server"}:
            raise
        return create_server_app(settings=settings)

    app = getattr(server_mod, "app", None)
    return app if app is not None else create_server_app(settings=settings)


def _add_shared_render_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum number of top-scoring clips to render.",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="Brand preset name (e.g. spotlight, pillbox, minimal, neon) or JSON path.",
    )
    parser.add_argument(
        "--music",
        default=None,
        help="Optional background music track path or filename inside paths.music.",
    )
    parser.add_argument(
        "--no-jump-cuts",
        action="store_true",
        default=False,
        help="Disable silence and filler-word jump-cutting.",
    )
    parser.add_argument(
        "--no-captions",
        action="store_true",
        default=False,
        help="Disable burning .ass captions and hook banner.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write rendered Short MP4 files.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the headless ``argparse`` parser for all pipeline subcommands."""
    parser = argparse.ArgumentParser(
        prog="zelara-forge",
        description=(
            "Zelara Forge — Free, local-first vertical video studio & "
            "single-pass FFmpeg automation engine."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. analyze
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Ingest 16kHz audio, transcribe with Groq, and score highlight arcs.",
    )
    p_analyze.add_argument("--source", required=True, help="YouTube URL or local media file.")
    p_analyze.add_argument(
        "--prompt",
        default=None,
        help="Optional custom highlight filter prompt.",
    )
    p_analyze.add_argument("-o", "--output", default=None, help="Output AnalyzeResult JSON path.")
    p_analyze.add_argument("--config", default=None, help="Optional path to config.yaml.")

    # 2. render
    p_render = subparsers.add_parser(
        "render",
        help="Lazily download and render selected clips from an AnalyzeResult JSON file.",
    )
    p_render.add_argument("--analyze-file", required=True, help="Path to AnalyzeResult JSON.")
    p_render.add_argument(
        "--clips",
        nargs="+",
        default=None,
        help="Specific clip_id values to render (space or comma separated).",
    )
    _add_shared_render_args(p_render)
    p_render.add_argument("--config", default=None, help="Optional path to config.yaml.")

    # 3. run
    p_run = subparsers.add_parser(
        "run",
        help="Run end-to-end analyze followed by render_selected.",
    )
    p_run.add_argument("--source", required=True, help="YouTube URL or local media file.")
    p_run.add_argument("--prompt", default=None, help="Optional custom highlight filter prompt.")
    _add_shared_render_args(p_run)
    p_run.add_argument("--config", default=None, help="Optional path to config.yaml.")

    # 4. upload
    p_upload = subparsers.add_parser(
        "upload",
        help="Upload a rendered Short MP4 to YouTube via OAuth 2.0.",
    )
    p_upload.add_argument("--file", required=True, help="Path to rendered MP4 file.")
    p_upload.add_argument("--title", default=None, help="Video title.")
    p_upload.add_argument("--description", default=None, help="Video description.")
    p_upload.add_argument(
        "--tags",
        nargs="+",
        default=None,
        help="Video tags (space or comma separated).",
    )
    p_upload.add_argument(
        "--privacy",
        choices=["private", "public", "unlisted"],
        default=None,
        help="YouTube privacy status.",
    )
    p_upload.add_argument(
        "--publish-at",
        default=None,
        help="ISO 8601 scheduled publish timestamp (requires privacy=private).",
    )
    p_upload.add_argument("--meta", default=None, help="Optional metadata JSON path.")
    p_upload.add_argument("--config", default=None, help="Optional path to config.yaml.")

    # 5. serve
    p_serve = subparsers.add_parser(
        "serve",
        help="Start the FastAPI/Uvicorn server.",
    )
    p_serve.add_argument("--host", default=None, help="Bind host address.")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port number.")
    p_serve.add_argument("--config", default=None, help="Optional path to config.yaml.")

    # 6. watch
    p_watch = subparsers.add_parser(
        "watch",
        help="Watch a folder for .json job specs, run analyze + render + optional upload.",
    )
    p_watch.add_argument(
        "jobs_dir",
        help="Directory to watch for incoming .json job specification files.",
    )
    p_watch.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Polling interval in seconds when watching continuously (default: 5).",
    )
    p_watch.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="Process currently queued .json job specs once and exit.",
    )
    p_watch.add_argument("--config", default=None, help="Optional path to config.yaml.")

    # 7. mcp
    p_mcp = subparsers.add_parser(
        "mcp",
        help="Start the Zelara Forge MCP server over stdio JSON-RPC transport.",
    )
    p_mcp.add_argument("--config", default=None, help="Optional path to config.yaml.")

    return parser


def _handle_analyze(args: argparse.Namespace, cfg: AppSettings) -> int:
    result = analyze(args.source, custom_prompt=args.prompt, settings=cfg)
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = cfg.resolve_path(cfg.paths.logs) / f"{result.job_id}_analyze.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "job_id": result.job_id,
                "analyze_file": str(out_path),
                "candidate_count": len(result.candidates),
                "candidates": [
                    {
                        "clip_id": c.clip_id,
                        "start": c.start,
                        "end": c.end,
                        "virality_score": c.virality_score,
                        "title": c.title,
                    }
                    for c in result.candidates
                ],
            },
            indent=2,
        )
    )
    return 0


def _print_render_results(results: Sequence[RenderResult]) -> None:
    print(json.dumps([item.model_dump(mode="json") for item in results], indent=2))


def _handle_render(args: argparse.Namespace, cfg: AppSettings) -> int:
    analyze_path = Path(args.analyze_file)
    if not analyze_path.is_file():
        raise FileNotFoundError(f"Analyze file not found: {analyze_path}")
    analyze_result = AnalyzeResult.model_validate_json(analyze_path.read_text(encoding="utf-8"))

    kit = resolve_brand_kit(args.preset, settings=cfg, music_track=args.music)
    clip_ids = _split_csv_or_list(args.clips)
    results = render_selected(
        analyze_result,
        clip_ids=clip_ids,
        brand_kit=kit,
        settings=cfg,
        top_k=args.top_k,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        jump_cuts_enabled=False if args.no_jump_cuts else None,
        burn_captions=False if args.no_captions else None,
    )
    _print_render_results(results)
    return 0


def _handle_run(args: argparse.Namespace, cfg: AppSettings) -> int:
    analyze_result = analyze(args.source, custom_prompt=args.prompt, settings=cfg)
    kit = resolve_brand_kit(args.preset, settings=cfg, music_track=args.music)
    results = render_selected(
        analyze_result,
        brand_kit=kit,
        settings=cfg,
        top_k=args.top_k,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        jump_cuts_enabled=False if args.no_jump_cuts else None,
        burn_captions=False if args.no_captions else None,
    )
    _print_render_results(results)
    return 0


def _handle_upload(args: argparse.Namespace, cfg: AppSettings) -> int:
    metadata: dict[str, Any] = {}
    if args.meta:
        meta_path = Path(args.meta)
        if not meta_path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Metadata JSON must be an object: {meta_path}")
        metadata.update(loaded)
        if "tags" not in metadata and isinstance(metadata.get("hashtags"), list):
            metadata["tags"] = [
                str(tag).lstrip("#").strip()
                for tag in metadata["hashtags"]
                if str(tag).lstrip("#").strip()
            ]

    if args.title is not None:
        metadata["title"] = args.title
    if args.description is not None:
        metadata["description"] = args.description
    parsed_tags = _split_csv_or_list(args.tags)
    if parsed_tags is not None:
        metadata["tags"] = parsed_tags
    if args.privacy is not None:
        metadata["privacy_status"] = args.privacy
    if args.publish_at is not None:
        metadata["publish_at"] = args.publish_at

    uploader = get_uploader(cfg)
    response = uploader.upload(args.file, metadata)
    print(json.dumps(response, indent=2))
    return 0


def _handle_serve(args: argparse.Namespace, cfg: AppSettings) -> int:
    host = args.host if args.host is not None else cfg.server.host
    port = args.port if args.port is not None else cfg.server.port
    app = _resolve_serve_app(cfg)
    uvicorn.run(app, host=host, port=port)
    return 0


def _unique_archive_path(target_dir: Path, filename: str) -> Path:
    """Return a collision-free destination path inside ``target_dir``."""
    base = target_dir / filename
    if not base.exists():
        return base
    stem = base.stem
    suffix = base.suffix
    idx = 1
    while True:
        candidate = target_dir / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def _resolve_watch_source(spec: dict[str, Any]) -> str:
    """Extract required media source URL or file path from a watch job spec."""
    raw_source = spec.get("source")
    if isinstance(raw_source, str) and raw_source.strip():
        return raw_source.strip()
    raw_url = spec.get("url")
    if isinstance(raw_url, str) and raw_url.strip() and raw_url.strip().lower() != "local":
        return raw_url.strip()
    raise ValueError("Job spec must define a non-empty 'source' (or 'url') string.")


def _parse_optional_bool(value: Any, field_name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(f"Job spec field {field_name!r} must be a boolean or null.")


def _resolve_watch_upload(spec: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Normalize ``upload`` boolean/object and top-level metadata overrides."""
    raw_upload = spec.get("upload", False)
    overrides: dict[str, Any] = {}

    for key in (
        "title",
        "description",
        "tags",
        "privacy",
        "privacy_status",
        "publish_at",
        "category_id",
        "made_for_kids",
    ):
        if key in spec and spec[key] is not None:
            overrides[key] = spec[key]

    if isinstance(raw_upload, bool):
        return raw_upload, overrides
    if isinstance(raw_upload, dict):
        enabled = bool(raw_upload.get("enabled", False))
        for key, value in raw_upload.items():
            if key != "enabled" and value is not None:
                overrides[key] = value
        return enabled, overrides
    raise ValueError("Job spec field 'upload' must be a boolean or an object.")


def _normalize_tags(raw_tags: Any) -> list[str] | None:
    if raw_tags is None:
        return None
    if isinstance(raw_tags, str):
        return _split_csv_or_list([raw_tags])
    if isinstance(raw_tags, list):
        cleaned = [
            str(item).lstrip("#").strip()
            for item in raw_tags
            if str(item).lstrip("#").strip()
        ]
        return cleaned or None
    raise ValueError("Job spec field 'tags' must be a list of strings or comma-separated string.")


def _build_clip_upload_metadata(
    render_result: RenderResult,
    analyze_result: AnalyzeResult,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Assemble YouTube upload metadata for one rendered clip."""
    candidate = next(
        (c for c in analyze_result.candidates if c.clip_id == render_result.clip_id),
        None,
    )
    title = (
        str(overrides["title"]).strip()
        if isinstance(overrides.get("title"), str) and str(overrides["title"]).strip()
        else (candidate.title if candidate and candidate.title else analyze_result.title)
    ) or "My Short #Shorts"

    description = (
        str(overrides["description"]).strip()
        if isinstance(overrides.get("description"), str) and str(overrides["description"]).strip()
        else (candidate.description if candidate and candidate.description else "#Shorts")
    )

    tags = _normalize_tags(overrides.get("tags"))
    if tags is None and candidate is not None and candidate.hashtags:
        tags = _normalize_tags(candidate.hashtags)

    metadata: dict[str, Any] = {
        "title": title,
        "description": description,
    }
    if tags is not None:
        metadata["tags"] = tags

    privacy = overrides.get("privacy_status") or overrides.get("privacy")
    if isinstance(privacy, str) and privacy.strip():
        metadata["privacy_status"] = privacy.strip()
    if isinstance(overrides.get("publish_at"), str) and overrides["publish_at"].strip():
        metadata["publish_at"] = overrides["publish_at"].strip()
    if isinstance(overrides.get("category_id"), str) and overrides["category_id"].strip():
        metadata["category_id"] = overrides["category_id"].strip()
    if "made_for_kids" in overrides and isinstance(overrides["made_for_kids"], bool):
        metadata["made_for_kids"] = overrides["made_for_kids"]

    return metadata


def _process_watch_job(
    job_file: Path,
    cfg: AppSettings,
    *,
    done_dir: Path,
    failed_dir: Path,
) -> dict[str, Any]:
    """Execute one JSON job spec and move it to ``done/`` or ``failed/``."""
    try:
        raw_text = job_file.read_text(encoding="utf-8")
        spec = json.loads(raw_text)
        if not isinstance(spec, dict):
            raise ValueError(f"Job spec must be a JSON object: {job_file.name}")

        job_cfg = load_settings(spec["config"]) if spec.get("config") else cfg
        source = _resolve_watch_source(spec)

        prompt_raw = spec.get("prompt")
        custom_prompt = str(prompt_raw).strip() or None if isinstance(prompt_raw, str) else None

        raw_top_k = spec.get("top_k")
        if raw_top_k is not None:
            if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k <= 0:
                raise ValueError(f"Job spec 'top_k' must be a positive integer, got {raw_top_k!r}")
        top_k: int | None = raw_top_k

        raw_clips = spec.get("clips")
        if raw_clips is None:
            clip_ids: list[str] | None = None
        elif isinstance(raw_clips, str):
            clip_ids = _split_csv_or_list([raw_clips])
        elif isinstance(raw_clips, list):
            clip_ids = _split_csv_or_list([str(item) for item in raw_clips])
        else:
            raise ValueError(
                "Job spec 'clips' must be a list of clip IDs or comma-separated string."
            )

        preset_raw = spec.get("preset")
        preset = str(preset_raw).strip() or None if isinstance(preset_raw, str) else None

        music_raw = spec.get("music_track") if "music_track" in spec else spec.get("music")
        music_track = str(music_raw).strip() or None if isinstance(music_raw, str) else None

        jump_cuts = _parse_optional_bool(spec.get("jump_cuts"), "jump_cuts")
        if jump_cuts is None and spec.get("no_jump_cuts") is True:
            jump_cuts = False

        captions = _parse_optional_bool(spec.get("captions"), "captions")
        if captions is None and spec.get("no_captions") is True:
            captions = False

        raw_out_dir = spec.get("output_dir")
        output_dir = (
            Path(str(raw_out_dir).strip())
            if isinstance(raw_out_dir, str) and raw_out_dir.strip()
            else None
        )

        raw_job_id = spec.get("job_id") or spec.get("id")
        job_id = str(raw_job_id).strip() or None if isinstance(raw_job_id, str) else None

        upload_enabled, upload_overrides = _resolve_watch_upload(spec)

        analyze_result = analyze(
            source,
            custom_prompt=custom_prompt,
            settings=job_cfg,
            job_id=job_id,
        )
        kit = resolve_brand_kit(preset, settings=job_cfg, music_track=music_track)
        render_results = render_selected(
            analyze_result,
            clip_ids=clip_ids,
            brand_kit=kit,
            settings=job_cfg,
            top_k=top_k,
            output_dir=output_dir,
            jump_cuts_enabled=jump_cuts,
            burn_captions=captions,
        )

        upload_responses: list[dict[str, Any]] = []
        if upload_enabled and render_results:
            uploader = get_uploader(job_cfg)
            for res in render_results:
                meta = _build_clip_upload_metadata(res, analyze_result, upload_overrides)
                upload_responses.append(uploader.upload(res.output_path, meta))

        done_dest = _unique_archive_path(done_dir, job_file.name)
        shutil.move(str(job_file), str(done_dest))
        return {
            "file": job_file.name,
            "status": "done",
            "archived_to": str(done_dest),
            "job_id": analyze_result.job_id,
            "rendered_count": len(render_results),
            "uploaded_count": len(upload_responses),
        }
    except Exception as exc:
        failed_dest = _unique_archive_path(failed_dir, job_file.name)
        if job_file.exists():
            shutil.move(str(job_file), str(failed_dest))
        error_log = failed_dest.with_name(f"{failed_dest.stem}.error.log")
        timestamp = datetime.now(timezone.utc).isoformat()
        tb_text = traceback.format_exc()
        error_log.write_text(
            f"timestamp={timestamp}\njob_file={job_file.name}\n"
            f"error={type(exc).__name__}: {exc}\n\n{tb_text}",
            encoding="utf-8",
        )
        return {
            "file": job_file.name,
            "status": "failed",
            "archived_to": str(failed_dest),
            "error_log": str(error_log),
            "error": f"{type(exc).__name__}: {exc}",
        }


def watch_folder_once(jobs_dir: Path, cfg: AppSettings) -> list[dict[str, Any]]:
    """Process all pending ``*.json`` job specs currently in ``jobs_dir``."""
    watch_root = Path(jobs_dir)
    if watch_root.exists() and not watch_root.is_dir():
        raise NotADirectoryError(f"jobs_dir is not a directory: {watch_root}")

    done_dir = watch_root / "done"
    failed_dir = watch_root / "failed"
    watch_root.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)

    pending = sorted(
        (
            entry
            for entry in watch_root.iterdir()
            if entry.is_file() and entry.suffix.lower() == ".json"
        ),
        key=lambda entry: entry.name,
    )
    outcomes: list[dict[str, Any]] = []
    for job_file in pending:
        outcomes.append(
            _process_watch_job(
                job_file,
                cfg,
                done_dir=done_dir,
                failed_dir=failed_dir,
            )
        )
    return outcomes


def _handle_watch(args: argparse.Namespace, cfg: AppSettings) -> int:
    if args.interval <= 0:
        raise ValueError(f"--interval must be > 0, got {args.interval}")

    jobs_dir = Path(args.jobs_dir)
    if args.once:
        outcomes = watch_folder_once(jobs_dir, cfg)
        print(json.dumps(outcomes, indent=2))
        return 0

    try:
        while True:
            outcomes = watch_folder_once(jobs_dir, cfg)
            if outcomes:
                print(json.dumps(outcomes, indent=2), flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


def _handle_mcp(args: argparse.Namespace, cfg: AppSettings) -> int:
    del args  # Configuration has already been loaded via args.config.
    from src.mcp_server import run_stdio_server

    return run_stdio_server(settings=cfg)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "mcp":
        from src.mcp_server import configure_stderr_logging

        configure_stderr_logging()

    cfg = load_settings(args.config)

    handlers = {
        "analyze": _handle_analyze,
        "render": _handle_render,
        "run": _handle_run,
        "upload": _handle_upload,
        "serve": _handle_serve,
        "watch": _handle_watch,
        "mcp": _handle_mcp,
    }
    handler = handlers[args.command]
    return handler(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
