"""Headless CLI entry point for the Shorts automation pipeline."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Sequence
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
    app = FastAPI(title="Shorts Automation Pipeline", version="0.2.0")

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
        help="Brand preset name (e.g. hormozi, pillbox, minimal, neon) or JSON path.",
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
        prog="shorts-cli",
        description="Audio-first single-pass Shorts automation pipeline CLI.",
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


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_settings(args.config)

    handlers = {
        "analyze": _handle_analyze,
        "render": _handle_render,
        "run": _handle_run,
        "upload": _handle_upload,
        "serve": _handle_serve,
    }
    handler = handlers[args.command]
    return handler(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
