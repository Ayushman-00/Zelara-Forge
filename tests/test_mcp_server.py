"""Unit and real stdio JSON-RPC subprocess tests for Zelara Forge MCP server."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import tomllib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import cli
import src.mcp_server as mcp_server_mod
import src.pipeline as pipeline_mod
from src.config import PROJECT_ROOT, AppSettings, PathsConfig
from src.contracts import (
    AnalyzeResult,
    ClipCandidate,
    RenderResult,
    Transcript,
    ViralityBreakdown,
    WordToken,
)
from src.web.jobs import ClipRenderResultInfo, ClipUIState, JobManager, JobRecord

_EXPECTED_TOOLS = {
    "zelara_analyze",
    "zelara_list_jobs",
    "zelara_get_job",
    "zelara_update_clip",
    "zelara_render_clips",
    "zelara_export_subtitles",
    "zelara_export_fcpxml",
    "zelara_translate_clip",
    "zelara_extract_cover",
    "zelara_generate_hook_variants",
    "zelara_schedule_youtube",
    "zelara_import_clip_audio",
    "zelara_remove_clip_audio",
}

_BANNED_TERMS = (
    "faster_whisper",
    "faster-whisper",
    "openai-whisper",
    "openai_whisper",
    "ctranslate2",
    "torch",
    "ollama",
    "youtube_transcript_api",
    "youtube-transcript-api",
    "webvtt",
    "streamlit",
    "customtkinter",
    "cv2",
    "videowriter",
    "llama-3.3-70b",
    "gemini-2.5-flash",
)


def _make_settings(tmp_path: Path) -> AppSettings:
    paths = PathsConfig(
        downloads=tmp_path / "downloads",
        raw=tmp_path / "raw",
        output=tmp_path / "output",
        library=tmp_path / "library",
        clips=tmp_path / "output" / "clips",
        final=tmp_path / "output" / "final",
        logs=tmp_path / "output" / "logs",
        music=tmp_path / "music",
        backgrounds=tmp_path / "backgrounds",
        credentials=tmp_path / "credentials",
        fonts=PROJECT_ROOT / "assets" / "fonts",
    )
    return AppSettings(
        groq_api_key="test-groq-key",
        gemini_api_key="",
        paths=paths,
    )


def _write_test_config_yaml(tmp_path: Path) -> Path:
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "paths:",
                f"  downloads: {json.dumps(str(tmp_path / 'downloads'))}",
                f"  clips: {json.dumps(str(tmp_path / 'output' / 'clips'))}",
                f"  final: {json.dumps(str(tmp_path / 'output' / 'final'))}",
                f"  logs: {json.dumps(str(tmp_path / 'output' / 'logs'))}",
                f"  music: {json.dumps(str(tmp_path / 'music'))}",
                f"  backgrounds: {json.dumps(str(tmp_path / 'backgrounds'))}",
                f"  credentials: {json.dumps(str(tmp_path / 'credentials'))}",
                f"  fonts: {json.dumps(str(PROJECT_ROOT / 'assets' / 'fonts'))}",
                "broll:",
                "  enabled: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg_path


def _sample_words() -> list[WordToken]:
    return [
        WordToken(word="AI", start=0.0, end=0.5, probability=0.98),
        WordToken(word="changes", start=0.5, end=1.0, probability=0.97),
        WordToken(word="everything", start=1.0, end=1.8, probability=0.96),
        WordToken(word="right", start=2.0, end=2.5, probability=0.95),
        WordToken(word="now.", start=2.5, end=3.2, probability=0.99),
        WordToken(word="Watch", start=4.0, end=4.5, probability=0.97),
        WordToken(word="this", start=4.5, end=5.0, probability=0.96),
        WordToken(word="demo.", start=5.0, end=5.8, probability=0.98),
    ]


def _sample_analyze_result(tmp_path: Path, job_id: str = "job-mcp-1") -> AnalyzeResult:
    words = _sample_words()
    src_video = tmp_path / "source.mp4"
    src_video.write_bytes(b"fake-source-mp4")
    audio_file = tmp_path / "audio.mp3"
    audio_file.write_bytes(b"fake-audio-mp3")

    clip_low = ClipCandidate(
        clip_id="clip-02",
        start=4.0,
        end=5.8,
        start_word_idx=5,
        end_word_idx=7,
        hook_line="Watch Demo",
        hook_banner="WATCH DEMO",
        title="Second Clip",
        description="Second clip desc",
        hashtags=["#demo"],
        emphasis_words=["demo"],
        virality_score=74.0,
        breakdown=ViralityBreakdown(
            hook=18,
            flow=19,
            emotion=18,
            shareability=19,
            composite=74.0,
            rationale="Solid demo payoff.",
        ),
        transcript_text="Watch this demo.",
        words=words[5:8],
    )
    clip_high = ClipCandidate(
        clip_id="clip-01",
        start=0.0,
        end=3.2,
        start_word_idx=0,
        end_word_idx=4,
        hook_line="AI Changes Everything",
        hook_banner="AI CHANGES EVERYTHING",
        title="Top Viral Clip",
        description="Strong opening statement",
        hashtags=["#ai", "#shorts"],
        emphasis_words=["everything"],
        virality_score=91.5,
        breakdown=ViralityBreakdown(
            hook=24,
            flow=23,
            emotion=22,
            shareability=22,
            composite=91.5,
            rationale="High-urgency opening hook.",
        ),
        transcript_text="AI changes everything right now.",
        words=words[0:5],
    )
    return AnalyzeResult(
        job_id=job_id,
        source_url="https://youtube.com/watch?v=demo123",
        source_path=str(src_video),
        audio_path=str(audio_file),
        title="AI Keynote",
        duration_sec=6.0,
        transcript=Transcript(
            source_id="demo123",
            language="en",
            duration_sec=6.0,
            words=words,
            text=" ".join(w.word for w in words),
        ),
        candidates=[clip_low, clip_high],
    )


def _seed_job_on_disk(
    cfg: AppSettings,
    tmp_path: Path,
    *,
    job_id: str = "job-seeded-mcp",
    rendered: bool = True,
) -> Path:
    sample = _sample_analyze_result(tmp_path, job_id=job_id)
    out_mp4 = cfg.resolve_path(cfg.paths.final) / f"{job_id}_clip-01.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(b"rendered-mp4-payload")

    clip_states: dict[str, ClipUIState] = {}
    if rendered:
        clip_states["clip-01"] = ClipUIState(
            selected=True,
            render_status="rendered",
            render_progress=100,
            render_result=ClipRenderResultInfo(
                output_path=str(out_mp4),
                duration_sec=3.2,
                encoder_used="libx264",
                file_size_bytes=out_mp4.stat().st_size,
                video_url=f"/api/jobs/{job_id}/clips/clip-01/video",
            ),
        )
    clip_states["clip-02"] = ClipUIState()

    rec = JobRecord(
        job_id=sample.job_id,
        status="ready",
        stage="ready",
        progress=100,
        source_url=sample.source_url,
        source_path=sample.source_path,
        audio_path=sample.audio_path,
        title=sample.title,
        duration_sec=sample.duration_sec,
        transcript=sample.transcript,
        candidates=sample.candidates,
        clip_states=clip_states,
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_file = jobs_dir / f"{job_id}.json"
    job_file.write_text(json.dumps(rec.to_disk_dict(), indent=2), encoding="utf-8")
    return out_mp4


def _decode_call_tool_result(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None) or []
    assert content, f"Expected non-empty MCP tool result content: {result!r}"
    return json.loads(content[0].text)


def _decode_jsonrpc_tool_payload(response: dict[str, Any]) -> dict[str, Any]:
    assert "error" not in response, f"Unexpected JSON-RPC error: {response}"
    result = response["result"]
    assert not result.get("isError", False), f"Tool returned isError=True: {result}"
    if isinstance(result.get("structuredContent"), dict):
        return result["structuredContent"]
    return json.loads(result["content"][0]["text"])


class _StdioJsonRpcClient:
    """Line-delimited JSON-RPC client for verifying strict stdout purity."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self.proc = proc
        self.raw_stdout_lines: list[bytes] = []
        self.stderr_chunks: list[bytes] = []
        self._stdout_queue: queue.Queue[bytes | None] = queue.Queue()
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in iter(self.proc.stdout.readline, b""):
                self.raw_stdout_lines.append(line)
                self._stdout_queue.put(line)
        finally:
            self._stdout_queue.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for chunk in iter(lambda: self.proc.stderr.read(4096), b""):
            self.stderr_chunks.append(chunk)

    def send(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        encoded = (json.dumps(payload) + "\n").encode("utf-8")
        self.proc.stdin.write(encoded)
        self.proc.stdin.flush()

    def request(
        self,
        req_id: int,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)

        while True:
            try:
                raw_line = self._stdout_queue.get(timeout=15.0)
            except queue.Empty as exc:
                stderr_text = b"".join(self.stderr_chunks).decode("utf-8", errors="replace")
                raise TimeoutError(
                    f"Timed out waiting for JSON-RPC response to {method!r}.\n"
                    f"STDERR:\n{stderr_text}"
                ) from exc

            if raw_line is None:
                stderr_text = b"".join(self.stderr_chunks).decode("utf-8", errors="replace")
                raise EOFError(
                    f"MCP server closed stdout before answering {method!r}.\n"
                    f"STDERR:\n{stderr_text}"
                )

            decoded = raw_line.decode("utf-8").strip()
            assert decoded, f"Unexpected empty line on MCP stdout: {raw_line!r}"
            parsed = json.loads(decoded)
            assert parsed.get("jsonrpc") == "2.0"
            if parsed.get("id") == req_id:
                return parsed

    def close_and_assert_pure_stdout(self) -> tuple[int, str]:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            self.proc.stdin.close()
        rc = self.proc.wait(timeout=15.0)
        self._stdout_thread.join(timeout=5.0)
        self._stderr_thread.join(timeout=5.0)

        assert self.raw_stdout_lines, "Expected JSON-RPC output lines on stdout"
        for raw_line in self.raw_stdout_lines:
            text = raw_line.decode("utf-8")
            assert text.endswith("\n"), f"Stdout frame missing trailing newline: {raw_line!r}"
            stripped = text.strip()
            assert stripped, "Found whitespace-only non-JSON-RPC line on stdout"
            parsed = json.loads(stripped)
            assert isinstance(parsed, dict)
            assert parsed.get("jsonrpc") == "2.0"

        stderr_text = b"".join(self.stderr_chunks).decode("utf-8", errors="replace")
        return rc, stderr_text


def test_pyproject_config_example_cli_and_guardrails() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert "mcp>=1.2.0" in deps

    example_path = PROJECT_ROOT / ".agents" / "mcp_config.example.json"
    assert example_path.is_file()
    raw_example = example_path.read_text(encoding="utf-8")
    example_json = json.loads(raw_example)
    server_cfg = example_json["mcpServers"]["zelara-forge"]
    assert isinstance(server_cfg["command"], str) and server_cfg["command"]
    assert server_cfg["args"][-1] == "mcp"
    assert server_cfg["args"][-2].endswith("cli.py")
    assert server_cfg["env"]["GROQ_API_KEY"].startswith("gsk_your_")
    assert server_cfg["env"]["PIXABAY_API_KEY"] == ""
    assert server_cfg["env"]["GEMINI_API_KEY"] == ""

    parser = cli.build_parser()
    parsed = parser.parse_args(["mcp", "--config", "custom.yaml"])
    assert parsed.command == "mcp"
    assert parsed.config == "custom.yaml"

    for path in (
        PROJECT_ROOT / "src" / "mcp_server.py",
        PROJECT_ROOT / "cli.py",
        example_path,
    ):
        text = path.read_text(encoding="utf-8")
        lowered = text.lower()
        for term in _BANNED_TERMS:
            assert term not in lowered, f"Banned term {term!r} found in {path}"
        if path.suffix == ".py":
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0].lower() not in {"cv2", "torch", "ollama"}
                elif isinstance(node, ast.ImportFrom):
                    assert (node.module or "").split(".")[0].lower() not in {
                        "cv2",
                        "torch",
                        "ollama",
                    }


def test_logging_routed_strictly_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    root_logger = logging.getLogger()
    orig_handlers = list(root_logger.handlers)
    orig_level = root_logger.level
    try:
        stdout_handler = logging.StreamHandler(sys.stdout)
        named_logger = logging.getLogger("zelara.test.stdout_guard")
        named_logger.addHandler(stdout_handler)
        root_logger.addHandler(stdout_handler)

        mcp_server_mod.configure_stderr_logging(logging.INFO)
        named_logger.info("mcp stderr routing check")
        logging.getLogger("zelara.root.check").warning("root stderr routing check")

        captured = capsys.readouterr()
        assert captured.out == ""
        assert "mcp stderr routing check" in captured.err
        assert "root stderr routing check" in captured.err
        assert all(
            not (isinstance(h, logging.StreamHandler) and h.stream is sys.stdout)
            for h in root_logger.handlers
        )
        assert all(
            not (isinstance(h, logging.StreamHandler) and h.stream is sys.stdout)
            for h in named_logger.handlers
        )
    finally:
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
        for h in orig_handlers:
            root_logger.addHandler(h)
        root_logger.setLevel(orig_level)


def test_mcp_tools_unit_end_to_end_and_error_paths(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    from src.cover_extractor import CoverExtractionResult

    cfg = _make_settings(tmp_path)
    music_dir = cfg.resolve_path(cfg.paths.music)
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "lofi.mp3").write_bytes(b"fake-mp3-bytes")
    bg_dir = cfg.resolve_path(cfg.paths.backgrounds)
    bg_dir.mkdir(parents=True, exist_ok=True)
    (bg_dir / "parkour.mp4").write_bytes(b"fake-bg-bytes")

    manager = JobManager(cfg)
    try:
        server = mcp_server_mod.create_mcp_server(settings=cfg, job_manager=manager)

        async def _exercise() -> None:
            tools = await server.list_tools()
            tool_names = {tool.name for tool in tools}
            assert tool_names == _EXPECTED_TOOLS

            def fake_analyze(
                source: str,
                custom_prompt: str | None = None,
                *,
                settings: AppSettings | None = None,
                job_id: str | None = None,
                work_dir: Path | None = None,
                **_: Any,
            ) -> AnalyzeResult:
                assert source == "https://www.youtube.com/watch?v=demo123"
                assert custom_prompt == "founder lessons"
                assert settings is not None
                assert settings.ingest.cookies_from_browser == "chrome"
                return _sample_analyze_result(tmp_path, job_id=job_id or "job-1")

            with patch.object(pipeline_mod, "analyze", side_effect=fake_analyze):
                analyze_res = await server.call_tool(
                    "zelara_analyze",
                    {
                        "source": "https://www.youtube.com/watch?v=demo123",
                        "custom_prompt": "founder lessons",
                        "cookies_from_browser": "chrome",
                    },
                )
            analyze_data = _decode_call_tool_result(analyze_res)
            job_id = analyze_data["job_id"]
            assert analyze_data["status"] == "ready"
            assert analyze_data["clips_count"] == 2
            assert [c["clip_id"] for c in analyze_data["clips"]] == ["clip-01", "clip-02"]
            assert analyze_data["clips"][0]["virality_score"] == 91.5
            assert analyze_data["clips"][0]["hook_rationale"] == "High-urgency opening hook."
            assert analyze_data["clips"][0]["duration_sec"] == 3.2

            list_data = _decode_call_tool_result(await server.call_tool("zelara_list_jobs", {}))
            assert list_data["jobs_count"] == 1
            assert list_data["jobs"][0]["job_id"] == job_id

            job_data = _decode_call_tool_result(
                await server.call_tool("zelara_get_job", {"job_id": job_id})
            )
            assert job_data["job_id"] == job_id
            assert job_data["transcript"]["words"][0]["word_index"] == 0
            assert job_data["transcript"]["words"][0]["word"] == "AI"
            assert job_data["clips"][0]["words"][0]["word_index"] == 0

            update_data = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_update_clip",
                    {
                        "job_id": job_id,
                        "clip_id": "clip-01",
                        "start_word_idx": 1,
                        "end_word_idx": 3,
                        "preset": "neon",
                        "aspect_ratio": "4:5",
                        "layout_mode": "retention_split",
                        "retention_background": "parkour.mp4",
                        "hook_banner": "TRIMMED HOOK",
                        "jump_cuts_enabled": False,
                        "broll_enabled": False,
                        "punch_zoom_enabled": True,
                        "profanity_bleep_enabled": True,
                        "music_file": "lofi.mp3",
                        "music_volume": 0.35,
                    },
                )
            )
            updated_clip = update_data["clip"]
            assert updated_clip["start_word_idx"] == 1
            assert updated_clip["end_word_idx"] == 3
            assert updated_clip["transcript_text"] == "changes everything right"
            assert updated_clip["preset"] == "neon"
            assert updated_clip["aspect_ratio"] == "4:5"
            assert updated_clip["layout_mode"] == "retention_split"
            assert updated_clip["retention_background"] == "parkour.mp4"
            assert updated_clip["hook_banner"] == "TRIMMED HOOK"
            assert updated_clip["jump_cuts_enabled"] is False
            assert updated_clip["broll_enabled"] is False
            assert updated_clip["punch_zoom_enabled"] is True
            assert updated_clip["profanity_bleep_enabled"] is True
            assert updated_clip["music_file"] == "lofi.mp3"
            assert updated_clip["music_volume"] == pytest.approx(0.35)

            # Clearing music_file / retention_background with "" works cleanly
            cleared = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_update_clip",
                    {
                        "job_id": job_id,
                        "clip_id": "clip-01",
                        "music_file": "",
                        "retention_background": "",
                        "layout_mode": "split",
                    },
                )
            )
            assert cleared["clip"]["music_file"] is None
            assert cleared["clip"]["retention_background"] is None

            # Render selected clip via JobManager + pipeline.render_selected
            captured_render: dict[str, Any] = {}

            def fake_render_selected(
                analyze_result: AnalyzeResult,
                clip_ids: list[str] | None = None,
                brand_kit: Any = None,
                *,
                settings: AppSettings | None = None,
                jump_cuts_enabled: bool | None = None,
                music_track: str | None = None,
                music_volume: float | None = None,
                **_: Any,
            ) -> list[RenderResult]:
                cid = clip_ids[0]
                captured_render["brand_kit_name"] = getattr(brand_kit, "name", str(brand_kit))
                captured_render["jump_cuts_enabled"] = jump_cuts_enabled
                captured_render["music_track"] = music_track
                captured_render["music_volume"] = music_volume
                out_dir = cfg.resolve_path(cfg.paths.final)
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / f"{analyze_result.job_id}_{cid}.mp4"
                out_file.write_bytes(b"rendered-video-bytes")
                return [
                    RenderResult(
                        job_id=analyze_result.job_id,
                        clip_id=cid,
                        output_path=str(out_file),
                        duration_sec=2.0,
                        encoder_used="h264_nvenc",
                        file_size_bytes=out_file.stat().st_size,
                    )
                ]

            with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
                render_data = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_render_clips",
                        {"job_id": job_id, "clip_ids": ["clip-01"]},
                    )
                )
            assert render_data["rendered_count"] == 1
            rendered_item = render_data["rendered_clips"][0]
            assert rendered_item["clip_id"] == "clip-01"
            assert Path(rendered_item["output_path"]).is_file()
            assert rendered_item["encoder_used"] == "h264_nvenc"
            assert rendered_item["duration_sec"] == 2.0
            assert captured_render["brand_kit_name"] == "neon"
            assert captured_render["jump_cuts_enabled"] is False

            # Export .srt and .ass subtitles
            srt_data = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_export_subtitles",
                    {"job_id": job_id, "clip_id": "clip-01", "fmt": "srt"},
                )
            )
            assert srt_data["format"] == "srt"
            assert Path(srt_data["subtitle_path"]).is_file()
            assert "changes everything" in srt_data["content"]
            assert "right" in srt_data["content"]

            ass_data = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_export_subtitles",
                    {"job_id": job_id, "clip_id": "clip-01", "fmt": "ass"},
                )
            )
            assert ass_data["format"] == "ass"
            assert Path(ass_data["subtitle_path"]).is_file()
            assert "[V4+ Styles]" in ass_data["content"]
            assert "TRIMMED HOOK" in ass_data["content"]

            # Export .fcpxml timeline matching 4:5 (1080x1350)
            fcpxml_data = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_export_fcpxml",
                    {"job_id": job_id, "clip_id": "clip-01"},
                )
            )
            assert Path(fcpxml_data["fcpxml_path"]).is_file()
            xml_root = ET.fromstring(fcpxml_data["content"])
            assert xml_root.tag == "fcpxml"
            fmt_node = xml_root.find("./resources/format")
            assert fmt_node is not None
            assert fmt_node.attrib["width"] == "1080"
            assert fmt_node.attrib["height"] == "1350"

            # Translate clip via mocked LLM provider and revert cleanly
            class _FakeMcpTranslator:
                provider_name = "groq"
                model_name = "openai/gpt-oss-120b"

                def generate_structured(
                    self,
                    *,
                    system_prompt: str,
                    user_prompt: str,
                    response_model: type[Any],
                    **_: Any,
                ) -> Any:
                    payload = {
                        "title": "Hinglish Short Title",
                        "hook_banner": "HINGLISH HOOK",
                        "phrases": [
                            {"phrase_index": 0, "translated_text": "abhi sab kuch badal raha"}
                        ],
                    }
                    return response_model.model_validate(payload)

            with patch("src.translator.get_llm_provider", return_value=_FakeMcpTranslator()):
                trans_data = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_translate_clip",
                        {
                            "job_id": job_id,
                            "clip_id": "clip-01",
                            "target_language": "Hinglish",
                        },
                    )
                )
            assert trans_data["translated_language"] == "Hinglish"
            assert trans_data["clip"]["title"] == "Hinglish Short Title"
            assert trans_data["clip"]["needs_rerender"] is True

            rev_data = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_translate_clip",
                    {"job_id": job_id, "clip_id": "clip-01", "revert": True},
                )
            )
            assert rev_data["translated_language"] is None
            assert rev_data["clip"]["title"] == "Top Viral Clip"

            # Extract cover .jpg via mocked extractor and persist cover_image_path
            mock_cover_path = Path(rendered_item["output_path"]).with_suffix(".cover.jpg")
            mock_cover_path.write_bytes(b"\xff\xd8\xffmock-cover-jpg")
            fake_cover_res = CoverExtractionResult(
                output_path=str(mock_cover_path),
                timestamp=1.2,
                width=1080,
                height=1350,
                file_size_bytes=mock_cover_path.stat().st_size,
                score=0.92,
                has_face=True,
                hook_text_applied="TRIMMED HOOK",
            )
            with patch("src.web.jobs.extract_cover_frame", return_value=fake_cover_res):
                cover_data = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_extract_cover",
                        {
                            "job_id": job_id,
                            "clip_id": "clip-01",
                            "include_hook_banner": True,
                        },
                    )
                )
            assert cover_data["cover_image_path"] == str(mock_cover_path)
            assert cover_data["score"] == pytest.approx(0.92)
            assert cover_data["has_face"] is True
            assert cover_data["clip"]["cover_url"] == f"/api/jobs/{job_id}/clips/clip-01/cover"

            # Schedule YouTube upload rejects non-private privacy with publish_at
            with pytest.raises(Exception, match="privacy='private'"):
                await server.call_tool(
                    "zelara_schedule_youtube",
                    {
                        "job_id": job_id,
                        "clip_id": "clip-01",
                        "publish_at": "2026-12-20T15:00:00Z",
                        "privacy": "public",
                    },
                )

            mock_uploader = MagicMock()
            mock_uploader.upload.return_value = {"id": "yt_mcp_999"}
            with patch("src.uploader.get_uploader", return_value=mock_uploader):
                yt_data = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_schedule_youtube",
                        {
                            "job_id": job_id,
                            "clip_id": "clip-01",
                            "publish_at": "2026-12-20T15:00:00Z",
                            "privacy": "private",
                        },
                    )
                )
            assert yt_data["upload_status"] == "uploaded"
            assert yt_data["video_id"] == "yt_mcp_999"
            assert yt_data["youtube_url"] == "https://youtube.com/watch?v=yt_mcp_999"
            assert yt_data["publish_at"] == "2026-12-20T15:00:00Z"

            # Verify failure paths fail loudly (no silent fallbacks)
            with patch.object(pipeline_mod, "analyze", side_effect=RuntimeError("Groq 429")):
                with pytest.raises(Exception, match="Groq 429"):
                    await server.call_tool("zelara_analyze", {"source": "local.mp4"})

            with pytest.raises(Exception):
                await server.call_tool("zelara_render_clips", {"job_id": job_id, "clip_ids": []})

        asyncio.run(_exercise())
    finally:
        manager.shutdown()


def test_real_cli_mcp_subprocess_initialize_list_and_seeded_calls(tmp_path: Path) -> None:
    cfg_path = _write_test_config_yaml(tmp_path)
    from src.config import load_settings

    cfg = load_settings(cfg_path)
    _seed_job_on_disk(cfg, tmp_path, job_id="job-subproc", rendered=True)
    music_dir = cfg.resolve_path(cfg.paths.music)
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "beat.mp3").write_bytes(b"beat-bytes")

    env = os.environ.copy()
    env["GROQ_API_KEY"] = "test-groq-key"
    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "cli.py"), "mcp", "--config", str(cfg_path)],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    client = _StdioJsonRpcClient(proc)

    try:
        init_resp = client.request(
            1,
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-stdio", "version": "1.0"},
            },
        )
        assert init_resp["result"]["serverInfo"]["name"] == "zelara-forge"
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        list_resp = client.request(2, "tools/list", {})
        tool_names = {tool["name"] for tool in list_resp["result"]["tools"]}
        assert tool_names == _EXPECTED_TOOLS

        jobs_resp = client.request(
            3, "tools/call", {"name": "zelara_list_jobs", "arguments": {}}
        )
        jobs_payload = _decode_jsonrpc_tool_payload(jobs_resp)
        assert jobs_payload["jobs_count"] == 1
        assert jobs_payload["jobs"][0]["job_id"] == "job-subproc"

        get_resp = client.request(
            4, "tools/call", {"name": "zelara_get_job", "arguments": {"job_id": "job-subproc"}}
        )
        get_payload = _decode_jsonrpc_tool_payload(get_resp)
        assert get_payload["transcript"]["words"][0]["word_index"] == 0
        assert get_payload["clips"][0]["clip_id"] == "clip-01"

        upd_resp = client.request(
            5,
            "tools/call",
            {
                "name": "zelara_update_clip",
                "arguments": {
                    "job_id": "job-subproc",
                    "clip_id": "clip-01",
                    "start_word_idx": 1,
                    "end_word_idx": 3,
                    "preset": "pillbox",
                    "layout_mode": "single",
                    "hook_banner": "STDIO HOOK",
                    "music_file": "beat.mp3",
                    "music_volume": 0.2,
                },
            },
        )
        upd_payload = _decode_jsonrpc_tool_payload(upd_resp)
        assert upd_payload["clip"]["needs_rerender"] is True
        assert upd_payload["clip"]["transcript_text"] == "changes everything right"

        sub_resp = client.request(
            6,
            "tools/call",
            {
                "name": "zelara_export_subtitles",
                "arguments": {"job_id": "job-subproc", "clip_id": "clip-01", "fmt": "srt"},
            },
        )
        sub_payload = _decode_jsonrpc_tool_payload(sub_resp)
        assert Path(sub_payload["subtitle_path"]).is_file()
        assert "changes everything" in sub_payload["content"]
        assert "right" in sub_payload["content"]

        fcpxml_resp = client.request(
            7,
            "tools/call",
            {
                "name": "zelara_export_fcpxml",
                "arguments": {"job_id": "job-subproc", "clip_id": "clip-01"},
            },
        )
        fcpxml_payload = _decode_jsonrpc_tool_payload(fcpxml_resp)
        assert Path(fcpxml_payload["fcpxml_path"]).is_file()
        assert "<fcpxml version=\"1.10\">" in fcpxml_payload["content"]

        err_resp = client.request(
            8,
            "tools/call",
            {"name": "zelara_get_job", "arguments": {"job_id": "missing-job-404"}},
        )
        assert err_resp["result"]["isError"] is True
        assert "missing-job-404" in err_resp["result"]["content"][0]["text"]
    finally:
        rc, _stderr_text = client.close_and_assert_pure_stdout()

    assert rc == 0


def test_real_stdio_jsonrpc_mocked_pipeline_tools_call_subprocess(tmp_path: Path) -> None:
    cfg_path = _write_test_config_yaml(tmp_path)
    harness = tmp_path / "mcp_mocked_harness.py"
    harness.write_text(
        f"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

sys.path.insert(0, {json.dumps(str(PROJECT_ROOT))})

import cli
import src.pipeline as pipeline_mod
from src.contracts import (
    AnalyzeResult,
    ClipCandidate,
    RenderResult,
    Transcript,
    ViralityBreakdown,
    WordToken,
)

TMP_ROOT = Path({json.dumps(str(tmp_path))})


def _fake_analyze(
    source: str,
    custom_prompt: str | None = None,
    *,
    job_id: str | None = None,
    **_: Any,
) -> AnalyzeResult:
    logging.getLogger("zelara.mock.analyze").info("mock analyze log %s", source)
    words = [
        WordToken(word="Hello", start=0.0, end=0.4, probability=0.99),
        WordToken(word="Zelara", start=0.4, end=0.9, probability=0.98),
        WordToken(word="Forge", start=0.9, end=1.4, probability=0.99),
        WordToken(word="world.", start=1.4, end=2.0, probability=0.97),
    ]
    src_mp4 = TMP_ROOT / "local_source.mp4"
    src_mp4.write_bytes(b"src-bytes")
    audio_mp3 = TMP_ROOT / "local_audio.mp3"
    audio_mp3.write_bytes(b"aud-bytes")
    cand = ClipCandidate(
        clip_id="clip-01",
        start=0.0,
        end=2.0,
        start_word_idx=0,
        end_word_idx=3,
        hook_line="Hello Zelara Forge",
        hook_banner="HELLO ZELARA FORGE",
        title="Mocked Short",
        description="Mocked description",
        hashtags=["#ai", "#shorts"],
        virality_score=93.0,
        breakdown=ViralityBreakdown(
            hook=24,
            flow=23,
            emotion=23,
            shareability=23,
            composite=93.0,
            rationale="Strong mocked hook.",
        ),
        transcript_text="Hello Zelara Forge world.",
        words=words,
    )
    return AnalyzeResult(
        job_id=job_id or "job-mocked",
        source_url="",
        source_path=str(src_mp4),
        audio_path=str(audio_mp3),
        title="Mocked Source",
        duration_sec=2.0,
        transcript=Transcript(
            source_id="src1",
            language="en",
            duration_sec=2.0,
            words=words,
            text="Hello Zelara Forge world.",
        ),
        candidates=[cand],
    )


def _fake_render_selected(
    analyze_result: AnalyzeResult,
    clip_ids: list[str] | None = None,
    **_: Any,
) -> list[RenderResult]:
    cid = (clip_ids or ["clip-01"])[0]
    logging.getLogger("zelara.mock.render").info("mock render log %s", cid)
    out_dir = TMP_ROOT / "output" / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{{analyze_result.job_id}}_{{cid}}.mp4"
    out_file.write_bytes(b"mock-rendered-mp4")
    return [
        RenderResult(
            job_id=analyze_result.job_id,
            clip_id=cid,
            output_path=str(out_file),
            duration_sec=2.0,
            encoder_used="h264_nvenc",
            file_size_bytes=out_file.stat().st_size,
        )
    ]


from src.cover_extractor import CoverExtractionResult

mock_uploader = MagicMock()
mock_uploader.upload.return_value = {{"id": "yt_subproc_123"}}


class _SubprocTranslator:
    provider_name = "groq"
    model_name = "openai/gpt-oss-120b"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        **_: Any,
    ) -> Any:
        payload = {{
            "title": "Spanish Short",
            "hook_banner": "HOLA ZELARA FORGE",
            "phrases": [{{"phrase_index": 0, "translated_text": "Hola mundo Zelara Forge."}}],
        }}
        return response_model.model_validate(payload)


def _fake_extract_cover(video_path: Path, output_path: Path | None = None, **_: Any) -> Any:
    cov = (
        Path(output_path)
        if output_path is not None
        else Path(video_path).with_suffix(".cover.jpg")
    )
    cov.parent.mkdir(parents=True, exist_ok=True)
    cov.write_bytes(b"\\xff\\xd8\\xffsubproc-cover")
    return CoverExtractionResult(
        output_path=str(cov),
        timestamp=0.5,
        width=1080,
        height=1080,
        file_size_bytes=cov.stat().st_size,
        score=0.95,
        has_face=True,
        hook_text_applied="HOLA ZELARA FORGE",
    )


with (
    patch.object(pipeline_mod, "analyze", side_effect=_fake_analyze),
    patch.object(pipeline_mod, "render_selected", side_effect=_fake_render_selected),
    patch("src.translator.get_llm_provider", return_value=_SubprocTranslator()),
    patch("src.web.jobs.extract_cover_frame", side_effect=_fake_extract_cover),
    patch("src.uploader.get_uploader", return_value=mock_uploader),
):
    raise SystemExit(cli.main(["mcp", "--config", {json.dumps(str(cfg_path))}]))
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["GROQ_API_KEY"] = "test-groq-key"
    proc = subprocess.Popen(
        [sys.executable, str(harness)],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    client = _StdioJsonRpcClient(proc)

    try:
        init_resp = client.request(
            1,
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-harness", "version": "1.0"},
            },
        )
        assert init_resp["result"]["serverInfo"]["name"] == "zelara-forge"
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        analyze_resp = client.request(
            2,
            "tools/call",
            {
                "name": "zelara_analyze",
                "arguments": {"source": "demo.mp4", "custom_prompt": "ai tools"},
            },
        )
        analyze_payload = _decode_jsonrpc_tool_payload(analyze_resp)
        job_id = analyze_payload["job_id"]
        assert analyze_payload["clips"][0]["virality_score"] == 93.0
        assert analyze_payload["clips"][0]["hook_rationale"] == "Strong mocked hook."

        render_resp = client.request(
            3,
            "tools/call",
            {
                "name": "zelara_render_clips",
                "arguments": {"job_id": job_id, "clip_ids": ["clip-01"]},
            },
        )
        render_payload = _decode_jsonrpc_tool_payload(render_resp)
        assert render_payload["rendered_count"] == 1
        assert Path(render_payload["rendered_clips"][0]["output_path"]).is_file()
        assert render_payload["rendered_clips"][0]["encoder_used"] == "h264_nvenc"

        trans_resp = client.request(
            4,
            "tools/call",
            {
                "name": "zelara_translate_clip",
                "arguments": {
                    "job_id": job_id,
                    "clip_id": "clip-01",
                    "target_language": "Spanish",
                },
            },
        )
        trans_payload = _decode_jsonrpc_tool_payload(trans_resp)
        assert trans_payload["translated_language"] == "Spanish"
        assert trans_payload["clip"]["title"] == "Spanish Short"

        cover_resp = client.request(
            5,
            "tools/call",
            {
                "name": "zelara_extract_cover",
                "arguments": {
                    "job_id": job_id,
                    "clip_id": "clip-01",
                    "include_hook_banner": True,
                },
            },
        )
        cover_payload = _decode_jsonrpc_tool_payload(cover_resp)
        assert Path(cover_payload["cover_image_path"]).is_file()
        assert cover_payload["score"] == pytest.approx(0.95)

        yt_resp = client.request(
            6,
            "tools/call",
            {
                "name": "zelara_schedule_youtube",
                "arguments": {
                    "job_id": job_id,
                    "clip_id": "clip-01",
                    "publish_at": "2026-12-25T10:00:00Z",
                    "privacy": "private",
                },
            },
        )
        yt_payload = _decode_jsonrpc_tool_payload(yt_resp)
        assert yt_payload["video_id"] == "yt_subproc_123"
        assert yt_payload["upload_status"] == "uploaded"
    finally:
        rc, stderr_text = client.close_and_assert_pure_stdout()

    assert rc == 0
    assert "mock analyze log demo.mp4" in stderr_text
    assert "mock render log clip-01" in stderr_text


def test_mcp_v23_tools_and_params(tmp_path: Path) -> None:
    from types import SimpleNamespace

    cfg = _make_settings(tmp_path)
    manager = JobManager(cfg)
    try:
        server = mcp_server_mod.create_mcp_server(settings=cfg, job_manager=manager)

        async def _exercise() -> None:
            tools = await server.list_tools()
            assert len(tools) == 13
            assert {t.name for t in tools} == _EXPECTED_TOOLS

            base_sample = _sample_analyze_result(tmp_path, job_id="job-mcp-v23")
            c0 = base_sample.candidates[1]
            sample_600 = base_sample.model_copy(
                update={
                    "duration_sec": 600.0,
                    "candidates": [
                        c0.model_copy(
                            update={"clip_id": f"clip-0{i + 1}", "virality_score": 95.0 - i * 5.0}
                        )
                        for i in range(3)
                    ],
                }
            )
            captured_analyze: dict[str, Any] = {}

            def fake_analyze(
                source: str,
                *,
                max_clips: int | None = None,
                analyze_start_sec: float | None = None,
                analyze_end_sec: float | None = None,
                custom_vocabulary: list[str] | None = None,
                **_: Any,
            ) -> AnalyzeResult:
                captured_analyze.update(
                    {
                        "source": source,
                        "max_clips": max_clips,
                        "analyze_start_sec": analyze_start_sec,
                        "analyze_end_sec": analyze_end_sec,
                        "custom_vocabulary": custom_vocabulary,
                    }
                )
                return sample_600

            with patch.object(pipeline_mod, "analyze", side_effect=fake_analyze):
                res = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_analyze",
                        {
                            "source": "demo.mp4",
                            "max_clips": 5,
                            "analyze_start_sec": 10.0,
                            "analyze_end_sec": 610.0,
                            "custom_vocabulary": ["Zelara", "FFmpeg"],
                        },
                    )
                )

            assert captured_analyze["source"] == "demo.mp4"
            assert captured_analyze["max_clips"] == 5
            assert captured_analyze["analyze_start_sec"] == 10.0
            assert captured_analyze["analyze_end_sec"] == 610.0
            assert list(captured_analyze["custom_vocabulary"]) == ["Zelara", "FFmpeg"]
            assert res["max_clips"] == 5
            assert res["analyze_start_sec"] == 10.0
            assert res["analyze_end_sec"] == 610.0
            assert res["custom_vocabulary"] == ["Zelara", "FFmpeg"]
            assert [c["clip_id"] for c in res["clips"] if c["selected"]] == ["clip-01", "clip-02"]

            job_id = res["job_id"]
            upd = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_update_clip",
                    {
                        "job_id": job_id,
                        "clip_id": "clip-01",
                        "micro_sfx_enabled": True,
                        "color_polish_enabled": True,
                        "progress_bar_enabled": True,
                        "seamless_loop_enabled": True,
                        "export_quality": "4k30",
                    },
                )
            )
            clip_upd = upd["clip"]
            assert clip_upd["micro_sfx_enabled"] is True
            assert clip_upd["color_polish_enabled"] is True
            assert clip_upd["progress_bar_enabled"] is True
            assert clip_upd["seamless_loop_enabled"] is True
            assert clip_upd["export_quality"] == "4k30"

            with pytest.raises(Exception):
                await server.call_tool(
                    "zelara_update_clip",
                    {"job_id": job_id, "clip_id": "clip-01", "export_quality": "8k"},
                )

            fake_variants = [
                {
                    "style": "Contrarian",
                    "hook_banner": "STOP SCROLLING",
                    "title": "Why Normal Hooks Fail",
                },
                {
                    "style": "Curiosity Gap",
                    "hook_banner": "THE HIDDEN LEVER",
                    "title": "The Edit Nobody Uses",
                },
                {
                    "style": "Outcome-First",
                    "hook_banner": "3X WATCH TIME",
                    "title": "How Views Tripled",
                },
            ]
            with patch.dict(
                sys.modules,
                {
                    "src.hook_variants": SimpleNamespace(
                        generate_hook_variants=lambda clip, **kw: fake_variants
                    )
                },
            ):
                hv = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_generate_hook_variants",
                        {"job_id": job_id, "clip_id": "clip-01"},
                    )
                )
            assert hv["variants"] == fake_variants
            assert hv["hook_variants"] == fake_variants
            assert hv["clip"]["hook_variants"] == fake_variants

            fetched = _decode_call_tool_result(
                await server.call_tool("zelara_get_job", {"job_id": job_id})
            )
            assert fetched["clips"][0]["hook_variants"] == fake_variants

            def _raise_hv(clip: Any, **_: Any) -> list[dict[str, str]]:
                raise RuntimeError("Groq hook schema failure")

            with patch.dict(
                sys.modules,
                {"src.hook_variants": SimpleNamespace(generate_hook_variants=_raise_hv)},
            ):
                with pytest.raises(Exception, match="Groq hook schema failure"):
                    await server.call_tool(
                        "zelara_generate_hook_variants",
                        {"job_id": job_id, "clip_id": "clip-01"},
                    )

        asyncio.run(_exercise())
    finally:
        manager.shutdown()


def test_mcp_v24_multimodal_and_audio_tools(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    manager = JobManager(cfg)
    try:
        server = mcp_server_mod.create_mcp_server(settings=cfg, job_manager=manager)

        async def _exercise() -> None:
            tools = await server.list_tools()
            assert len(tools) == 13
            assert {t.name for t in tools} == _EXPECTED_TOOLS

            voiceless_video = tmp_path / "silent_cut.mp4"
            voiceless_video.write_bytes(b"fake-silent-mp4")
            intake_audio = tmp_path / "intake_voiceover.mp3"
            intake_audio.write_bytes(b"ID3-intake-audio")
            clip_audio = tmp_path / "clip_custom.wav"
            clip_audio.write_bytes(b"RIFF-clip-audio")

            base_sample = _sample_analyze_result(tmp_path, job_id="job-mcp-v24")
            visual_clip = base_sample.candidates[1].model_copy(
                update={
                    "clip_id": "clip-01",
                    "start": 1.0,
                    "end": 4.0,
                    "start_word_idx": None,
                    "end_word_idx": None,
                    "words": [],
                    "transcript_text": "",
                    "curation_mode": "multimodal_vision",
                }
            )
            voiceless_result = base_sample.model_copy(
                update={
                    "source_path": str(voiceless_video),
                    "has_voice": False,
                    "curation_mode": "multimodal_vision",
                    "imported_audio_path": str(intake_audio),
                    "imported_audio_duration_sec": 2.8,
                    "transcript": Transcript(text="", language="en", words=[]),
                    "candidates": [visual_clip],
                }
            )
            captured_analyze: dict[str, Any] = {}

            def fake_analyze(
                source: str,
                *,
                imported_audio_path: str | None = None,
                multimodal_mode: str | None = None,
                **_: Any,
            ) -> AnalyzeResult:
                captured_analyze.update(
                    {
                        "source": source,
                        "imported_audio_path": imported_audio_path,
                        "multimodal_mode": multimodal_mode,
                    }
                )
                return voiceless_result

            with patch.object(pipeline_mod, "analyze", side_effect=fake_analyze):
                analyze_data = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_analyze",
                        {
                            "source": str(voiceless_video),
                            "audio_path": str(intake_audio),
                            "multimodal_mode": "always",
                        },
                    )
                )

            assert captured_analyze["imported_audio_path"] == str(intake_audio.resolve())
            assert captured_analyze["multimodal_mode"] == "always"
            assert analyze_data["has_voice"] is False
            assert analyze_data["curation_mode"] == "multimodal_vision"
            assert analyze_data["imported_audio_duration_sec"] == pytest.approx(2.8)
            assert analyze_data["clips"][0]["curation_mode"] == "multimodal_vision"
            job_id = analyze_data["job_id"]

            imported_tx = Transcript(
                text="Custom narration wins.",
                language="en",
                words=[
                    WordToken(word="Custom", start=0.1, end=0.5, probability=0.98),
                    WordToken(word="narration", start=0.55, end=1.1, probability=0.97),
                    WordToken(word="wins.", start=1.15, end=1.6, probability=0.99),
                ],
            )
            with patch(
                "src.transcribe.transcribe_imported_audio",
                return_value=(imported_tx, 2.6),
            ):
                imported = _decode_call_tool_result(
                    await server.call_tool(
                        "zelara_import_clip_audio",
                        {
                            "job_id": job_id,
                            "clip_id": "clip-01",
                            "audio_path": str(clip_audio),
                            "audio_mode": "mix",
                            "audio_volume": 0.85,
                        },
                    )
                )

            clip_after = imported["clip"]
            assert clip_after["custom_audio_name"] == "clip_custom.wav"
            assert clip_after["custom_audio_mode"] == "mix"
            assert clip_after["custom_audio_volume"] == pytest.approx(0.85)
            assert clip_after["custom_audio_duration_sec"] == pytest.approx(2.6)
            assert clip_after["custom_audio_url"] == f"/api/jobs/{job_id}/clips/clip-01/audio"
            assert clip_after["curation_mode"] == "multimodal_vision"
            assert [w["word"] for w in clip_after["words"]] == [
                "Custom",
                "narration",
                "wins.",
            ]

            updated = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_update_clip",
                    {
                        "job_id": job_id,
                        "clip_id": "clip-01",
                        "custom_audio_mode": "replace",
                        "custom_audio_volume": 1.25,
                    },
                )
            )
            assert updated["clip"]["custom_audio_mode"] == "replace"
            assert updated["clip"]["custom_audio_volume"] == pytest.approx(1.25)

            removed = _decode_call_tool_result(
                await server.call_tool(
                    "zelara_remove_clip_audio",
                    {"job_id": job_id, "clip_id": "clip-01"},
                )
            )
            assert removed["clip"]["custom_audio_path"] is None
            assert removed["clip"]["custom_audio_url"] is None
            assert removed["clip"]["words"] == []

            with pytest.raises(Exception):
                await server.call_tool(
                    "zelara_import_clip_audio",
                    {
                        "job_id": job_id,
                        "clip_id": "clip-01",
                        "audio_path": str(tmp_path / "does_not_exist.mp3"),
                    },
                )

        asyncio.run(_exercise())
    finally:
        manager.shutdown()
