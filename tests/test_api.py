"""Comprehensive API, SSE, persistence, rendering, streaming, and CLI serve tests."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import cli
import src.pipeline as pipeline_mod
from src.config import AppSettings, HighlightConfig, PathsConfig, RenderConfig
from src.contracts import (
    AnalyzeResult,
    BrandKit,
    BRollCue,
    ClipCandidate,
    KeepInterval,
    LayoutPlan,
    RenderRequest,
    RenderResult,
    Transcript,
    ViralityBreakdown,
    WordToken,
)
from src.ffmpeg_utils import resolve_ffmpeg_binary
from src.web.jobs import ClipRenderResultInfo, JobManager, apply_forced_layout_mode
from src.web.server import create_app


def _make_settings(tmp_path: Path, *, presets_dir: Path | None = None) -> AppSettings:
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
        fonts=tmp_path / "assets" / "fonts",
    )
    return AppSettings(
        groq_api_key="test-groq-key",
        pixabay_api_key="test-pixabay-key",
        paths=paths,
    )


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


def _sample_analyze_result(tmp_path: Path, job_id: str = "job-sample") -> AnalyzeResult:
    words = _sample_words()
    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"fake-source-mp4-data")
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
        description="Demo clip",
        hashtags=["#demo"],
        emphasis_words=["demo"],
        virality_score=74.0,
        breakdown=ViralityBreakdown(
            hook=18,
            flow=19,
            emotion=18,
            shareability=19,
            composite=74.0,
            rationale="Solid payoff.",
        ),
        broll_cues=[BRollCue(start=4.2, end=5.0, query="coding screen")],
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
        virality_score=91.0,
        breakdown=ViralityBreakdown(
            hook=24,
            flow=22,
            emotion=23,
            shareability=22,
            composite=91.0,
            rationale="High-urgency hook.",
        ),
        broll_cues=[BRollCue(start=0.5, end=2.0, query="futuristic ai")],
        transcript_text="AI changes everything right now.",
        words=words[0:5],
    )
    return AnalyzeResult(
        job_id=job_id,
        source_url="https://youtube.com/watch?v=demo123",
        source_path=str(source_video),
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


def _seed_presets(presets_dir: Path) -> None:
    presets_dir.mkdir(parents=True, exist_ok=True)
    for name in ("spotlight", "pillbox", "minimal", "neon"):
        src_file = Path("presets") / f"{name}.json"
        (presets_dir / f"{name}.json").write_text(
            src_file.read_text(encoding="utf-8"), encoding="utf-8"
        )


def _parse_sse_events(lines: list[str]) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    cur_data: list[str] = []
    for line in lines:
        if line == "":
            if cur_data:
                events.append((cur_event, json.loads("\n".join(cur_data))))
            cur_event = "message"
            cur_data = []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            cur_data.append(line.split(":", 1)[1].strip())
    return events


def _collect_asgi_sse_events(
    app: FastAPI,
    path: str,
    *,
    on_snapshot: Callable[[], None] | None = None,
    stop_when: Callable[[str, dict[str, Any]], bool],
    timeout_sec: float = 5.0,
) -> list[tuple[str, dict[str, Any]]]:
    """Stream SSE chunks from an ASGI app in real time across Starlette versions."""

    async def _run() -> list[tuple[str, dict[str, Any]]]:
        chunks_queue: asyncio.Queue[bytes] = asyncio.Queue()
        disconnect_event = asyncio.Event()
        start_headers: dict[str, Any] = {}
        req_sent = False

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "path": path,
            "raw_path": path.encode("ascii"),
            "root_path": "",
            "scheme": "http",
            "query_string": b"",
            "headers": [(b"accept", b"text/event-stream")],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
            "state": {},
        }

        async def receive() -> dict[str, Any]:
            nonlocal req_sent
            if not req_sent:
                req_sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                start_headers["status"] = message["status"]
                start_headers["headers"] = {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            elif message["type"] == "http.response.body":
                body = message.get("body", b"")
                if body:
                    await chunks_queue.put(bytes(body))

        app_task = asyncio.create_task(app(scope, receive, send))
        collected: list[tuple[str, dict[str, Any]]] = []
        buffer = ""
        snapshot_triggered = False
        deadline = time.monotonic() + timeout_sec

        try:
            while time.monotonic() < deadline:
                rem = max(0.05, deadline - time.monotonic())
                chunk = await asyncio.wait_for(chunks_queue.get(), timeout=rem)
                buffer += chunk.decode("utf-8")
                while "\n\n" in buffer:
                    raw_block, buffer = buffer.split("\n\n", 1)
                    parsed = _parse_sse_events([*raw_block.splitlines(), ""])
                    for ev_name, ev_data in parsed:
                        collected.append((ev_name, ev_data))
                        if ev_name == "snapshot" and not snapshot_triggered:
                            snapshot_triggered = True
                            if on_snapshot is not None:
                                on_snapshot()
                        if stop_when(ev_name, ev_data):
                            return collected
            raise AssertionError(f"SSE stream timed out waiting for stop condition: {collected}")
        finally:
            disconnect_event.set()
            try:
                await asyncio.wait_for(app_task, timeout=1.5)
            except (TimeoutError, asyncio.CancelledError):
                app_task.cancel()
                try:
                    await app_task
                except asyncio.CancelledError:
                    pass

    return asyncio.run(_run())


def _wait_for_job_terminal(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"ready", "failed"}:
            return data
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal status within {timeout}s")


def test_compatibility_static_and_cli_serve(tmp_path: Path) -> None:
    static_dir = tmp_path / "static"
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)

    # Fallback HTML when static index.html is missing
    app_no_static = create_app(cfg, static_dir=static_dir, presets_dir=presets_dir)
    with TestClient(app_no_static) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "Zelara Forge API Running" in r_root.text
        assert client.get("/health").json() == {"status": "ok"}
        assert set(client.get("/presets").json()["presets"]) == {
            "spotlight",
            "minimal",
            "neon",
            "pillbox",
        }
        r_cfg = client.get("/config")
        assert r_cfg.status_code == 200
        cfg_json = r_cfg.json()
        assert cfg_json["transcription_model"] == "whisper-large-v3-turbo"
        assert cfg_json["llm_model"] == "openai/gpt-oss-120b"
        assert cfg_json["has_groq_key"] is True
        assert cfg_json["has_pixabay_key"] is True
        assert "test-groq-key" not in r_cfg.text
        assert "test-pixabay-key" not in r_cfg.text

    # Static index + /static/* mount when static files exist
    static_dir.mkdir(parents=True, exist_ok=True)
    (static_dir / "index.html").write_text("<html><body>Studio UI</body></html>", encoding="utf-8")
    (static_dir / "app.js").write_text("console.log('studio');", encoding="utf-8")
    app_with_static = create_app(cfg, static_dir=static_dir, presets_dir=presets_dir)
    with TestClient(app_with_static) as client:
        assert "Studio UI" in client.get("/").text
        r_js = client.get("/static/app.js")
        assert r_js.status_code == 200
        assert "console.log('studio')" in r_js.text

    # cli.py serve launches src.web.server:app
    with patch("cli.uvicorn.run") as m_uvicorn:
        assert cli.main(["serve", "--host", "127.0.0.1", "--port", "8765"]) == 0
        m_uvicorn.assert_called_once()
        served_app = m_uvicorn.call_args.args[0]
        assert isinstance(served_app, FastAPI)
        import src.web.server as web_server

        assert served_app is web_server.app
        endpoints = {
            getattr(route, "path", ""): getattr(route, "endpoint", None)
            for route in served_app.routes
        }
        assert endpoints["/health"]() == {"status": "ok"}
        assert "spotlight" in endpoints["/presets"]()["presets"]


def test_analyze_json_and_multipart_with_sse_stages_and_error(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)

    gate = threading.Event()

    def fake_analyze(
        source: str,
        custom_prompt: str | None = None,
        *,
        settings: AppSettings | None = None,
        job_id: str | None = None,
        work_dir: Path | None = None,
        **_: Any,
    ) -> AnalyzeResult:
        gate.wait(timeout=3.0)
        res = _sample_analyze_result(tmp_path, job_id=job_id or "job-1")
        return res.model_copy(update={"source_url": source if source.startswith("http") else ""})

    with TestClient(app) as client:
        with patch("src.pipeline.analyze", side_effect=fake_analyze) as m_analyze:
            resp = client.post(
                "/api/analyze",
                json={"source_url": "https://youtube.com/watch?v=abc", "custom_prompt": "AI hooks"},
            )
            assert resp.status_code == 202
            body = resp.json()
            job_id = body["job_id"]
            assert body["status"] in {"queued", "running"}
            assert body["stage"] == "ingest"
            assert body["job"]["custom_prompt"] == "AI hooks"

            # Connect SSE while analysis is waiting, then release gate
            collected = _collect_asgi_sse_events(
                app,
                f"/api/jobs/{job_id}/events",
                on_snapshot=gate.set,
                stop_when=lambda name, data: name == "stage" and data.get("stage") == "ready",
            )

            event_names = [name for name, _ in collected]
            assert event_names[0] == "snapshot"
            stages = [data["stage"] for name, data in collected if name == "stage"]
            assert "groq_whisper" in stages
            assert "virality_ai" in stages
            assert stages[-1] == "ready"
            m_analyze.assert_called_once()

            job_json = client.get(f"/api/jobs/{job_id}").json()
            assert job_json["status"] == "ready"
            # Sorted descending by virality_score
            assert [c["clip_id"] for c in job_json["clips"]] == ["clip-01", "clip-02"]
            assert job_json["clips"][0]["virality_score"] == 91.0

            # Multipart file upload saves into <downloads>/<job_id>/<safe_name>
            gate.set()
            r_up = client.post(
                "/api/analyze",
                data={"custom_prompt": "Funny moments"},
                files={"file": ("../../unsafe dir/my clip!.mp4", b"video-payload", "video/mp4")},
            )
            assert r_up.status_code == 202
            up_job_id = r_up.json()["job_id"]
            ready_up = _wait_for_job_terminal(client, up_job_id)
            assert ready_up["status"] == "ready"
            saved_dir = cfg.resolve_path(cfg.paths.downloads) / up_job_id
            saved_files = list(saved_dir.iterdir())
            assert len(saved_files) == 1
            assert saved_files[0].read_bytes() == b"video-payload"
            assert ".." not in saved_files[0].name

        # Error case in analyze
        with patch("src.pipeline.analyze", side_effect=RuntimeError("Groq quota hit")):
            r_err = client.post("/api/analyze", json={"source": "https://youtube.com/watch?v=err"})
            assert r_err.status_code == 202
            err_job = _wait_for_job_terminal(client, r_err.json()["job_id"])
            assert err_job["status"] == "failed"
            assert err_job["stage"] == "failed"
            assert "Groq quota hit" in err_job["error"]

        assert client.post("/api/analyze", json={}).status_code == 400


def test_job_persistence_reload_and_seeded_jobs(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)

    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    seeded = {
        "job_id": "job-seeded",
        "status": "ready",
        "stage": "ready",
        "progress": 100,
        "message": "Seeded",
        "error": None,
        "source_url": "",
        "source_path": str(tmp_path / "src.mp4"),
        "title": "Seeded Talk",
        "duration_sec": 30.0,
        "custom_prompt": None,
        "created_at": "2026-12-03T10:00:00Z",
        "transcript": {
            "source_id": "seed",
            "language": "en",
            "duration_sec": 30.0,
            "text": "Hello world test",
            "words": [
                {"word": "Hello", "start": 0.0, "end": 0.5},
                {"word": "world", "start": 0.5, "end": 1.0},
                {"word": "test", "start": 1.0, "end": 1.5},
            ],
        },
        "clips": [
            {
                "clip_id": "clip-b",
                "start": 0.5,
                "end": 1.5,
                "start_word_idx": 1,
                "end_word_idx": 2,
                "virality_score": 65,
                "title": "Lower Clip",
            },
            {
                "clip_id": "clip-a",
                "start": 0.0,
                "end": 1.5,
                "start_word_idx": 0,
                "end_word_idx": 2,
                "virality_score": 88,
                "title": "Higher Clip",
            },
        ],
    }
    (jobs_dir / "job-seeded.json").write_text(json.dumps(seeded), encoding="utf-8")

    older = dict(seeded, job_id="job-older", created_at="2026-12-02T10:00:00Z")
    (jobs_dir / "job-older.json").write_text(json.dumps(older), encoding="utf-8")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        listed = client.get("/api/jobs").json()["jobs"]
        assert [item["job_id"] for item in listed] == ["job-seeded", "job-older"]
        assert listed[0]["clips_count"] == 2

        loaded = client.get("/api/jobs/job-seeded").json()
        assert [c["clip_id"] for c in loaded["clips"]] == ["clip-a", "clip-b"]
        assert loaded["clips"][0]["preset"] == "spotlight"
        assert loaded["clips"][0]["transcript_text"] == "Hello world test"
        assert client.get("/api/jobs/nonexistent").status_code == 404
        assert client.get("/api/jobs/..%2F..%2Fetc").status_code == 404


def test_patch_clip_immutable_trim_typo_and_sse_update(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    sample = _sample_analyze_result(tmp_path, job_id="job-edit")
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    from src.web.jobs import JobRecord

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
    )
    (jobs_dir / "job-edit.json").write_text(json.dumps(rec.to_disk_dict()), encoding="utf-8")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        # Word typo edit + trim boundary edit + metadata + toggles
        r_patch = client.patch(
            "/api/jobs/job-edit/clips/clip-01",
            json={
                "word_index": 2,
                "word_text": "EVERYTHING!",
                "start_word_idx": 1,
                "end_word_idx": 4,
                "title": "Edited Title",
                "hashtags": "ai, viral",
                "hook_banner": "NEW HOOK",
                "preset": "neon",
                "layout_mode": "split",
                "jump_cuts_enabled": False,
                "broll_enabled": False,
                "captions_enabled": False,
                "selected": True,
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()
        assert patched["start_word_idx"] == 1
        assert patched["end_word_idx"] == 4
        assert patched["start"] == 0.5
        assert patched["end"] == 3.2
        assert patched["transcript_text"] == "changes EVERYTHING! right now."
        assert patched["title"] == "Edited Title"
        assert patched["hashtags"] == ["#ai", "#viral"]
        assert patched["hook_banner"] == "NEW HOOK"
        assert patched["preset"] == "neon"
        assert patched["layout_mode"] == "split"
        assert patched["jump_cuts_enabled"] is False
        assert patched["broll_enabled"] is False
        assert patched["captions_enabled"] is False
        assert patched["selected"] is True

        # Batch word_edits + verify clip_updated SSE event is emitted
        def _trigger_word_edits() -> None:
            r_batch = client.patch(
                "/api/jobs/job-edit/clips/clip-01",
                json={"word_edits": [{"word_index": 3, "word_text": "RIGHT"}]},
            )
            assert r_batch.status_code == 200

        patch_events = _collect_asgi_sse_events(
            app,
            "/api/jobs/job-edit/events",
            on_snapshot=lambda: threading.Thread(target=_trigger_word_edits, daemon=True).start(),
            stop_when=lambda name, _data: name == "clip_updated",
        )
        assert patch_events[-1][0] == "clip_updated"
        assert patch_events[-1][1]["clip"]["transcript_text"] == "changes EVERYTHING! RIGHT now."

        # Verify transcript.words persisted the typo fix as well across reload
        app_reloaded = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
        with TestClient(app_reloaded) as client2:
            job_data = client2.get("/api/jobs/job-edit").json()
            assert job_data["transcript"]["words"][2]["word"] == "EVERYTHING!"
            assert job_data["transcript"]["words"][3]["word"] == "RIGHT"

        # Invalid bounds & invalid values
        assert (
            client.patch(
                "/api/jobs/job-edit/clips/clip-01",
                json={"start_word_idx": 4, "end_word_idx": 2},
            ).status_code
            == 400
        )
        assert (
            client.patch(
                "/api/jobs/job-edit/clips/clip-01",
                json={"word_index": 999, "word_text": "bad"},
            ).status_code
            == 400
        )
        assert (
            client.patch(
                "/api/jobs/job-edit/clips/clip-01",
                json={"layout_mode": "invalid_mode"},
            ).status_code
            == 422
        )


def test_selective_concurrency_one_render_and_range_streaming(tmp_path: Path) -> None:
    from src.config import RenderConfig

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path).model_copy(update={"render": RenderConfig(max_parallel_jobs=1)})
    sample = _sample_analyze_result(tmp_path, job_id="job-render")

    from src.web.jobs import JobRecord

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
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-render.json").write_text(json.dumps(rec.to_disk_dict()), encoding="utf-8")

    # Verify apply_forced_layout_mode behavior directly
    dummy_req = RenderRequest(
        job_id="job-render",
        source_path=sample.source_path,
        clip=sample.candidates[0],
        layout_plan=LayoutPlan(clip_id="clip-01", source_width=1920, source_height=1080),
    )
    split_req = apply_forced_layout_mode(dummy_req, "split")
    assert split_req.layout_plan is not None
    assert split_req.layout_plan.layout_mode == "split_vertical_2speaker"
    assert split_req.layout_plan.split_metadata is not None
    pip_req = apply_forced_layout_mode(dummy_req, "screenshare")
    assert pip_req.layout_plan is not None
    assert pip_req.layout_plan.layout_mode == "screenshare_pip"
    assert pip_req.layout_plan.pip_metadata is not None
    single_req = apply_forced_layout_mode(split_req, "single")
    assert single_req.layout_plan is not None
    assert single_req.layout_plan.layout_mode == "single_crop"
    assert single_req.layout_plan.split_metadata is None

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    assert app.state.job_manager._render_executor._max_workers == 1

    active_lock = threading.Lock()
    active_count = 0
    max_observed_concurrency = 0
    render_calls: list[dict[str, Any]] = []
    video_bytes = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 4

    def fake_render_selected(
        analyze_result: AnalyzeResult,
        clip_ids: list[str] | None = None,
        brand_kit: Any = None,
        *,
        settings: AppSettings | None = None,
        jump_cuts_enabled: bool | None = None,
        burn_captions: bool | None = None,
        **_: Any,
    ) -> list[RenderResult]:
        nonlocal active_count, max_observed_concurrency
        with active_lock:
            active_count += 1
            max_observed_concurrency = max(max_observed_concurrency, active_count)
        try:
            time.sleep(0.04)
            cid = clip_ids[0]
            target_clip = next(c for c in analyze_result.candidates if c.clip_id == cid)
            render_calls.append(
                {
                    "clip_id": cid,
                    "brand_kit": brand_kit,
                    "jump_cuts_enabled": jump_cuts_enabled,
                    "burn_captions": burn_captions,
                    "broll_cues": list(target_clip.broll_cues),
                }
            )
            out_dir = cfg.resolve_path(cfg.paths.final)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{analyze_result.job_id}_{cid}.mp4"
            out_file.write_bytes(video_bytes)
            return [
                RenderResult(
                    job_id=analyze_result.job_id,
                    clip_id=cid,
                    output_path=str(out_file),
                    duration_sec=3.2,
                    encoder_used="libx264",
                    file_size_bytes=len(video_bytes),
                )
            ]
        finally:
            with active_lock:
                active_count -= 1

    with TestClient(app) as client:
        # 0 selected -> 400
        assert client.post("/api/jobs/job-render/render").status_code == 400

        # Select both clips via PATCH; disable broll & captions on clip-01, set preset=pillbox
        client.patch(
            "/api/jobs/job-render/clips/clip-01",
            json={
                "selected": True,
                "preset": "pillbox",
                "jump_cuts_enabled": False,
                "broll_enabled": False,
                "captions_enabled": False,
            },
        )
        client.patch(
            "/api/jobs/job-render/clips/clip-02",
            json={"selected": True, "preset": "minimal"},
        )

        # Render ONLY clip-01 via explicit clip_ids first
        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            r_one = client.post("/api/jobs/job-render/render", json={"clip_ids": ["clip-01"]})
            assert r_one.status_code == 202
            assert r_one.json()["queued_clip_ids"] == ["clip-01"]

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                j = client.get("/api/jobs/job-render").json()
                c1 = next(c for c in j["clips"] if c["clip_id"] == "clip-01")
                if c1["render_status"] == "rendered":
                    break
                time.sleep(0.02)
            assert c1["render_status"] == "rendered"
            assert c1["render_result"]["video_url"] == "/api/jobs/job-render/clips/clip-01/video"
            c2 = next(c for c in j["clips"] if c["clip_id"] == "clip-02")
            assert c2["render_status"] == "idle"
            # Verify options honored + stored broll_cues preserved
            assert render_calls[-1]["jump_cuts_enabled"] is False
            assert render_calls[-1]["burn_captions"] is False
            assert render_calls[-1]["broll_cues"] == []
            assert len(c1["broll_cues"]) == 1

            # Now render all selected (both clips) and verify concurrency=1 + SSE render_complete
            render_resp_holder: list[int] = []

            def _trigger_render() -> None:
                r_all = client.post("/api/jobs/job-render/render")
                assert r_all.status_code == 202
                assert set(r_all.json()["queued_clip_ids"]) == {"clip-01", "clip-02"}
                render_resp_holder.append(r_all.status_code)

            sse_events = _collect_asgi_sse_events(
                app,
                "/api/jobs/job-render/events",
                on_snapshot=lambda: threading.Thread(target=_trigger_render, daemon=True).start(),
                stop_when=lambda name, _data: name == "render_complete",
            )
            assert render_resp_holder == [202]
            assert any(n == "clip_progress" for n, _ in sse_events)
            assert sse_events[-1][0] == "render_complete"
            assert sse_events[-1][1]["rendered_count"] == 2
            assert max_observed_concurrency == 1

        # HTTP Range 206 streaming + ?download=1
        assert client.get("/api/jobs/job-render/clips/clip-99/video").status_code == 404
        r_full = client.get("/api/jobs/job-render/clips/clip-01/video")
        assert r_full.status_code == 200
        assert r_full.headers["content-type"].startswith("video/mp4")
        assert r_full.headers.get("accept-ranges") == "bytes"
        assert r_full.content == video_bytes

        r_range = client.get(
            "/api/jobs/job-render/clips/clip-01/video",
            headers={"Range": "bytes=0-15"},
        )
        assert r_range.status_code == 206
        assert r_range.headers["content-range"] == f"bytes 0-15/{len(video_bytes)}"
        assert r_range.content == video_bytes[:16]

        r_dl = client.get("/api/jobs/job-render/clips/clip-01/video?download=1")
        assert r_dl.status_code == 200
        assert "attachment" in r_dl.headers["content-disposition"]


def test_brand_kits_crud_and_path_traversal_guard(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)

    with TestClient(app) as client:
        r_list = client.get("/api/brand-kits")
        assert r_list.status_code == 200
        names = [kit["name"] for kit in r_list.json()["brand_kits"]]
        assert set(names) == {"spotlight", "minimal", "neon", "pillbox"}

        # Save valid custom kit with HTML hex colors
        r_save = client.post(
            "/api/brand-kits",
            json={
                "name": "Creator Gold!",
                "font_name": "Montserrat-Black",
                "font_size": 78,
                "primary_color": "#FFFFFF",
                "highlight_color": "#FFD700",
                "watermark_text": "@creator",
            },
        )
        assert r_save.status_code == 200
        saved = r_save.json()["brand_kit"]
        assert saved["name"] == "creator_gold"
        assert (presets_dir / "creator_gold.json").is_file()
        assert "creator_gold" in client.get("/presets").json()["presets"]

        # Invalid color rejected
        assert (
            client.post(
                "/api/brand-kits",
                json={"name": "badcolor", "primary_color": "not-a-color"},
            ).status_code
            == 400
        )

        # Path traversal attempts rejected cleanly
        for bad_name in ("../../evil", "../outside", "sub/dir", "a\\b", "..", ""):
            assert client.post("/api/brand-kits", json={"name": bad_name}).status_code == 400
        assert not (tmp_path / "evil.json").exists()
        assert not (tmp_path / "outside.json").exists()


def test_youtube_upload_route_errors_and_scheduling(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    sample = _sample_analyze_result(tmp_path, job_id="job-upload")
    out_mp4 = cfg.resolve_path(cfg.paths.final) / "job-upload_clip-01.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(b"rendered-mp4-bytes")

    from src.web.jobs import ClipRenderResultInfo, ClipUIState, JobRecord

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
        clip_states={
            "clip-01": ClipUIState(
                render_status="rendered",
                render_progress=100,
                render_result=ClipRenderResultInfo(
                    output_path=str(out_mp4),
                    duration_sec=3.2,
                    encoder_used="libx264",
                    file_size_bytes=out_mp4.stat().st_size,
                    video_url="/api/jobs/job-upload/clips/clip-01/video",
                ),
            ),
            "clip-02": ClipUIState(render_status="idle"),
        },
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-upload.json").write_text(json.dumps(rec.to_disk_dict()), encoding="utf-8")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        # Unrendered clip -> 400
        r_unrendered = client.post("/api/jobs/job-upload/clips/clip-02/upload", json={})
        assert r_unrendered.status_code == 400

        # Missing credentials -> 503
        r_no_creds = client.post("/api/jobs/job-upload/clips/clip-01/upload", json={})
        assert r_no_creds.status_code == 503

        # Scheduled publish_at with public privacy -> 400
        r_bad_sched = client.post(
            "/api/jobs/job-upload/clips/clip-01/upload",
            json={"privacy_status": "public", "publish_at": "2026-12-10T15:00:00Z"},
        )
        assert r_bad_sched.status_code == 400

        # Mocked uploader succeeds and passes metadata
        mock_uploader = MagicMock()
        mock_uploader.upload.return_value = {
            "id": "yt_abc123",
            "status": {"privacyStatus": "private"},
        }
        with patch("src.uploader.get_uploader", return_value=mock_uploader) as m_get:
            r_ok = client.post(
                "/api/jobs/job-upload/clips/clip-01/upload",
                json={
                    "title": "Scheduled AI Short",
                    "description": "Check this out #Shorts",
                    "tags": ["ai", "#tech"],
                    "privacy_status": "private",
                    "publish_at": "2026-12-10T15:00:00Z",
                },
            )
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["upload_status"] == "uploaded"
            assert body["upload_result"]["id"] == "yt_abc123"
            m_get.assert_called_once()
            mock_uploader.upload.assert_called_once()
            passed_path, passed_meta = mock_uploader.upload.call_args.args
            assert passed_path == str(out_mp4)
            assert passed_meta["title"] == "Scheduled AI Short"
            assert passed_meta["tags"] == ["ai", "tech"]
            assert passed_meta["privacy_status"] == "private"
            assert passed_meta["publish_at"] == "2026-12-10T15:00:00Z"


def test_needs_rerender_and_dirty_transitions(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    sample = _sample_analyze_result(tmp_path, job_id="job-dirty")
    words = sample.transcript.words
    clip_overlap = ClipCandidate(
        clip_id="clip-03",
        start=words[3].start,
        end=words[6].end,
        start_word_idx=3,
        end_word_idx=6,
        hook_line="Overlap Clip",
        hook_banner="OVERLAP CLIP",
        title="Overlap Clip",
        virality_score=80.0,
        transcript_text=" ".join(w.word for w in words[3:7]),
        words=words[3:7],
    )

    from src.web.jobs import JobRecord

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
        candidates=[sample.candidates[1], clip_overlap, sample.candidates[0]],
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-dirty.json").write_text(json.dumps(rec.to_disk_dict()), encoding="utf-8")

    # Legacy disk payload specifying only "dirty": true hydrates cleanly
    legacy_payload = rec.to_disk_dict()
    legacy_payload["job_id"] = "job-legacy-dirty"
    legacy_payload["clips"][0].pop("needs_rerender", None)
    legacy_payload["clips"][0]["dirty"] = True
    (jobs_dir / "job-legacy-dirty.json").write_text(
        json.dumps(legacy_payload), encoding="utf-8"
    )

    def fake_render_selected(
        analyze_result: AnalyzeResult,
        clip_ids: list[str] | None = None,
        brand_kit: Any = None,
        **_: Any,
    ) -> list[RenderResult]:
        cid = clip_ids[0]
        out_dir = cfg.resolve_path(cfg.paths.final)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{analyze_result.job_id}_{cid}.mp4"
        out_file.write_bytes(b"rendered-bytes")
        return [
            RenderResult(
                job_id=analyze_result.job_id,
                clip_id=cid,
                output_path=str(out_file),
                duration_sec=3.0,
                encoder_used="libx264",
                file_size_bytes=len(b"rendered-bytes"),
            )
        ]

    def _wait_clip_status(
        client: TestClient, job_id: str, clip_id: str, targets: set[str]
    ) -> dict[str, Any]:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job_json = client.get(f"/api/jobs/{job_id}").json()
            clip_data = next(c for c in job_json["clips"] if c["clip_id"] == clip_id)
            if clip_data["render_status"] in targets:
                return clip_data
            time.sleep(0.02)
        raise AssertionError(f"Clip {clip_id} did not reach {targets}")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        # Legacy "dirty": true hydration check
        legacy_job = client.get("/api/jobs/job-legacy-dirty").json()
        assert legacy_job["clips"][0]["needs_rerender"] is True
        assert legacy_job["clips"][0]["dirty"] is True

        # 1. Unrendered clip stays clean even after render-affecting patches
        initial_job = client.get("/api/jobs/job-dirty").json()
        for clip_item in initial_job["clips"]:
            assert clip_item["render_status"] == "idle"
            assert clip_item["needs_rerender"] is False
            assert clip_item["dirty"] is False

        r_unrendered = client.patch(
            "/api/jobs/job-dirty/clips/clip-01",
            json={"preset": "neon", "hook_banner": "UNRENDERED HOOK", "selected": True},
        )
        assert r_unrendered.status_code == 200
        assert r_unrendered.json()["needs_rerender"] is False
        assert r_unrendered.json()["dirty"] is False

        # 2. Render all 3 clips -> needs_rerender & dirty are False
        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            r_render = client.post(
                "/api/jobs/job-dirty/render",
                json={"clip_ids": ["clip-01", "clip-02", "clip-03"]},
            )
            assert r_render.status_code == 202
            for cid in ("clip-01", "clip-02", "clip-03"):
                done_clip = _wait_clip_status(client, "job-dirty", cid, {"rendered"})
                assert done_clip["needs_rerender"] is False
                assert done_clip["dirty"] is False

        # 3. Metadata-only & no-op patches do NOT set needs_rerender
        r_meta = client.patch(
            "/api/jobs/job-dirty/clips/clip-01",
            json={
                "selected": False,
                "title": "Meta Title",
                "description": "Meta Description",
                "hashtags": ["meta", "clean"],
                "preset": "neon",
                "hook_banner": "UNRENDERED HOOK",
                "layout_mode": "auto",
                "jump_cuts_enabled": True,
                "broll_enabled": True,
                "captions_enabled": True,
                "emphasis_words": ["everything"],
                "start_word_idx": 0,
                "end_word_idx": 4,
                "word_index": 1,
                "word_text": "changes",
            },
        )
        assert r_meta.status_code == 200
        assert r_meta.json()["needs_rerender"] is False
        assert r_meta.json()["dirty"] is False

        # 4. Word edit on word 5 (clip-02 & clip-03, outside clip-01) marks clip-02 & clip-03
        r_other_word = client.patch(
            "/api/jobs/job-dirty/clips/clip-01",
            json={"word_edits": [{"word_index": 5, "word_text": "WATCH!"}]},
        )
        assert r_other_word.status_code == 200
        assert r_other_word.json()["needs_rerender"] is False
        assert r_other_word.json()["dirty"] is False

        job_after_word5 = client.get("/api/jobs/job-dirty").json()
        by_cid = {c["clip_id"]: c for c in job_after_word5["clips"]}
        assert by_cid["clip-01"]["needs_rerender"] is False
        assert by_cid["clip-02"]["needs_rerender"] is True
        assert by_cid["clip-02"]["dirty"] is True
        assert by_cid["clip-03"]["needs_rerender"] is True
        assert by_cid["clip-03"]["dirty"] is True

        # Re-render clip-02 & clip-03 so all 3 are clean again
        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            assert (
                client.post(
                    "/api/jobs/job-dirty/render", json={"clip_ids": ["clip-02", "clip-03"]}
                ).status_code
                == 202
            )
            _wait_clip_status(client, "job-dirty", "clip-02", {"rendered"})
            _wait_clip_status(client, "job-dirty", "clip-03", {"rendered"})

        # 5. Word edit on word 3 (clip-01 & clip-03, outside clip-02) marks clip-01 & clip-03
        r_shared_word = client.patch(
            "/api/jobs/job-dirty/clips/clip-01",
            json={"word_index": 3, "word_text": "RIGHT_NOW"},
        )
        assert r_shared_word.status_code == 200
        assert r_shared_word.json()["needs_rerender"] is True
        assert r_shared_word.json()["dirty"] is True

        job_after_word3 = client.get("/api/jobs/job-dirty").json()
        by_cid = {c["clip_id"]: c for c in job_after_word3["clips"]}
        assert by_cid["clip-01"]["needs_rerender"] is True
        assert by_cid["clip-03"]["needs_rerender"] is True
        assert by_cid["clip-02"]["needs_rerender"] is False

        # Re-render clip-01 & clip-03 clean, then test all render-affecting fields on clip-02
        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            assert (
                client.post(
                    "/api/jobs/job-dirty/render", json={"clip_ids": ["clip-01", "clip-03"]}
                ).status_code
                == 202
            )
            _wait_clip_status(client, "job-dirty", "clip-01", {"rendered"})
            _wait_clip_status(client, "job-dirty", "clip-03", {"rendered"})

        render_affecting_patches: list[dict[str, Any]] = [
            {"preset": "minimal"},
            {"layout_mode": "split"},
            {"hook_banner": "UPDATED BANNER"},
            {"emphasis_words": ["demo", "watch"]},
            {"jump_cuts_enabled": False},
            {"broll_enabled": False},
            {"captions_enabled": False},
            {"start_word_idx": 6},
        ]
        for patch_body in render_affecting_patches:
            r_dirty = client.patch("/api/jobs/job-dirty/clips/clip-02", json=patch_body)
            assert r_dirty.status_code == 200
            assert r_dirty.json()["needs_rerender"] is True
            assert r_dirty.json()["dirty"] is True

            # Metadata-only patch must not clear dirty flag
            r_still_dirty = client.patch(
                "/api/jobs/job-dirty/clips/clip-02",
                json={"title": f"Still Dirty {patch_body}"},
            )
            assert r_still_dirty.status_code == 200
            assert r_still_dirty.json()["needs_rerender"] is True

            # Clean it via render before testing the next render-affecting field
            with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
                assert (
                    client.post(
                        "/api/jobs/job-dirty/render", json={"clip_ids": ["clip-02"]}
                    ).status_code
                    == 202
                )
                clean_clip = _wait_clip_status(client, "job-dirty", "clip-02", {"rendered"})
                assert clean_clip["needs_rerender"] is False
                assert clean_clip["dirty"] is False

        # 6. Failed re-render keeps needs_rerender=True; queued state does not clear it
        assert (
            client.patch(
                "/api/jobs/job-dirty/clips/clip-01", json={"hook_banner": "STALE TEST"}
            ).json()["needs_rerender"]
            is True
        )
        gate = threading.Event()

        def failing_render(*_args: Any, **_kwargs: Any) -> list[RenderResult]:
            gate.wait(timeout=3.0)
            raise RuntimeError("Simulated FFmpeg failure")

        with patch.object(pipeline_mod, "render_selected", side_effect=failing_render):
            r_fail_q = client.post(
                "/api/jobs/job-dirty/render", json={"clip_ids": ["clip-01"]}
            )
            assert r_fail_q.status_code == 202
            queued_c1 = next(
                c for c in r_fail_q.json()["job"]["clips"] if c["clip_id"] == "clip-01"
            )
            assert queued_c1["render_status"] == "queued"
            assert queued_c1["needs_rerender"] is True
            gate.set()
            failed_c1 = _wait_clip_status(client, "job-dirty", "clip-01", {"failed"})
            assert failed_c1["needs_rerender"] is True
            assert failed_c1["dirty"] is True

    # 7. Disk reload preserves needs_rerender / dirty across app restart
    app_reloaded = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app_reloaded) as client_reloaded:
        reloaded_job = client_reloaded.get("/api/jobs/job-dirty").json()
        reloaded_c1 = next(c for c in reloaded_job["clips"] if c["clip_id"] == "clip-01")
        assert reloaded_c1["render_status"] == "failed"
        assert reloaded_c1["needs_rerender"] is True
        assert reloaded_c1["dirty"] is True


def test_keep_intervals_silence_gaps_and_trim_recompute(tmp_path: Path) -> None:
    from src.web.jobs import JobRecord

    # 1. Direct JobRecord.clip_to_dict(clip) calls without explicit settings
    clip_no_words = ClipCandidate(clip_id="c-nowords", start=1.0, end=4.0)
    clip_zero_len = ClipCandidate(clip_id="c-zero", start=2.0, end=2.0)
    clip_explicit_keeps = ClipCandidate(
        clip_id="c-explicit",
        start=1.0,
        end=6.0,
        keep_intervals=[
            KeepInterval(start=4.0, end=8.0),
            KeepInterval(start=0.2, end=2.5),
        ],
    )
    clip_all_gaps = ClipCandidate(
        clip_id="c-gaps",
        start=1.0,
        end=5.5,
        keep_intervals=[
            KeepInterval(start=1.2, end=2.5),
            KeepInterval(start=3.5, end=4.8),
            # Trailing 0.0005s gap <= 0.001s when end=4.8 vs 4.8005 tested below
        ],
    )
    clip_sub_ms = ClipCandidate(
        clip_id="c-subms",
        start=1.0,
        end=3.0005,
        keep_intervals=[KeepInterval(start=1.0005, end=3.0)],
    )
    direct_rec = JobRecord(
        job_id="job-direct",
        candidates=[clip_no_words, clip_zero_len, clip_explicit_keeps, clip_all_gaps, clip_sub_ms],
    )

    d_nowords = direct_rec.clip_to_dict(clip_no_words)
    assert d_nowords["keep_intervals"] == [{"start": 1.0, "end": 4.0}]
    assert d_nowords["silence_gaps"] == []

    d_zero = direct_rec.clip_to_dict(clip_zero_len)
    assert d_zero["keep_intervals"] == []
    assert d_zero["silence_gaps"] == []

    d_explicit = direct_rec.clip_to_dict(clip_explicit_keeps)
    assert d_explicit["keep_intervals"] == [
        {"start": 1.0, "end": 2.5},
        {"start": 4.0, "end": 6.0},
    ]
    assert d_explicit["silence_gaps"] == [{"start": 2.5, "end": 4.0}]

    d_gaps = direct_rec.clip_to_dict(clip_all_gaps)
    assert d_gaps["keep_intervals"] == [
        {"start": 1.2, "end": 2.5},
        {"start": 3.5, "end": 4.8},
    ]
    assert d_gaps["silence_gaps"] == [
        {"start": 1.0, "end": 1.2},
        {"start": 2.5, "end": 3.5},
        {"start": 4.8, "end": 5.5},
    ]

    d_subms = direct_rec.clip_to_dict(clip_sub_ms)
    assert d_subms["silence_gaps"] == []

    # 2. API + configured settings + trim recomputation
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    base_cfg = _make_settings(tmp_path)
    cfg = base_cfg.model_copy(
        update={
            "highlight": HighlightConfig(
                jump_cut_min_silence_sec=0.50,
                jump_cut_padding_sec=0.10,
            )
        }
    )

    pause_words = [
        WordToken(word="Wait", start=0.0, end=0.4),
        # 1.6s silence pause between "Wait" (0.4) and "listen" (2.0)
        WordToken(word="listen", start=2.0, end=2.5),
        WordToken(word="closely", start=2.55, end=3.1),
        WordToken(word="now", start=3.15, end=3.6),
    ]
    clip_pause = ClipCandidate(
        clip_id="clip-pause",
        start=0.0,
        end=3.6,
        start_word_idx=0,
        end_word_idx=3,
        title="Paused Hook",
        virality_score=95.0,
        transcript_text="Wait listen closely now",
        words=pause_words,
    )
    rec_api = JobRecord(
        job_id="job-silences",
        status="ready",
        stage="ready",
        progress=100,
        source_path=str(tmp_path / "src.mp4"),
        duration_sec=3.6,
        transcript=Transcript(
            source_id="sil",
            language="en",
            duration_sec=3.6,
            words=pause_words,
            text="Wait listen closely now",
        ),
        candidates=[clip_pause],
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    # Write job JSON without pre-seeded keep_intervals so JobManager computes with cfg.highlight
    disk_raw = rec_api.to_disk_dict()
    disk_raw["clips"][0]["keep_intervals"] = []
    (jobs_dir / "job-silences.json").write_text(json.dumps(disk_raw), encoding="utf-8")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        loaded_clip = client.get("/api/jobs/job-silences").json()["clips"][0]
        assert loaded_clip["keep_intervals"] == [
            {"start": 0.0, "end": 0.5},
            {"start": 1.9, "end": 3.6},
        ]
        assert loaded_clip["silence_gaps"] == [{"start": 0.5, "end": 1.9}]

        # Toggling jump_cuts_enabled=False keeps silence_gaps visible for timeline UI
        r_toggle = client.patch(
            "/api/jobs/job-silences/clips/clip-pause",
            json={"jump_cuts_enabled": False},
        )
        assert r_toggle.status_code == 200
        assert r_toggle.json()["silence_gaps"] == [{"start": 0.5, "end": 1.9}]

        # Trimming start_word_idx to 1 clears keep_intervals & immediately recomputes
        r_trim = client.patch(
            "/api/jobs/job-silences/clips/clip-pause",
            json={"start_word_idx": 1},
        )
        assert r_trim.status_code == 200
        trimmed = r_trim.json()
        assert trimmed["start"] == 2.0
        assert trimmed["end"] == 3.6
        assert trimmed["keep_intervals"] == [{"start": 2.0, "end": 3.6}]
        assert trimmed["silence_gaps"] == []


def _generate_test_mp3_bytes(tmp_path: Path, duration_sec: float = 0.6) -> bytes:
    out_mp3 = tmp_path / "gen_test.mp3"
    proc = subprocess.run(
        [
            resolve_ffmpeg_binary(),
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=220:sample_rate=44100:duration={duration_sec}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(out_mp3),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    return out_mp3.read_bytes()


def test_music_list_and_upload_endpoints(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    music_dir = cfg.resolve_path(cfg.paths.music)

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        # Missing directory creates safely and returns empty track list
        r_empty = client.get("/api/music")
        assert r_empty.status_code == 200
        assert r_empty.json() == {"tracks": []}
        assert music_dir.is_dir()

        # Non-audio files and directories are ignored; invalid audio returns duration_sec=None
        (music_dir / ".gitkeep").write_text("", encoding="utf-8")
        (music_dir / "notes.txt").write_text("ignore", encoding="utf-8")
        (music_dir / "subdir.mp3").mkdir()
        (music_dir / "dummy.wav").write_bytes(b"not-a-real-wav")

        mp3_bytes = _generate_test_mp3_bytes(tmp_path, duration_sec=0.6)
        r_up = client.post(
            "/api/music",
            files={"file": ("../../unsafe dir/Alpha Beat!.mp3", mp3_bytes, "audio/mpeg")},
        )
        assert r_up.status_code == 201
        up_json = r_up.json()
        assert up_json["filename"] == "Alpha_Beat.mp3"
        assert ".." not in up_json["filename"]
        assert up_json["track"]["filename"] == "Alpha_Beat.mp3"
        assert up_json["track"]["size_bytes"] == len(mp3_bytes)
        assert up_json["track"]["duration_sec"] == pytest.approx(0.6, abs=0.25)
        assert (music_dir / "Alpha_Beat.mp3").is_file()
        assert not (tmp_path / "Alpha_Beat.mp3").exists()
        assert not (tmp_path.parent / "Alpha_Beat.mp3").exists()

        # List returns sorted tracks with graceful duration fallback on unreadable file
        r_list = client.get("/api/music")
        assert r_list.status_code == 200
        tracks = r_list.json()["tracks"]
        assert [t["filename"] for t in tracks] == ["Alpha_Beat.mp3", "dummy.wav"]
        assert tracks[0]["duration_sec"] == pytest.approx(0.6, abs=0.25)
        assert tracks[1]["duration_sec"] is None

        # Reject invalid extensions, empty uploads, missing file, null bytes, and empty stems
        assert (
            client.post(
                "/api/music",
                files={"file": ("bad.exe", b"mz", "application/octet-stream")},
            ).status_code
            == 400
        )
        assert (
            client.post("/api/music", files={"file": ("bad.txt", b"hello", "text/plain")})
            .status_code
            == 400
        )
        assert (
            client.post("/api/music", files={"file": ("empty.mp3", b"", "audio/mpeg")}).status_code
            == 400
        )
        assert (
            client.post("/api/music", files={"file": (".mp3", b"data", "audio/mpeg")}).status_code
            == 400
        )
        assert (
            client.post("/api/music", files={"file": ("..", b"data", "audio/mpeg")}).status_code
            == 400
        )
        assert (
            client.post(
                "/api/music", files={"file": ("evil\x00.mp3", b"data", "audio/mpeg")}
            ).status_code
            == 400
        )
        assert client.post("/api/music").status_code == 400


def test_clip_music_patch_dirty_and_render_wiring(tmp_path: Path) -> None:
    from src.web.jobs import JobRecord

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    # Give spotlight preset a default music_track so clearing to None proves removal
    spotlight_path = presets_dir / "spotlight.json"
    spotlight_data = json.loads(spotlight_path.read_text(encoding="utf-8"))
    spotlight_data["music_track"] = "preset_default.mp3"
    spotlight_path.write_text(json.dumps(spotlight_data), encoding="utf-8")

    base_cfg = _make_settings(tmp_path)
    cfg = base_cfg.model_copy(update={"render": RenderConfig(music_volume=0.80)})
    music_dir = cfg.resolve_path(cfg.paths.music)
    music_dir.mkdir(parents=True, exist_ok=True)
    track_name = "v1 (1).mp3"
    (music_dir / track_name).write_bytes(b"fake-mp3-track-data")

    sample = _sample_analyze_result(tmp_path, job_id="job-music")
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
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    raw_disk = rec.to_disk_dict()
    for raw_c in raw_disk["clips"]:
        raw_c.pop("music_volume", None)
    (jobs_dir / "job-music.json").write_text(json.dumps(raw_disk), encoding="utf-8")

    captured_renders: list[dict[str, Any]] = []

    def fake_render_selected(
        analyze_result: AnalyzeResult,
        clip_ids: list[str] | None = None,
        brand_kit: Any = None,
        *,
        music_track: Any = None,
        music_volume: float | None = None,
        **_: Any,
    ) -> list[RenderResult]:
        cid = clip_ids[0]
        captured_renders.append(
            {
                "clip_id": cid,
                "brand_kit": brand_kit,
                "music_track": music_track,
                "music_volume": music_volume,
            }
        )
        out_dir = cfg.resolve_path(cfg.paths.final)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{analyze_result.job_id}_{cid}.mp4"
        out_file.write_bytes(b"mp4-bytes")
        return [
            RenderResult(
                job_id=analyze_result.job_id,
                clip_id=cid,
                output_path=str(out_file),
                duration_sec=3.0,
                encoder_used="libx264",
                file_size_bytes=9,
            )
        ]

    def _wait_clip(
        client: TestClient, job_id: str, clip_id: str, statuses: set[str]
    ) -> dict[str, Any]:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job_json = client.get(f"/api/jobs/{job_id}").json()
            c = next(x for x in job_json["clips"] if x["clip_id"] == clip_id)
            if c["render_status"] in statuses:
                return c
            time.sleep(0.02)
        raise AssertionError(f"Clip {clip_id} did not reach {statuses}")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        # New clip hydrates default music_volume clamped to 0.5 and music_file=None
        c1 = next(
            c
            for c in client.get("/api/jobs/job-music").json()["clips"]
            if c["clip_id"] == "clip-01"
        )
        assert c1["music_file"] is None
        assert c1["music_volume"] == pytest.approx(0.5)

        # Reject path traversal and disallowed extensions on PATCH
        for bad_music in ("../evil.mp3", "sub/beat.mp3", "sub\\beat.mp3", "bad\x00.mp3", "bad.exe"):
            assert (
                client.patch(
                    "/api/jobs/job-music/clips/clip-01", json={"music_file": bad_music}
                ).status_code
                == 400
            )
        for bad_vol in (-0.1, 0.51, 0.9):
            assert (
                client.patch(
                    "/api/jobs/job-music/clips/clip-01", json={"music_volume": bad_vol}
                ).status_code
                in (400, 422)
            )

        # Set valid music track with spaces/parentheses + volume and render
        r_set = client.patch(
            "/api/jobs/job-music/clips/clip-01",
            json={"music_file": track_name, "music_volume": 0.14},
        )
        assert r_set.status_code == 200
        assert r_set.json()["music_file"] == track_name
        assert r_set.json()["music_volume"] == pytest.approx(0.14)
        assert r_set.json()["needs_rerender"] is False

        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            assert (
                client.post(
                    "/api/jobs/job-music/render", json={"clip_ids": ["clip-01"]}
                ).status_code
                == 202
            )
            rendered = _wait_clip(client, "job-music", "clip-01", {"rendered"})
            assert rendered["needs_rerender"] is False

        assert captured_renders[-1]["music_track"] == str((music_dir / track_name).resolve())
        assert captured_renders[-1]["music_volume"] == pytest.approx(0.14)
        assert isinstance(captured_renders[-1]["brand_kit"], BrandKit)
        assert captured_renders[-1]["brand_kit"].music_track == str(
            (music_dir / track_name).resolve()
        )
        assert captured_renders[-1]["brand_kit"].music_volume == pytest.approx(0.14)

        # Changing music_volume on a rendered clip marks needs_rerender=True & dirty=True
        r_vol = client.patch(
            "/api/jobs/job-music/clips/clip-01", json={"music_volume": 0.31}
        )
        assert r_vol.status_code == 200
        assert r_vol.json()["needs_rerender"] is True
        assert r_vol.json()["dirty"] is True

        # Re-render clean, then clear music_file via "" -> None and verify dirty + cleared music
        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            client.post("/api/jobs/job-music/render", json={"clip_ids": ["clip-01"]})
            _wait_clip(client, "job-music", "clip-01", {"rendered"})

        r_clear = client.patch("/api/jobs/job-music/clips/clip-01", json={"music_file": ""})
        assert r_clear.status_code == 200
        assert r_clear.json()["music_file"] is None
        assert r_clear.json()["needs_rerender"] is True
        assert r_clear.json()["dirty"] is True

        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            client.post("/api/jobs/job-music/render", json={"clip_ids": ["clip-01"]})
            _wait_clip(client, "job-music", "clip-01", {"rendered"})

        assert captured_renders[-1]["music_track"] is None
        assert captured_renders[-1]["brand_kit"].music_track is None

        # Missing music file on disk fails render loudly
        client.patch(
            "/api/jobs/job-music/clips/clip-01", json={"music_file": "missing_on_disk.mp3"}
        )
        client.post("/api/jobs/job-music/render", json={"clip_ids": ["clip-01"]})
        failed = _wait_clip(client, "job-music", "clip-01", {"failed"})
        assert "not found" in (failed["render_error"] or "").lower()


def test_subtitles_export_srt_and_ass_with_jump_cuts(tmp_path: Path) -> None:
    from src.web.jobs import JobRecord

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    base_cfg = _make_settings(tmp_path)
    cfg = base_cfg.model_copy(
        update={
            "highlight": HighlightConfig(
                jump_cut_min_silence_sec=0.50,
                jump_cut_padding_sec=0.10,
            )
        }
    )

    words = [
        WordToken(word="Wait", start=10.0, end=10.4),
        # 1.6s silence gap between 10.4 and 12.0 -> cut to [10.0, 10.5] and [11.9, 13.6]
        WordToken(word="listen", start=12.0, end=12.5),
        WordToken(word="closely", start=12.55, end=13.1),
        WordToken(word="now.", start=13.15, end=13.6),
    ]
    clip = ClipCandidate(
        clip_id="clip-sub",
        start=10.0,
        end=13.6,
        start_word_idx=0,
        end_word_idx=3,
        hook_line="WAIT FOR IT",
        hook_banner="WAIT FOR IT",
        title="Hook Moment!",
        emphasis_words=["closely"],
        virality_score=94.0,
        words=words,
    )
    rec = JobRecord(
        job_id="job-subs",
        status="ready",
        stage="ready",
        progress=100,
        source_path=str(tmp_path / "src.mp4"),
        duration_sec=15.0,
        transcript=Transcript(
            source_id="subs",
            language="en",
            duration_sec=15.0,
            words=words,
            text="Wait listen closely now.",
        ),
        candidates=[clip],
        jump_cut_min_silence_sec=0.50,
        jump_cut_padding_sec=0.10,
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-subs.json").write_text(json.dumps(rec.to_disk_dict()), encoding="utf-8")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        # Error cases
        assert (
            client.get("/api/jobs/job-subs/clips/clip-sub/subtitles?format=vtt").status_code
            == 400
        )
        assert client.get("/api/jobs/missing/clips/clip-sub/subtitles").status_code == 404
        assert client.get("/api/jobs/job-subs/clips/missing/subtitles").status_code == 404

        # Jump-cuts enabled (default): silence [10.5, 11.9] removed ->
        # "Wait" is at [0.0, 0.4] and "listen" starts at 0.5 + (12.0 - 11.9) = 0.6s
        # (gap becomes 0.2s <= 0.35s, so "Wait listen" chunks together cleanly!).
        r_srt_jc = client.get("/api/jobs/job-subs/clips/clip-sub/subtitles")
        assert r_srt_jc.status_code == 200
        assert r_srt_jc.headers["content-type"].startswith("text/plain")
        assert (
            r_srt_jc.headers["content-disposition"]
            == 'attachment; filename="Hook_Moment_clip-sub.srt"'
        )
        srt_jc = r_srt_jc.text
        assert (
            "1\n00:00:00,000 --> 00:00:01,100\nWait listen\n\n"
            "2\n00:00:01,150 --> 00:00:02,200\nclosely now.\n\n"
        ) == srt_jc

        # ASS export uses TimelineMapper post-jump-cut time, HookBanner, preset & emphasis
        r_ass_jc = client.get("/api/jobs/job-subs/clips/clip-sub/subtitles?format=ass")
        assert r_ass_jc.status_code == 200
        assert (
            r_ass_jc.headers["content-disposition"]
            == 'attachment; filename="Hook_Moment_clip-sub.ass"'
        )
        ass_jc = r_ass_jc.text
        assert "PlayResX: 1080" in ass_jc
        assert "PlayResY: 1920" in ass_jc
        assert "HookBanner" in ass_jc
        assert "WAIT FOR IT" in ass_jc
        assert "Dialogue: 0,0:00:00.60,0:00:01.10,WordPop" in ass_jc
        assert r"{\c&H0000FFFF&}CLOSELY{\r}" in ass_jc

        # Disable jump-cuts: keeps [10.0, 13.6] shifted to [0.0, 3.6] -> "listen" starts at 2.0s!
        client.patch(
            "/api/jobs/job-subs/clips/clip-sub",
            json={"jump_cuts_enabled": False, "word_index": 2, "word_text": "sharply"},
        )
        r_srt_raw = client.get("/api/jobs/job-subs/clips/clip-sub/subtitles?format=srt")
        assert r_srt_raw.status_code == 200
        assert (
            "1\n00:00:00,000 --> 00:00:00,400\nWait\n\n"
            "2\n00:00:02,000 --> 00:00:03,100\nlisten sharply\n\n"
            "3\n00:00:03,150 --> 00:00:03,600\nnow.\n\n"
        ) == r_srt_raw.text


def test_analyze_cookies_from_browser_json_multipart_and_persistence(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)

    seen_cookies: list[str | None] = []

    def fake_analyze(
        source: str,
        custom_prompt: str | None = None,
        *,
        settings: AppSettings | None = None,
        job_id: str | None = None,
        work_dir: Path | None = None,
        **_: Any,
    ) -> AnalyzeResult:
        seen_cookies.append(settings.ingest.cookies_from_browser if settings else None)
        return _sample_analyze_result(tmp_path, job_id=job_id or "job-cookie")

    with TestClient(app) as client:
        # Unsupported browser strings fail with 400
        assert (
            client.post(
                "/api/analyze",
                json={"source_url": "https://youtube.com/watch?v=x", "cookies_from_browser": "ie6"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/analyze",
                data={
                    "source_url": "https://youtube.com/watch?v=x",
                    "cookies_from_browser": "chrome;bad",
                },
            ).status_code
            == 400
        )

        with patch("src.pipeline.analyze", side_effect=fake_analyze):
            r_json = client.post(
                "/api/analyze",
                json={
                    "source_url": "https://youtube.com/watch?v=abc",
                    "cookies_from_browser": "Chrome",
                },
            )
            assert r_json.status_code == 202
            jid_json = r_json.json()["job_id"]
            assert r_json.json()["job"]["cookies_from_browser"] == "chrome"
            ready_json = _wait_for_job_terminal(client, jid_json)
            assert ready_json["cookies_from_browser"] == "chrome"

            r_form = client.post(
                "/api/analyze",
                data={
                    "source_url": "https://youtube.com/watch?v=def",
                    "cookies_from_browser": "firefox",
                },
            )
            assert r_form.status_code == 202
            jid_form = r_form.json()["job_id"]
            ready_form = _wait_for_job_terminal(client, jid_form)
            assert ready_form["cookies_from_browser"] == "firefox"

            r_none = client.post(
                "/api/analyze",
                json={
                    "source_url": "https://youtube.com/watch?v=ghi",
                    "cookies_from_browser": "none",
                },
            )
            assert r_none.status_code == 202
            jid_none = r_none.json()["job_id"]
            ready_none = _wait_for_job_terminal(client, jid_none)
            assert ready_none["cookies_from_browser"] is None

        assert seen_cookies == ["chrome", "firefox", None]

    # Verify cookies_from_browser persists across JobManager reload
    app_reloaded = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app_reloaded) as client2:
        assert client2.get(f"/api/jobs/{jid_json}").json()["cookies_from_browser"] == "chrome"
        assert client2.get(f"/api/jobs/{jid_form}").json()["cookies_from_browser"] == "firefox"
        assert client2.get(f"/api/jobs/{jid_none}").json()["cookies_from_browser"] is None


def _generate_test_mp4_bytes(tmp_path: Path, duration_sec: float = 0.8) -> bytes:
    ffmpeg_bin = resolve_ffmpeg_binary()
    out_mp4 = tmp_path / "_gen_test_video.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x240:rate=15:duration={duration_sec:.2f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec:.2f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"
    return out_mp4.read_bytes()


def test_v22_clip_fields_aspect_retention_split_persistence_and_render_wiring(
    tmp_path: Path,
) -> None:
    from src.web.jobs import JobRecord

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    bg_dir = cfg.resolve_path(cfg.paths.backgrounds)
    bg_dir.mkdir(parents=True, exist_ok=True)
    bg_name = "subway_runner (1).mp4"
    (bg_dir / bg_name).write_bytes(b"fake-bg-mp4-data")

    sample = _sample_analyze_result(tmp_path, job_id="job-v22")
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
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-v22.json").write_text(
        json.dumps(rec.to_disk_dict()), encoding="utf-8"
    )

    plan = LayoutPlan(
        clip_id="clip-01",
        source_width=1920,
        source_height=1080,
        target_width=1080,
        target_height=1350,
        aspect_ratio="4:5",
    )
    req_45 = RenderRequest(
        job_id="job-v22",
        clip=sample.candidates[1],
        layout_plan=plan,
        brand_kit=BrandKit(),
        aspect_ratio="4:5",
    )
    forced_split = apply_forced_layout_mode(req_45, "retention_split")
    assert forced_split.layout_plan.mode == "retention_split"
    assert forced_split.layout_plan.layout_mode == "retention_split"
    assert forced_split.layout_plan.crop_width == 1080
    assert forced_split.layout_plan.scaled_width == 1198

    captured_renders: list[dict[str, Any]] = []

    def fake_render_selected(
        analyze_result: AnalyzeResult,
        clip_ids: list[str] | None = None,
        *,
        settings: AppSettings | None = None,
        **_: Any,
    ) -> list[RenderResult]:
        cid = (clip_ids or ["clip-01"])[0]
        cand = next(c for c in analyze_result.candidates if c.clip_id == cid)
        captured_renders.append({"candidate": cand, "settings": settings})
        out_dir = cfg.resolve_path(cfg.paths.final)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{analyze_result.job_id}_{cid}.mp4"
        out_file.write_bytes(b"mp4-v22")
        cover_file = out_file.with_suffix(".cover.jpg")
        cover_file.write_bytes(b"\xff\xd8\xffmock-cover")
        return [
            RenderResult(
                job_id=analyze_result.job_id,
                clip_id=cid,
                output_path=str(out_file),
                cover_image_path=str(cover_file),
                duration_sec=3.0,
                encoder_used="libx264",
                file_size_bytes=7,
            )
        ]

    def _wait_clip(client: TestClient, status_set: set[str]) -> dict[str, Any]:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job_json = client.get("/api/jobs/job-v22").json()
            c = next(x for x in job_json["clips"] if x["clip_id"] == "clip-01")
            if c["render_status"] in status_set:
                return c
            time.sleep(0.02)
        raise AssertionError(f"Clip did not reach {status_set}")

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        c1 = next(
            c
            for c in client.get("/api/jobs/job-v22").json()["clips"]
            if c["clip_id"] == "clip-01"
        )
        assert c1["aspect_ratio"] == "9:16"
        assert c1["retention_background"] is None
        assert c1["punch_zoom_enabled"] is False
        assert c1["profanity_bleep_enabled"] is False
        assert c1["translated_language"] is None
        assert c1["cover_image_path"] is None
        assert c1["cover_url"] is None

        # Reject invalid aspect ratio, accept 16:9, reject missing/traversal retention backgrounds
        assert (
            client.patch(
                "/api/jobs/job-v22/clips/clip-01", json={"aspect_ratio": "21:9"}
            ).status_code
            in (400, 422)
        )
        assert (
            client.patch(
                "/api/jobs/job-v22/clips/clip-01", json={"aspect_ratio": "16:9"}
            ).status_code
            == 200
        )
        for bad_bg in ("../evil.mp4", "bad\x00.mp4", "bad.exe", "sub/bg.mp4", "sub\\bg.mp4"):
            assert (
                client.patch(
                    "/api/jobs/job-v22/clips/clip-01",
                    json={"retention_background": bad_bg},
                ).status_code
                == 400
            )

        # Missing retention background on disk fails render loudly without silent fallback
        assert (
            client.patch(
                "/api/jobs/job-v22/clips/clip-01",
                json={"layout_mode": "retention_split", "retention_background": "missing.mp4"},
            ).status_code
            == 200
        )
        assert (
            client.post("/api/jobs/job-v22/render", json={"clip_ids": ["clip-01"]}).status_code
            == 202
        )
        failed_bg = _wait_clip(client, {"failed"})
        assert "not found" in (failed_bg["render_error"] or "").lower()

        # Patch all v2.2 settings cleanly
        r_patch = client.patch(
            "/api/jobs/job-v22/clips/clip-01",
            json={
                "aspect_ratio": "4:5",
                "layout_mode": "retention_split",
                "retention_background": bg_name,
                "punch_zoom_enabled": True,
                "profanity_bleep_enabled": True,
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()
        assert patched["aspect_ratio"] == "4:5"
        assert patched["layout_mode"] == "retention_split"
        assert patched["retention_background"] == bg_name
        assert patched["punch_zoom_enabled"] is True
        assert patched["profanity_bleep_enabled"] is True

        with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
            assert (
                client.post("/api/jobs/job-v22/render", json={"clip_ids": ["clip-01"]}).status_code
                == 202
            )
            rendered = _wait_clip(client, {"rendered"})

        assert rendered["needs_rerender"] is False
        assert rendered["cover_url"] == "/api/jobs/job-v22/clips/clip-01/cover"
        assert Path(rendered["cover_image_path"]).is_file()
        assert rendered["render_result"]["cover_image_path"] == rendered["cover_image_path"]
        assert captured_renders[-1]["settings"].render.target_width == 1080
        assert captured_renders[-1]["settings"].render.target_height == 1350
        cand = captured_renders[-1]["candidate"]
        assert cand.aspect_ratio == "4:5"
        assert cand.retention_background == str((bg_dir / bg_name).resolve())
        assert cand.punch_zoom_enabled is True
        assert cand.profanity_bleep_enabled is True

        # Mutating v2.2 render settings after render marks needs_rerender=True & dirty=True
        for key, value in (
            ("aspect_ratio", "1:1"),
            ("punch_zoom_enabled", False),
            ("profanity_bleep_enabled", False),
            ("retention_background", ""),
        ):
            r_dirty = client.patch("/api/jobs/job-v22/clips/clip-01", json={key: value})
            assert r_dirty.status_code == 200
            assert r_dirty.json()["needs_rerender"] is True
            assert r_dirty.json()["dirty"] is True

        # BrandKit intro_clip & outro_clip normalization & traversal guard
        r_bk = client.post(
            "/api/brand-kits",
            json={
                "name": "brand_intro_outro",
                "intro_clip": "  assets/intro.mp4  ",
                "outro_clip": "  ",
            },
        )
        assert r_bk.status_code == 200
        assert r_bk.json()["brand_kit"]["intro_clip"] == "assets/intro.mp4"
        assert r_bk.json()["brand_kit"]["outro_clip"] is None
        assert (
            client.post(
                "/api/brand-kits",
                json={"name": "bad_intro", "intro_clip": "../../secret.mp4"},
            ).status_code
            == 400
        )

    # Reload from disk and verify persisted v2.2 clip fields
    app_reloaded = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app_reloaded) as client2:
        c_reloaded = next(
            c
            for c in client2.get("/api/jobs/job-v22").json()["clips"]
            if c["clip_id"] == "clip-01"
        )
        assert c_reloaded["aspect_ratio"] == "1:1"
        assert c_reloaded["retention_background"] is None
        assert c_reloaded["punch_zoom_enabled"] is False
        assert c_reloaded["profanity_bleep_enabled"] is False
        assert c_reloaded["needs_rerender"] is True
        assert c_reloaded["cover_url"] == "/api/jobs/job-v22/clips/clip-01/cover"


def test_backgrounds_list_and_upload_endpoints(tmp_path: Path) -> None:
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)

    with TestClient(app) as client:
        assert client.get("/api/backgrounds").json() == {"backgrounds": []}

        mp4_bytes = _generate_test_mp4_bytes(tmp_path, duration_sec=0.8)
        r_up = client.post(
            "/api/backgrounds",
            files={"file": ("../../Parkour Loop (1).mp4", mp4_bytes, "video/mp4")},
        )
        assert r_up.status_code == 201
        bg_info = r_up.json()["background"]
        assert bg_info["filename"] == "Parkour_Loop_1.mp4"
        assert bg_info["size_bytes"] == len(mp4_bytes)
        assert bg_info["duration_sec"] == pytest.approx(0.8, abs=0.3)

        r_up2 = client.post(
            "/api/backgrounds",
            files={"file": ("Alpha_Slime.mov", b"fake-mov-data", "video/quicktime")},
        )
        assert r_up2.status_code == 201

        listed = client.get("/api/backgrounds").json()["backgrounds"]
        assert [b["filename"] for b in listed] == ["Alpha_Slime.mov", "Parkour_Loop_1.mp4"]

        for bad_name, content in (
            ("bad.exe", b"mz"),
            ("bad.mp3", b"audio"),
            ("empty.mp4", b""),
            (".mp4", b"data"),
            ("..", b"data"),
            ("evil\x00.mp4", b"data"),
        ):
            assert (
                client.post(
                    "/api/backgrounds",
                    files={"file": (bad_name, content, "application/octet-stream")},
                ).status_code
                == 400
            )
        assert client.post("/api/backgrounds").status_code == 400


def test_fcpxml_export_and_translate_clip_endpoints(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    from src.web.jobs import ClipRenderResultInfo, ClipUIState, JobRecord

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    sample = _sample_analyze_result(tmp_path, job_id="job-v22-exp")

    out_mp4 = cfg.resolve_path(cfg.paths.final) / "job-v22-exp_clip-01.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(b"rendered-mp4")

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
        clip_states={
            "clip-01": ClipUIState(
                aspect_ratio="1:1",
                render_status="rendered",
                render_progress=100,
                render_result=ClipRenderResultInfo(
                    output_path=str(out_mp4),
                    duration_sec=3.2,
                    encoder_used="libx264",
                    file_size_bytes=out_mp4.stat().st_size,
                    video_url="/api/jobs/job-v22-exp/clips/clip-01/video",
                ),
            )
        },
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-v22-exp.json").write_text(
        json.dumps(rec.to_disk_dict()), encoding="utf-8"
    )

    class _FakeTranslateProvider:
        provider_name = "groq"
        model_name = "openai/gpt-oss-120b"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def generate_structured(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            response_model: type[Any],
            **_: Any,
        ) -> Any:
            self.calls.append(user_prompt)
            is_spanish = "Spanish" in system_prompt or "Spanish" in user_prompt
            if is_spanish:
                payload = {
                    "title": "La IA cambia todo",
                    "hook_banner": "LA IA CAMBIA TODO",
                    "phrases": [
                        {"phrase_index": 0, "translated_text": "La IA cambia todo ahora mismo."},
                    ],
                }
            else:
                payload = {
                    "title": "AI Sab Badal Raha Hai",
                    "hook_banner": "AI SAB BADAL DEGA",
                    "phrases": [
                        {
                            "phrase_index": 0,
                            "translated_text": "AI abhi sab kuch badal raha hai.",
                        },
                    ],
                }
            return response_model.model_validate(payload)

    fake_provider = _FakeTranslateProvider()
    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)

    with TestClient(app) as client:
        assert "Hinglish" in client.get("/config").json()["supported_languages"]

        # Export .fcpxml and verify valid XML + 1:1 format dimensions + spine + markers
        r_xml = client.get("/api/jobs/job-v22-exp/clips/clip-01/fcpxml")
        assert r_xml.status_code == 200
        assert "application/xml" in r_xml.headers["content-type"]
        assert ".fcpxml" in r_xml.headers["content-disposition"]
        root = ET.fromstring(r_xml.text)
        assert root.tag == "fcpxml"
        assert root.attrib["version"] == "1.10"
        fmt_el = root.find("./resources/format")
        assert fmt_el is not None
        assert fmt_el.attrib["width"] == "1080"
        assert fmt_el.attrib["height"] == "1080"
        assert len(root.findall(".//spine/asset-clip")) >= 1
        assert len(root.findall(".//marker")) >= 1

        # Reject invalid language / missing language
        assert (
            client.post(
                "/api/jobs/job-v22-exp/clips/clip-01/translate",
                json={"target_language": "Klingon"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/jobs/job-v22-exp/clips/clip-01/translate",
                json={},
            ).status_code
            == 400
        )

        with patch("src.translator.get_llm_provider", return_value=fake_provider):
            r_hi = client.post(
                "/api/jobs/job-v22-exp/clips/clip-01/translate",
                json={"target_language": "Hinglish"},
            )
            assert r_hi.status_code == 200
            c_hi = r_hi.json()["clip"]
            assert c_hi["translated_language"] == "Hinglish"
            assert c_hi["title"] == "AI Sab Badal Raha Hai"
            assert c_hi["hook_banner"] == "AI SAB BADAL DEGA"
            assert c_hi["needs_rerender"] is True
            assert c_hi["original_title"] == "Top Viral Clip"
            assert c_hi["original_hook_banner"] == "AI CHANGES EVERYTHING"
            assert [w["word"] for w in c_hi["original_words"]] == [
                "AI",
                "changes",
                "everything",
                "right",
                "now.",
            ]

            # Re-translating directly to Spanish translates from original English & keeps originals
            r_es = client.post(
                "/api/jobs/job-v22-exp/clips/clip-01/translate",
                json={"target_language": "Spanish"},
            )
            assert r_es.status_code == 200
            c_es = r_es.json()["clip"]
            assert c_es["translated_language"] == "Spanish"
            assert c_es["title"] == "La IA cambia todo"
            assert c_es["original_title"] == "Top Viral Clip"
            assert [w["word"] for w in c_es["original_words"]] == [
                "AI",
                "changes",
                "everything",
                "right",
                "now.",
            ]
            assert "AI changes everything right now." in fake_provider.calls[-1]

        # Word typo edit on translated clip modifies clip words without mutating source transcript
        r_typo = client.patch(
            "/api/jobs/job-v22-exp/clips/clip-01",
            json={"word_index": 0, "word_text": "La!"},
        )
        assert r_typo.status_code == 200
        assert r_typo.json()["words"][0]["word"] == "La!"
        assert client.get("/api/jobs/job-v22-exp").json()["transcript"]["words"][0]["word"] == "AI"

        # Revert restores original words, title, and hook banner cleanly
        r_rev = client.post(
            "/api/jobs/job-v22-exp/clips/clip-01/translate",
            json={"revert": True},
        )
        assert r_rev.status_code == 200
        c_rev = r_rev.json()["clip"]
        assert c_rev["translated_language"] is None
        assert c_rev["title"] == "Top Viral Clip"
        assert c_rev["hook_banner"] == "AI CHANGES EVERYTHING"
        assert c_rev["original_words"] == []
        assert [w["word"] for w in c_rev["words"]] == [
            "AI",
            "changes",
            "everything",
            "right",
            "now.",
        ]


def test_cover_extract_and_serve_endpoints(tmp_path: Path) -> None:
    from src.web.jobs import ClipRenderResultInfo, ClipUIState, JobRecord

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    sample = _sample_analyze_result(tmp_path, job_id="job-cover")

    out_mp4 = cfg.resolve_path(cfg.paths.final) / "job-cover_clip-01.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(_generate_test_mp4_bytes(tmp_path, duration_sec=1.0))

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
        clip_states={
            "clip-01": ClipUIState(
                render_status="rendered",
                render_progress=100,
                render_result=ClipRenderResultInfo(
                    output_path=str(out_mp4),
                    duration_sec=1.0,
                    encoder_used="libx264",
                    file_size_bytes=out_mp4.stat().st_size,
                    video_url="/api/jobs/job-cover/clips/clip-01/video",
                ),
            )
        },
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "job-cover.json").write_text(
        json.dumps(rec.to_disk_dict()), encoding="utf-8"
    )

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    with TestClient(app) as client:
        assert client.get("/api/jobs/job-cover/clips/clip-01/cover").status_code == 404

        r_ext = client.post(
            "/api/jobs/job-cover/clips/clip-01/cover",
            json={"include_hook_banner": True},
        )
        assert r_ext.status_code == 200
        ext_json = r_ext.json()
        assert ext_json["width"] == 320
        assert ext_json["height"] == 240
        assert ext_json["file_size_bytes"] > 0
        assert Path(ext_json["cover_image_path"]).is_file()
        assert ext_json["clip"]["cover_url"] == "/api/jobs/job-cover/clips/clip-01/cover"

        r_get = client.get("/api/jobs/job-cover/clips/clip-01/cover")
        assert r_get.status_code == 200
        assert r_get.headers["content-type"] == "image/jpeg"
        assert r_get.content.startswith(b"\xff\xd8")
        assert "attachment" not in r_get.headers.get("content-disposition", "")

        r_dl = client.get("/api/jobs/job-cover/clips/clip-01/cover?download=1")
        assert r_dl.status_code == 200
        assert "attachment" in r_dl.headers.get("content-disposition", "")


def test_studio_ui_v22_obsidian_and_anti_slop_guardrails() -> None:
    import re

    from src.config import PROJECT_ROOT

    static_dir = PROJECT_ROOT / "src" / "web" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    js = (static_dir / "app.js").read_text(encoding="utf-8")
    bundle = "\n".join((html, css, js))
    lowered = bundle.lower()

    for required_id in (
        "aspectRatioGroup",
        "retentionBgPanel",
        "retentionBgSelect",
        "uploadBackgroundBtn",
        "togglePunchZoom",
        "toggleProfanityBleep",
        "translateLangSelect",
        "revertTranslationBtn",
        "exportFcpxmlBtn",
        "extractCoverBtn",
        "coverPreviewCard",
        "bkIntroClip",
        "bkOutroClip",
        "retention_split",
    ):
        assert required_id in html, f"Missing Studio UI v2.2 ID/value: {required_id}"

    assert "backdrop-filter" not in lowered
    assert "cdn.tailwindcss" not in lowered
    assert re.search(r"<video\b[^>]*\bcontrols\b", bundle, re.IGNORECASE) is None
    assert re.search(r"indigo|violet|purple|fuchsia", bundle, re.IGNORECASE) is None
    for pattern in (
        re.escape("op" + "us" + " clip"),
        re.escape("op" + "us" + "clip"),
        re.escape("clip" + "forge"),
        re.escape("horm" + "ozi"),
        r"\b" + "de" + r"script\b",
    ):
        assert re.search(pattern, bundle, re.IGNORECASE) is None


def test_resolve_max_parallel_jobs_auto_and_clamping() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    import src.hw_encoder as hw_encoder_mod
    from src.config import RenderConfig
    from src.web.jobs import resolve_max_parallel_jobs

    auto_cfg = SimpleNamespace(render=RenderConfig(max_parallel_jobs="auto"))
    with patch.object(
        hw_encoder_mod,
        "probe_h264_encoder",
        return_value=SimpleNamespace(codec="h264_nvenc", is_hardware=True),
    ):
        assert resolve_max_parallel_jobs(auto_cfg) == 2

    with patch.object(
        hw_encoder_mod,
        "probe_h264_encoder",
        return_value=SimpleNamespace(codec="libx264", is_hardware=False),
    ):
        assert resolve_max_parallel_jobs(auto_cfg) == 1

    assert resolve_max_parallel_jobs(SimpleNamespace(render=RenderConfig(max_parallel_jobs=1))) == 1
    assert resolve_max_parallel_jobs(SimpleNamespace(render=RenderConfig(max_parallel_jobs=3))) == 3
    zero_cfg = SimpleNamespace(render=SimpleNamespace(max_parallel_jobs=0))
    nine_cfg = SimpleNamespace(render=SimpleNamespace(max_parallel_jobs=9))
    assert resolve_max_parallel_jobs(zero_cfg) == 1
    assert resolve_max_parallel_jobs(nine_cfg) == 3


def test_v23_parallel_gpu_batch_render_no_race_and_sse_events(tmp_path: Path) -> None:
    import json
    import threading
    import time
    from types import SimpleNamespace
    from unittest.mock import patch

    import src.hw_encoder as hw_encoder_mod
    import src.pipeline as pipeline_mod
    from src.config import RenderConfig
    from src.contracts import RenderResult
    from src.web.server import create_app

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path).model_copy(
        update={"render": RenderConfig(max_parallel_jobs="auto")}
    )

    sample = _sample_analyze_result(tmp_path, job_id="job-parallel").model_copy(
        update={"duration_sec": 600.0}
    )

    with patch.object(
        hw_encoder_mod,
        "probe_h264_encoder",
        return_value=SimpleNamespace(codec="h264_nvenc", is_hardware=True),
    ):
        app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)

    assert app.state.job_manager.max_parallel_jobs == 2
    assert app.state.job_manager._render_executor._max_workers == 2

    barrier = threading.Barrier(2, timeout=5.0)
    concurrency_lock = threading.Lock()
    active_workers = 0
    max_observed = 0
    captured_kwargs: dict[str, dict[str, object]] = {}
    orig_build_layout = pipeline_mod.build_layout_plan
    orig_render_clip = pipeline_mod.render_clip

    def fake_analyze(*args, **kwargs):
        return sample

    def fake_render_selected(analyze_result, clip_ids=None, **kwargs):
        nonlocal active_workers, max_observed
        assert pipeline_mod.build_layout_plan is orig_build_layout
        assert pipeline_mod.render_clip is orig_render_clip
        cid = str(clip_ids[0])
        with concurrency_lock:
            active_workers += 1
            max_observed = max(max_observed, active_workers)
            captured_kwargs[cid] = dict(kwargs)
        try:
            barrier.wait()
            out_dir = cfg.resolve_path(cfg.paths.final) / analyze_result.job_id
            out_dir.mkdir(parents=True, exist_ok=True)
            out_mp4 = out_dir / f"{cid}.mp4"
            mp4_bytes = b"\x00\x00\x00\x18ftypmp42" + b"0" * 64
            out_mp4.write_bytes(mp4_bytes)
            clip_obj = next(c for c in analyze_result.candidates if c.clip_id == cid)
            return [
                RenderResult(
                    job_id=analyze_result.job_id,
                    clip_id=cid,
                    output_path=str(out_mp4),
                    duration_sec=clip_obj.end - clip_obj.start,
                    encoder_used="h264_nvenc",
                    file_size_bytes=len(mp4_bytes),
                )
            ]
        finally:
            with concurrency_lock:
                active_workers -= 1

    try:
        with (
            TestClient(app) as client,
            patch.object(pipeline_mod, "analyze", side_effect=fake_analyze),
            patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected),
        ):
            cfg_res = client.get("/config")
            assert cfg_res.status_code == 200
            assert cfg_res.json()["max_parallel_jobs"] == 2

            analyze_res = client.post("/api/analyze", json={"source": str(tmp_path / "in.mp4")})
            assert analyze_res.status_code == 202
            job_id = analyze_res.json()["job_id"]

            for _ in range(100):
                job_data = client.get(f"/api/jobs/{job_id}").json()
                if job_data["status"] == "ready":
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("Analyze job did not reach ready state")

            c1_id = job_data["clips"][0]["clip_id"]
            c2_id = job_data["clips"][1]["clip_id"]
            patch_res = client.patch(
                f"/api/jobs/{job_id}/clips/{c1_id}",
                json={
                    "selected": True,
                    "micro_sfx_enabled": True,
                    "color_polish_enabled": True,
                    "progress_bar_enabled": True,
                    "seamless_loop_enabled": True,
                    "export_quality": "4k30",
                },
            )
            assert patch_res.status_code == 200
            assert (
                client.patch(
                    f"/api/jobs/{job_id}/clips/{c2_id}",
                    json={"selected": True, "export_quality": "1080p60"},
                ).status_code
                == 200
            )

            manager = app.state.job_manager
            events: list[dict[str, object]] = []
            events_lock = threading.Lock()
            orig_publish = manager._publish

            def capturing_publish(jid: str, event: str, data: dict[str, object]) -> None:
                with events_lock:
                    events.append({"event": event, "data": dict(data)})
                orig_publish(jid, event, data)

            with patch.object(manager, "_publish", side_effect=capturing_publish):
                render_res = client.post(
                    f"/api/jobs/{job_id}/render",
                    json={"clip_ids": [c1_id, c2_id]},
                )
                assert render_res.status_code == 202

                for _ in range(150):
                    state = client.get(f"/api/jobs/{job_id}").json()
                    if all(c["render_status"] == "rendered" for c in state["clips"]):
                        if any(ev["event"] == "render_complete" for ev in events):
                            break
                    time.sleep(0.02)
                else:
                    raise AssertionError("Parallel render batch did not complete")

            assert max_observed == 2
            event_names = {ev["event"] for ev in events}
            assert {"clip_render_progress", "clip_rendered", "render_complete"}.issubset(
                event_names
            )
            assert any(
                ev["event"] == "clip_render_progress"
                and "active_parallel_renders" in ev["data"]
                and ev["data"]["max_parallel_jobs"] == 2
                for ev in events
            )

            assert captured_kwargs[c1_id]["micro_sfx_enabled"] is True
            assert captured_kwargs[c1_id]["color_polish_enabled"] is True
            assert captured_kwargs[c1_id]["progress_bar_enabled"] is True
            assert captured_kwargs[c1_id]["seamless_loop_enabled"] is True
            assert captured_kwargs[c1_id]["export_quality"] == "4k30"
            assert captured_kwargs[c2_id]["export_quality"] == "1080p60"

            persisted = json.loads(
                (manager.jobs_dir / f"{job_id}.json").read_text(encoding="utf-8")
            )
            assert persisted["status"] == "ready"
            persisted_clips = {c["clip_id"]: c for c in persisted["clips"]}
            assert persisted_clips[c1_id]["render_status"] == "rendered"
            assert persisted_clips[c2_id]["render_status"] == "rendered"

            # Verify partial failure emits clip_render_failed while allowing sibling to render
            fail_events: list[dict[str, object]] = []
            orig_pub = app.state.job_manager._publish

            def cap_fail(jid: str, ev: str, d: dict[str, object]) -> None:
                with events_lock:
                    fail_events.append({"event": ev, "data": dict(d)})
                orig_pub(jid, ev, d)

            (cfg.resolve_path(cfg.paths.final) / f"{c1_id}_retry.mp4").write_bytes(b"ok" * 32)
            with (
                patch.object(
                    pipeline_mod,
                    "render_selected",
                    side_effect=lambda ar, clip_ids=None, **kw: (
                        (_ for _ in ()).throw(RuntimeError("boom"))
                        if clip_ids and clip_ids[0] == c2_id
                        else [
                            RenderResult(
                                job_id=ar.job_id,
                                clip_id=clip_ids[0],
                                output_path=str(
                                    cfg.resolve_path(cfg.paths.final) / f"{clip_ids[0]}_retry.mp4"
                                ),
                                duration_sec=3.2,
                                encoder_used="h264_nvenc",
                                file_size_bytes=64,
                            )
                        ]
                    ),
                ),
                patch.object(app.state.job_manager, "_publish", side_effect=cap_fail),
            ):
                fail_resp = client.post(
                    f"/api/jobs/{job_id}/render",
                    json={"clip_ids": [c1_id, c2_id]},
                )
                assert fail_resp.status_code == 202
                for _ in range(150):
                    if any(e["event"] == "render_complete" for e in fail_events):
                        break
                    time.sleep(0.02)
                else:
                    raise AssertionError("Render batch with failure did not finish")

            assert any(
                e["event"] == "clip_render_failed" and e["data"]["clip_id"] == c2_id
                for e in fail_events
            )
    finally:
        app.state.job_manager.shutdown()


def test_v23_analyze_params_validation_and_auto_preselect(tmp_path: Path) -> None:
    import time
    from unittest.mock import patch

    import src.pipeline as pipeline_mod
    from src.web.server import create_app

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    sample = _sample_analyze_result(tmp_path, job_id="job-v23-analyze")
    c0 = sample.candidates[1]
    three_clips = [
        c0.model_copy(
            update={
                "clip_id": f"clip-0{i + 1}",
                "virality_score": 95.0 - i * 5.0,
            }
        )
        for i in range(3)
    ]
    sample_600 = sample.model_copy(
        update={
            "duration_sec": 600.0,
            "candidates": three_clips,
        }
    )

    recorded_analyze_calls: list[dict[str, object]] = []

    def fake_analyze(*args, **kwargs):
        recorded_analyze_calls.append({"args": args, "kwargs": dict(kwargs)})
        return sample_600

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    try:
        with (
            TestClient(app) as client,
            patch.object(pipeline_mod, "analyze", side_effect=fake_analyze),
        ):
            bad_max = client.post("/api/analyze", json={"source": "in.mp4", "max_clips": 0})
            assert bad_max.status_code == 400
            bad_window = client.post(
                "/api/analyze",
                json={"source": "in.mp4", "analyze_start_sec": 120.0, "analyze_end_sec": 60.0},
            )
            assert bad_window.status_code == 400
            bad_neg = client.post(
                "/api/analyze",
                json={"source": "in.mp4", "analyze_start_sec": -5.0},
            )
            assert bad_neg.status_code == 400

            ok_json = client.post(
                "/api/analyze",
                json={
                    "source": str(tmp_path / "in.mp4"),
                    "max_clips": 5,
                    "analyze_start_sec": 15.0,
                    "analyze_end_sec": 615.0,
                    "custom_vocabulary": ["Zelara", "NVENC", "FFmpeg"],
                },
            )
            assert ok_json.status_code == 202
            job_id = ok_json.json()["job_id"]
            for _ in range(100):
                job_data = client.get(f"/api/jobs/{job_id}").json()
                if job_data["status"] == "ready":
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("Analyze job did not finish")

            assert job_data["max_clips"] == 5
            assert job_data["analyze_start_sec"] == 15.0
            assert job_data["analyze_end_sec"] == 615.0
            assert job_data["custom_vocabulary"] == ["Zelara", "NVENC", "FFmpeg"]
            selected_ids = [c["clip_id"] for c in job_data["clips"] if c["selected"]]
            assert selected_ids == ["clip-01", "clip-02"]

            assert recorded_analyze_calls[-1]["kwargs"]["max_clips"] == 5
            assert recorded_analyze_calls[-1]["kwargs"]["analyze_start_sec"] == 15.0
            assert recorded_analyze_calls[-1]["kwargs"]["analyze_end_sec"] == 615.0
            assert list(recorded_analyze_calls[-1]["kwargs"]["custom_vocabulary"]) == [
                "Zelara",
                "NVENC",
                "FFmpeg",
            ]

            bad_form = client.post(
                "/api/analyze",
                data={"analyze_start_sec": "100", "analyze_end_sec": "50"},
                files={"file": ("clip.mp4", b"fake-mp4", "video/mp4")},
            )
            assert bad_form.status_code == 400

            ok_form = client.post(
                "/api/analyze",
                data={
                    "max_clips": "10",
                    "analyze_start_sec": "5.5",
                    "analyze_end_sec": "125.5",
                    "custom_vocabulary": "CUDA, MediaPipe",
                },
                files={"file": ("clip.mp4", b"fake-mp4", "video/mp4")},
            )
            assert ok_form.status_code == 202
            form_job_id = ok_form.json()["job_id"]
            for _ in range(100):
                form_job = client.get(f"/api/jobs/{form_job_id}").json()
                if form_job["status"] == "ready":
                    break
                time.sleep(0.02)
            assert form_job["max_clips"] == 10
            assert form_job["custom_vocabulary"] == ["CUDA", "MediaPipe"]
    finally:
        app.state.job_manager.shutdown()


def test_v23_patch_finishing_dirty_hook_variants_and_export_zip(tmp_path: Path) -> None:
    import sys
    import zipfile
    from types import SimpleNamespace
    from unittest.mock import patch

    from src.web.jobs import ClipRenderResultInfo, ClipUIState, JobManager, JobRecord
    from src.web.server import create_app

    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
    sample = _sample_analyze_result(tmp_path, job_id="job-v23-studio")

    out_dir = cfg.resolve_path(cfg.paths.final) / sample.job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_1 = out_dir / "clip-01.mp4"
    mp4_2 = out_dir / "clip-02.mp4"
    cover_1 = out_dir / "clip-01.cover.jpg"
    mp4_1.write_bytes(b"mp4-bytes-one")
    mp4_2.write_bytes(b"mp4-bytes-two")
    cover_1.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")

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
    )
    jobs_dir = cfg.resolve_path(cfg.paths.logs) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / f"{sample.job_id}.json").write_text(
        json.dumps(rec.to_disk_dict()), encoding="utf-8"
    )

    app = create_app(cfg, static_dir=tmp_path / "static", presets_dir=presets_dir)
    try:
        manager = app.state.job_manager
        c1_id = "clip-01"
        c2_id = "clip-02"

        with TestClient(app) as client:
            assert client.get(f"/api/jobs/{sample.job_id}/export-zip").status_code == 409
            assert client.get("/api/jobs/nonexistent-job/export-zip").status_code == 404

            with manager._lock:
                cur = manager.get_job(sample.job_id)
                updated_states = dict(cur.clip_states)
                updated_states[c1_id] = ClipUIState(
                    selected=True,
                    render_status="rendered",
                    render_progress=100,
                    cover_image_path=str(cover_1),
                    render_result=ClipRenderResultInfo(
                        output_path=str(mp4_1),
                        duration_sec=3.2,
                        encoder_used="h264_nvenc",
                        file_size_bytes=len(b"mp4-bytes-one"),
                        video_url=f"/api/jobs/{sample.job_id}/clips/{c1_id}/video",
                        cover_image_path=str(cover_1),
                    ),
                )
                updated_states[c2_id] = ClipUIState(
                    selected=True,
                    render_status="rendered",
                    render_progress=100,
                    render_result=ClipRenderResultInfo(
                        output_path=str(mp4_2),
                        duration_sec=1.8,
                        encoder_used="h264_nvenc",
                        file_size_bytes=len(b"mp4-bytes-two"),
                        video_url=f"/api/jobs/{sample.job_id}/clips/{c2_id}/video",
                    ),
                )
                new_rec = cur.model_copy(update={"clip_states": updated_states})
                manager._jobs[sample.job_id] = new_rec
                manager._persist_job(new_rec)

            fake_variants = [
                {
                    "style": "Contrarian",
                    "hook_banner": "STOP DOING THIS",
                    "title": "Why Old Hooks Fail",
                },
                {
                    "style": "Curiosity Gap",
                    "hook_banner": "THE HIDDEN LEVER",
                    "title": "The Hidden Edit Trick",
                },
                {
                    "style": "Outcome-First",
                    "hook_banner": "3X RETENTION NOW",
                    "title": "How We Tripled Views",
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
                hv_res = client.post(f"/api/jobs/{sample.job_id}/clips/{c1_id}/hook-variants")
            assert hv_res.status_code == 200
            hv_payload = hv_res.json()
            assert hv_payload["variants"] == fake_variants
            assert hv_payload["hook_variants"] == fake_variants
            assert hv_payload["clip"]["needs_rerender"] is False
            assert hv_payload["clip"]["hook_variants"] == fake_variants

            bad_q = client.patch(
                f"/api/jobs/{sample.job_id}/clips/{c1_id}",
                json={"export_quality": "8k60"},
            )
            assert bad_q.status_code in (400, 422)

            patch_v23 = client.patch(
                f"/api/jobs/{sample.job_id}/clips/{c1_id}",
                json={
                    "micro_sfx_enabled": True,
                    "color_polish_enabled": True,
                    "progress_bar_enabled": True,
                    "seamless_loop_enabled": True,
                    "export_quality": "4k30",
                },
            )
            assert patch_v23.status_code == 200
            patched_clip = patch_v23.json()
            assert patched_clip["micro_sfx_enabled"] is True
            assert patched_clip["color_polish_enabled"] is True
            assert patched_clip["progress_bar_enabled"] is True
            assert patched_clip["seamless_loop_enabled"] is True
            assert patched_clip["export_quality"] == "4k30"
            assert patched_clip["needs_rerender"] is True
            assert patched_clip["dirty"] is True

            zip_res = client.get(f"/api/jobs/{sample.job_id}/export-zip")
            assert zip_res.status_code == 200
            assert "application/zip" in zip_res.headers["content-type"]
            zip_file_tmp = tmp_path / "downloaded.zip"
            zip_file_tmp.write_bytes(zip_res.content)
            with zipfile.ZipFile(zip_file_tmp, "r") as zf:
                assert zf.testzip() is None
                names = set(zf.namelist())
                assert {
                    "Top_Viral_Clip_clip-01.mp4",
                    "Top_Viral_Clip_clip-01.srt",
                    "Top_Viral_Clip_clip-01.cover.jpg",
                    "Second_Clip_clip-02.mp4",
                    "Second_Clip_clip-02.srt",
                }.issubset(names)
                assert zf.read("Top_Viral_Clip_clip-01.mp4") == b"mp4-bytes-one"
    finally:
        app.state.job_manager.shutdown()

    reloaded = JobManager(cfg, presets_dir=presets_dir)
    try:
        public_dict = reloaded.get_job(sample.job_id).to_public_dict()
        reloaded_clips = {c["clip_id"]: c for c in public_dict["clips"]}
        loaded_clip = reloaded_clips["clip-01"]
        assert loaded_clip["micro_sfx_enabled"] is True
        assert loaded_clip["color_polish_enabled"] is True
        assert loaded_clip["progress_bar_enabled"] is True
        assert loaded_clip["seamless_loop_enabled"] is True
        assert loaded_clip["export_quality"] == "4k30"
        assert loaded_clip["hook_variants"] == fake_variants
    finally:
        reloaded.shutdown()


def test_studio_ui_v23_obsidian_and_anti_slop_guardrails() -> None:
    import re

    from src.config import PROJECT_ROOT

    static_dir = PROJECT_ROOT / "src" / "web" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    js = (static_dir / "app.js").read_text(encoding="utf-8")
    bundle = "\n".join((html, css, js))
    lowered = bundle.lower()

    for required_id in (
        "parallelRenderBadge",
        "parallelRenderLabel",
        "downloadAllZipBtn",
        "intakeAdvancedDetails",
        "maxClipsGroup",
        "analyzeStartInput",
        "analyzeEndInput",
        "customVocabularyInput",
        "exportQualityGroup",
        "toggleMicroSfx",
        "toggleColorPolish",
        "toggleProgressBar",
        "toggleSeamlessLoop",
        "generateHooksBtn",
        "hookVariantsGrid",
    ):
        assert required_id in html, f"Missing Studio UI v2.3 ID: {required_id}"

    for js_token in (
        "/export-zip",
        "/hook-variants",
        "clip_render_progress",
        "clip_rendered",
        "clip_render_failed",
        "micro_sfx_enabled",
        "color_polish_enabled",
        "progress_bar_enabled",
        "seamless_loop_enabled",
        "export_quality",
    ):
        assert js_token in js, f"Missing Studio UI v2.3 JS integration: {js_token}"

    assert "backdrop-filter" not in lowered
    assert "cdn.tailwindcss" not in lowered
    assert re.search(r"<video\b[^>]*\bcontrols\b", bundle, re.IGNORECASE) is None
    assert re.search(r"indigo|violet|purple|fuchsia", bundle, re.IGNORECASE) is None
    for hex_token in ("#060607", "#09090b", "#111113", "#18181b"):
        assert hex_token in css.lower()


def _wait_for_job_terminal(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in {"ready", "failed"}:
            return payload
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal status within {timeout}s")


def test_v24_voiceless_job_persistence_and_analyze_with_audio_file(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(cfg, presets_dir=presets_dir)
    captured_calls: list[dict[str, Any]] = []

    def fake_analyze(
        source: str,
        *,
        imported_audio_path: str | None = None,
        custom_audio_mode: str = "replace",
        custom_audio_volume: float = 1.0,
        multimodal_mode: str | None = None,
        **_: Any,
    ) -> AnalyzeResult:
        captured_calls.append(
            {
                "source": source,
                "imported_audio_path": imported_audio_path,
                "custom_audio_mode": custom_audio_mode,
                "custom_audio_volume": custom_audio_volume,
                "multimodal_mode": multimodal_mode,
            }
        )
        base = _sample_analyze_result(tmp_path, job_id="job-voiceless-v24")
        visual_clip = base.candidates[1].model_copy(
            update={
                "clip_id": "clip-vis-01",
                "start": 2.0,
                "end": 5.5,
                "start_word_idx": None,
                "end_word_idx": None,
                "words": [],
                "transcript_text": "",
                "curation_mode": "multimodal_vision",
                "custom_audio_path": imported_audio_path,
                "custom_audio_name": (
                    Path(imported_audio_path).name if imported_audio_path else None
                ),
                "custom_audio_mode": custom_audio_mode,
                "custom_audio_volume": custom_audio_volume,
                "custom_audio_duration_sec": 3.1,
            }
        )
        return base.model_copy(
            update={
                "source_path": source,
                "has_voice": False,
                "curation_mode": "multimodal_vision",
                "imported_audio_path": imported_audio_path,
                "imported_audio_duration_sec": 3.1,
                "transcript": Transcript(text="", language="en", words=[]),
                "candidates": [visual_clip],
            }
        )

    try:
        with TestClient(app) as client:
            bad_ext = client.post(
                "/api/analyze",
                files={
                    "file": ("silent_reel.mp4", b"fake-silent-mp4", "video/mp4"),
                    "audio_file": ("virus.exe", b"bad-bytes", "application/octet-stream"),
                },
            )
            assert bad_ext.status_code == 400

            with patch.object(pipeline_mod, "analyze", side_effect=fake_analyze):
                resp = client.post(
                    "/api/analyze",
                    data={
                        "custom_audio_mode": "mix",
                        "custom_audio_volume": "0.75",
                        "multimodal_mode": "always",
                    },
                    files={
                        "file": ("silent_reel.mp4", b"fake-silent-mp4", "video/mp4"),
                        "audio_file": ("narration.mp3", b"ID3-fake-mp3", "audio/mpeg"),
                    },
                )
                assert resp.status_code == 202
                job_id = resp.json()["job_id"]
                done_job = _wait_for_job_terminal(client, job_id)

            assert done_job["status"] == "ready"
            assert done_job["has_voice"] is False
            assert done_job["curation_mode"] == "multimodal_vision"
            assert done_job["imported_audio_duration_sec"] == pytest.approx(3.1)
            assert Path(done_job["imported_audio_path"]).is_file()
            assert len(captured_calls) == 1
            assert Path(captured_calls[0]["imported_audio_path"]).name == "narration.mp3"
            assert captured_calls[0]["custom_audio_mode"] == "mix"
            assert captured_calls[0]["custom_audio_volume"] == pytest.approx(0.75)
            assert captured_calls[0]["multimodal_mode"] == "always"

            clip_data = done_job["clips"][0]
            assert clip_data["curation_mode"] == "multimodal_vision"
            assert clip_data["custom_audio_name"] == "narration.mp3"
            assert clip_data["custom_audio_mode"] == "mix"
            assert clip_data["custom_audio_volume"] == pytest.approx(0.75)
            assert clip_data["custom_audio_url"] == f"/api/jobs/{job_id}/clips/clip-vis-01/audio"
    finally:
        app.state.job_manager.shutdown()

    reloaded = JobManager(cfg, presets_dir=presets_dir)
    try:
        loaded_job = reloaded.get_job(job_id).to_public_dict()
        assert loaded_job["has_voice"] is False
        assert loaded_job["curation_mode"] == "multimodal_vision"
        assert loaded_job["imported_audio_duration_sec"] == pytest.approx(3.1)
        assert loaded_job["clips"][0]["custom_audio_mode"] == "mix"
        assert loaded_job["clips"][0]["custom_audio_volume"] == pytest.approx(0.75)
    finally:
        reloaded.shutdown()


def test_v24_clip_audio_endpoints_subtitles_dirty_and_render(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(cfg, presets_dir=presets_dir)
    sample = _sample_analyze_result(tmp_path, job_id="job-clip-audio-v24")

    rendered_mp4 = cfg.paths.final / "job-clip-audio-v24_clip-01.mp4"
    rendered_mp4.parent.mkdir(parents=True, exist_ok=True)
    rendered_mp4.write_bytes(b"rendered-mp4-data")

    manager = app.state.job_manager
    with patch.object(pipeline_mod, "analyze", return_value=sample):
        record = manager.create_analyze_job(job_id=sample.job_id, source=sample.source_path)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if manager.get_job(record.job_id).status == "ready":
                break
            time.sleep(0.02)
    assert manager.get_job(record.job_id).status == "ready"

    with manager._lock:
        rec = manager.get_job(sample.job_id)
        st = rec.clip_states["clip-01"].model_copy(
            update={
                "render_status": "rendered",
                "needs_rerender": False,
                "render_result": ClipRenderResultInfo(
                    clip_id="clip-01",
                    output_path=str(rendered_mp4),
                    duration_sec=3.2,
                    encoder_used="libx264",
                    file_size_bytes=rendered_mp4.stat().st_size,
                ),
            }
        )
        new_states = dict(rec.clip_states)
        new_states["clip-01"] = st
        updated_rec = rec.model_copy(update={"clip_states": new_states})
        manager._jobs[sample.job_id] = updated_rec
        manager._persist_job(updated_rec)

    imported_tx = Transcript(
        text="Custom voice hook wins.",
        language="en",
        words=[
            WordToken(word="Custom", start=0.05, end=0.45, probability=0.98),
            WordToken(word="voice", start=0.5, end=0.9, probability=0.97),
            WordToken(word="hook", start=0.95, end=1.35, probability=0.96),
            WordToken(word="wins.", start=1.4, end=1.9, probability=0.99),
        ],
    )
    render_capture: dict[str, Any] = {}

    def fake_render_selected(
        analyze_res: AnalyzeResult,
        clip_ids: list[str] | None = None,
        *,
        custom_audio_path: str | None = None,
        custom_audio_mode: str = "replace",
        custom_audio_volume: float = 1.0,
        **_: Any,
    ) -> list[RenderResult]:
        render_capture["analyze_res"] = analyze_res
        render_capture["custom_audio_path"] = custom_audio_path
        render_capture["custom_audio_mode"] = custom_audio_mode
        render_capture["custom_audio_volume"] = custom_audio_volume
        cid = clip_ids[0] if clip_ids else "clip-01"
        return [
            RenderResult(
                job_id=analyze_res.job_id,
                clip_id=cid,
                output_path=str(rendered_mp4),
                duration_sec=3.2,
                encoder_used="libx264",
                file_size_bytes=rendered_mp4.stat().st_size,
            )
        ]

    try:
        with TestClient(app) as client:
            missing_audio = client.get(f"/api/jobs/{sample.job_id}/clips/clip-01/audio")
            assert missing_audio.status_code == 404

            with patch(
                "src.transcribe.transcribe_imported_audio",
                return_value=(imported_tx, 2.9),
            ):
                attach_resp = client.post(
                    f"/api/jobs/{sample.job_id}/clips/clip-01/audio",
                    data={"audio_mode": "replace", "audio_volume": "1.2"},
                    files={"file": ("voiceover.mp3", b"ID3-custom-mp3-bytes", "audio/mpeg")},
                )
            assert attach_resp.status_code == 200
            attached_payload = attach_resp.json()
            clip_after = attached_payload["clip"]
            assert clip_after["custom_audio_name"] == "voiceover.mp3"
            assert clip_after["custom_audio_mode"] == "replace"
            assert clip_after["custom_audio_volume"] == pytest.approx(1.2)
            assert clip_after["custom_audio_duration_sec"] == pytest.approx(2.9)
            expected_audio_url = f"/api/jobs/{sample.job_id}/clips/clip-01/audio"
            assert clip_after["custom_audio_url"] == expected_audio_url
            assert clip_after["needs_rerender"] is True
            assert clip_after["silence_gaps"] == []
            assert [w["word"] for w in clip_after["words"]] == [
                "Custom",
                "voice",
                "hook",
                "wins.",
            ]

            stream_resp = client.get(f"/api/jobs/{sample.job_id}/clips/clip-01/audio")
            assert stream_resp.status_code == 200
            assert stream_resp.content == b"ID3-custom-mp3-bytes"
            assert stream_resp.headers["content-type"].startswith("audio/mpeg")

            srt_resp = client.get(
                f"/api/jobs/{sample.job_id}/clips/clip-01/subtitles?format=srt"
            )
            assert srt_resp.status_code == 200
            assert "Custom" in srt_resp.text
            assert "wins." in srt_resp.text

            edit_word_resp = client.patch(
                f"/api/jobs/{sample.job_id}/clips/clip-01",
                json={"word_index": 1, "word_text": "narration"},
            )
            assert edit_word_resp.status_code == 200
            assert edit_word_resp.json()["words"][1]["word"] == "narration"
            # Base job transcript remains intact when editing attached audio words.
            job_tx_words = client.get(f"/api/jobs/{sample.job_id}").json()["transcript"]["words"]
            assert [w["word"] for w in job_tx_words[:5]] == [
                "AI",
                "changes",
                "everything",
                "right",
                "now.",
            ]

            with manager._lock:
                cur = manager.get_job(sample.job_id)
                cleared_states = dict(cur.clip_states)
                cleared_states["clip-01"] = cleared_states["clip-01"].model_copy(
                    update={"needs_rerender": False}
                )
                cleared_rec = cur.model_copy(update={"clip_states": cleared_states})
                manager._jobs[sample.job_id] = cleared_rec
                manager._persist_job(cleared_rec)

            patch_audio_resp = client.patch(
                f"/api/jobs/{sample.job_id}/clips/clip-01",
                json={"custom_audio_mode": "mix", "custom_audio_volume": 0.6},
            )
            assert patch_audio_resp.status_code == 200
            patched_clip = patch_audio_resp.json()
            assert patched_clip["custom_audio_mode"] == "mix"
            assert patched_clip["custom_audio_volume"] == pytest.approx(0.6)
            assert patched_clip["needs_rerender"] is True

            with patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected):
                trig = client.post(
                    f"/api/jobs/{sample.job_id}/render",
                    json={"clip_ids": ["clip-01"]},
                )
                assert trig.status_code == 202
                r_deadline = time.monotonic() + 5.0
                while time.monotonic() < r_deadline:
                    c_state = next(
                        c
                        for c in client.get(f"/api/jobs/{sample.job_id}").json()["clips"]
                        if c["clip_id"] == "clip-01"
                    )
                    if c_state["render_status"] == "rendered":
                        break
                    time.sleep(0.02)

            assert Path(render_capture["custom_audio_path"]).name == "voiceover.mp3"
            assert render_capture["custom_audio_mode"] == "mix"
            assert render_capture["custom_audio_volume"] == pytest.approx(0.6)
            rendered_cand = next(
                c
                for c in render_capture["analyze_res"].candidates
                if c.clip_id == "clip-01"
            )
            assert rendered_cand.custom_audio_mode == "mix"
            assert rendered_cand.custom_audio_volume == pytest.approx(0.6)
            assert len(rendered_cand.keep_intervals) == 1

            del_resp = client.delete(f"/api/jobs/{sample.job_id}/clips/clip-01/audio")
            assert del_resp.status_code == 200
            restored_clip = del_resp.json()["clip"]
            assert restored_clip["custom_audio_path"] is None
            assert restored_clip["custom_audio_url"] is None
            assert [w["word"] for w in restored_clip["words"]] == [
                "AI",
                "changes",
                "everything",
                "right",
                "now.",
            ]
            assert (
                client.get(f"/api/jobs/{sample.job_id}/clips/clip-01/audio").status_code
                == 404
            )
    finally:
        manager.shutdown()


def test_studio_ui_v24_obsidian_and_anti_slop_guardrails() -> None:
    import re

    from src.config import PROJECT_ROOT

    static_dir = PROJECT_ROOT / "src" / "web" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    js = (static_dir / "app.js").read_text(encoding="utf-8")
    bundle = "\n".join((html, css, js))
    lowered = bundle.lower()

    for required_id in (
        "analyzeAudioInput",
        "analyzeAudioPickBtn",
        "inspectorSourceTag",
        "importClipAudioBtn",
        "removeClipAudioBtn",
        "clipAudioFileInput",
        "customAudioModeGroup",
        "customAudioVolume",
        "livePreviewAudio",
    ):
        assert required_id in html, f"Missing Studio UI v2.4 ID: {required_id}"

    for js_token in (
        "Transcribing audio...",
        "custom_audio_url",
        "custom_audio_mode",
        "custom_audio_volume",
        "livePreviewAudio",
        "Visual AI",
    ):
        assert js_token in js, f"Missing Studio UI v2.4 JS integration: {js_token}"

    assert "backdrop-filter" not in lowered
    assert "cdn.tailwindcss" not in lowered
    assert re.search(r"<video\b[^>]*\bcontrols\b", bundle, re.IGNORECASE) is None
    assert re.search(r"<audio\b[^>]*\bcontrols\b", bundle, re.IGNORECASE) is None
    assert re.search(r"indigo|violet|purple|fuchsia", bundle, re.IGNORECASE) is None
    for hex_token in ("#060607", "#09090b", "#111113", "#18181b"):
        assert hex_token in css.lower()




# ---------------------------------------------------------------------------
# P11: Bounded Memory, Storage/Collections Lifecycle & Declarative UI Schema
# ---------------------------------------------------------------------------


def _make_storage_settings(
    tmp_path: Path,
    *,
    pixabay_api_key: str = "test-pixabay-key",
    gemini_api_key: str = "",
) -> AppSettings:
    from src.config import BRollConfig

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
        fonts=tmp_path / "assets" / "fonts",
    )
    return AppSettings(
        groq_api_key="test-groq-key",
        pixabay_api_key=pixabay_api_key,
        gemini_api_key=gemini_api_key,
        paths=paths,
        broll=BRollConfig(cache_dir=tmp_path / "downloads" / "broll"),
    )


def test_analyze_multipart_streams_in_1mb_chunks(tmp_path: Path) -> None:
    """Verify POST /api/analyze streams uploaded video in 1 MB chunks instead of full read()."""
    from src.web import server as server_mod

    read_sizes: list[int] = []

    class _ChunkedUpload:
        def __init__(self, filename: str, total_bytes: int) -> None:
            self.filename = filename
            self._remaining = total_bytes

        async def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            assert size == 1024 * 1024, f"Expected 1 MB chunk read, got {size}"
            if self._remaining <= 0:
                return b""
            take = min(size, self._remaining)
            self._remaining -= take
            return b"x" * take

    fake_upload = _ChunkedUpload("big.mp4", 2 * 1024 * 1024 + 123)
    target_dir = tmp_path / "raw" / "uploads"

    dest = asyncio.run(
        server_mod._stream_upload_to_target(
            fake_upload,
            target_dir=target_dir,
            safe_name="big.mp4",
            media_label="media",
        )
    )
    assert dest.is_file()
    assert dest.stat().st_size == 2 * 1024 * 1024 + 123
    assert len(read_sizes) == 4  # 1MB + 1MB + 123B + EOF
    assert all(s == 1024 * 1024 for s in read_sizes)


def test_job_manager_lru_cache_eviction_and_lazy_reload(tmp_path: Path) -> None:
    """JobManager caps RAM cache to 10 jobs and lazily reloads evicted jobs from disk."""
    settings = _make_storage_settings(tmp_path)
    manager = JobManager(settings)
    try:
        for i in range(12):
            rec = _sample_analyze_result(tmp_path, job_id=f"job-{i:02d}")
            from src.web.jobs import JobRecord

            jr = JobRecord(
                job_id=rec.job_id,
                status="ready",
                stage="ready",
                progress=100,
                title=f"Job {i:02d}",
                transcript=rec.transcript,
                candidates=rec.candidates,
            )
            manager._cache_put(jr.job_id, jr)
            manager._persist_job(jr)

        assert manager.ram_cache_count == 10
        assert "job-00" not in manager._jobs
        assert "job-01" not in manager._jobs
        assert "job-11" in manager._jobs

        # list_jobs() must NOT evict MRU entries or blow past cap
        summaries = manager.list_jobs()
        assert len(summaries) == 12
        assert manager.ram_cache_count == 10

        # Accessing evicted job-00 lazily reloads it from disk and evicts job-02
        reloaded = manager.get_job("job-00")
        assert reloaded.job_id == "job-00"
        assert reloaded.title == "Job 00"
        assert manager.ram_cache_count == 10
        assert "job-00" in manager._jobs
        assert "job-02" not in manager._jobs
    finally:
        manager.shutdown()


def test_collection_slug_traversal_rejected(tmp_path: Path) -> None:
    """Reject ../ traversal and invalid characters on collection slug endpoints."""
    settings = _make_storage_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        for bad_slug in ("../escape", "a/b", "a\\b", "has space", "..", ""):
            resp = client.post("/api/collections", json={"slug": bad_slug})
            assert resp.status_code == 400, f"Expected 400 for {bad_slug!r}, got {resp.status_code}"

        # Encoded traversal on DELETE
        resp = client.delete("/api/collections/bad.slug")
        assert resp.status_code == 400

        # Invalid collection on POST /api/analyze
        resp = client.post(
            "/api/analyze",
            json={"source_path": str(tmp_path / "x.mp4"), "collection": "../evil"},
        )
        assert resp.status_code == 400


def test_storage_clear_raw_preserves_collections_and_calls_mediapipe_clear(
    tmp_path: Path,
) -> None:
    """clear-raw wipes raw/* and clears MediaPipe cache while preserving collections & library."""
    settings = _make_storage_settings(tmp_path)
    raw_file = settings.resolve_path(settings.paths.raw) / "section_cache" / "cached.mp4"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_bytes(b"r" * 4096)

    col_file = settings.resolve_path(settings.paths.output) / "collections" / "podcast" / "c.mp4"
    col_file.parent.mkdir(parents=True, exist_ok=True)
    col_file.write_bytes(b"c" * 2048)

    lib_file = settings.resolve_path(settings.paths.music) / "track.mp3"
    lib_file.parent.mkdir(parents=True, exist_ok=True)
    lib_file.write_bytes(b"m" * 1024)

    app = create_app(settings)
    with (
        patch("src.web.storage.call_clear_mediapipe_cache", return_value=True) as mock_mp_clear,
        TestClient(app) as client,
    ):
        before = client.get("/api/storage").json()
        assert before["raw_bytes"] == 4096
        assert before["collections_total_bytes"] == 2048
        assert before["ram_cache_limit"] == 10
        assert "protected_library_notice" in before

        cleared = client.post("/api/storage/clear-raw")
        assert cleared.status_code == 200
        body = cleared.json()
        assert body["cleared"] == "raw"
        assert body["freed_bytes"] == 4096
        assert body["mediapipe_cache_cleared"] is True
        mock_mp_clear.assert_called_once()

        assert not raw_file.exists()
        assert col_file.is_file()
        assert lib_file.is_file()


def test_storage_purge_all_never_touches_protected_library(tmp_path: Path) -> None:
    """purge-all wipes raw/, collections/, logs/ and NEVER touches protected user library."""
    settings = _make_storage_settings(tmp_path)
    # Ephemeral + output targets that SHOULD be wiped
    raw_f = settings.resolve_path(settings.paths.raw) / "temp.mp4"
    col_f = settings.resolve_path(settings.paths.output) / "collections" / "series" / "clip.mp4"
    log_f = settings.resolve_path(settings.paths.logs) / "jobs" / "job-1.json"
    for f in (raw_f, col_f, log_f):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 512)

    # Protected user library files that MUST survive
    protected_files = [
        tmp_path / "presets" / "custom.json",
        settings.resolve_path(settings.paths.music) / "song.mp3",
        settings.resolve_path(settings.paths.backgrounds) / "bg.mp4",
        settings.resolve_path(settings.paths.library) / "asset.png",
        tmp_path / ".env",
        settings.resolve_path(settings.paths.credentials) / "client_secret.json",
    ]
    for pf in protected_files:
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text("KEEP", encoding="utf-8")

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/api/storage/purge-all")
        assert resp.status_code == 200
        body = resp.json()
        assert body["cleared"] == "all"
        assert body["protected_library_untouched"] is True

    assert not raw_f.exists()
    assert not col_f.exists()
    assert not log_f.exists()
    for pf in protected_files:
        assert pf.is_file(), f"Protected file was deleted: {pf}"


def test_storage_downloads_breakdown_orphan_sweep_and_purge(tmp_path: Path) -> None:
    """GET /api/storage separates downloads/<job> vs broll/; clear-raw sweeps orphans only."""
    settings = _make_storage_settings(tmp_path)
    downloads_dir = settings.resolve_path(settings.paths.downloads)
    active_job_file = downloads_dir / "job-active1" / "src.mp4"
    orphan_job_file = downloads_dir / "job-orphan1" / "stale.mp4"
    custom_orphan_file = downloads_dir / "custom-cli-id" / "cli.mp4"
    broll_file = downloads_dir / "broll" / "stock.mp4"
    active_log = settings.resolve_path(settings.paths.logs) / "jobs" / "job-active1.json"
    for f, n in (
        (active_job_file, 1000),
        (orphan_job_file, 2000),
        (custom_orphan_file, 400),
        (broll_file, 500),
    ):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"d" * n)
    active_log.parent.mkdir(parents=True, exist_ok=True)
    active_log.write_text("{}", encoding="utf-8")

    app = create_app(settings)
    with TestClient(app) as client:
        stats = client.get("/api/storage").json()
        assert stats["downloads_jobs_bytes"] == 3400
        assert stats["downloads_jobs_dir_count"] == 3
        assert stats["downloads_broll_bytes"] == 500
        assert stats["logs_bytes"] == 2
        assert stats["total_bytes"] == 3902

        # clear-raw sweeps orphaned job dirs (including non-"job-" CLI dirs), keeps active & broll/
        cr = client.post("/api/storage/clear-raw")
        assert cr.status_code == 200
        cr_body = cr.json()
        assert cr_body["orphan_job_dirs_deleted"] == 2
        assert cr_body["orphan_jobs_freed_bytes"] == 2400
        assert cr_body["orphan_sweep_skipped"] is False
        assert not orphan_job_file.exists()
        assert not orphan_job_file.parent.exists()
        assert not custom_orphan_file.exists()
        assert not custom_orphan_file.parent.exists()
        assert active_job_file.is_file()
        assert broll_file.is_file()

        # purge-all wipes remaining downloads/<job> while preserving downloads/broll/
        pa = client.post("/api/storage/purge-all")
        assert pa.status_code == 200
        pa_body = pa.json()
        assert pa_body["downloads_jobs_deleted"] == 1
        assert not active_job_file.exists()
        assert not active_job_file.parent.exists()
        assert broll_file.is_file()


def test_storage_clear_raw_protects_pending_upload_ram_job_and_fails_safe(
    tmp_path: Path,
) -> None:
    """clear-raw preserves pending uploads & RAM-only jobs and skips sweep if manager errors."""
    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    downloads_dir = settings.resolve_path(settings.paths.downloads)
    pending_file = downloads_dir / "job-uploading1" / "part.mp4"
    ram_only_file = downloads_dir / "job-ramonly1" / "src.mp4"
    orphan_file = downloads_dir / "job-orphan2" / "old.mp4"
    for f in (pending_file, ram_only_file, orphan_file):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"u" * 128)

    app = create_app(settings)
    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        manager.register_pending_upload("job-uploading1")
        rec = _sample_analyze_result(tmp_path, job_id="job-ramonly1")
        manager._cache_put(
            "job-ramonly1",
            JobRecord(
                job_id="job-ramonly1",
                status="queued",
                stage="ingest",
                progress=5,
                transcript=rec.transcript,
                candidates=[],
            ),
        )

        # Fail-safe: error querying job manager skips orphan sweep completely
        with patch.object(
            manager, "known_in_memory_job_ids", side_effect=RuntimeError("boom")
        ):
            skipped = client.post("/api/storage/clear-raw")
        assert skipped.status_code == 200
        assert skipped.json()["orphan_sweep_skipped"] is True
        assert skipped.json()["orphan_job_dirs_deleted"] == 0
        assert orphan_file.is_file()
        assert pending_file.is_file()
        assert ram_only_file.is_file()

        # Normal run: sweeps only job-orphan2, preserves pending upload & RAM-only job
        cr = client.post("/api/storage/clear-raw")
        assert cr.status_code == 200
        assert cr.json()["orphan_sweep_skipped"] is False
        assert cr.json()["orphan_job_dirs_deleted"] == 1
        assert not orphan_file.exists()
        assert pending_file.is_file()
        assert ram_only_file.is_file()

        manager.unregister_pending_upload("job-uploading1")


def test_analyze_failed_upload_cleans_up_download_dir(tmp_path: Path) -> None:
    """Invalid POST /api/analyze multipart upload removes downloads/<job_id>/ on error."""
    settings = _make_storage_settings(tmp_path)
    downloads_dir = settings.resolve_path(settings.paths.downloads)
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/api/analyze",
            data={"collection": "../escape"},
            files={"file": ("clip.mp4", b"fake-video-bytes", "video/mp4")},
        )
        assert resp.status_code == 400
    assert not downloads_dir.exists() or list(downloads_dir.iterdir()) == []


def test_analyze_valid_upload_cleans_dir_when_create_job_raises(tmp_path: Path) -> None:
    """When create_analyze_job rejects a parsed upload, downloads/<job_id>/ is removed."""
    from src.web.jobs import JobValidationError

    settings = _make_storage_settings(tmp_path)
    downloads_dir = settings.resolve_path(settings.paths.downloads)
    app = create_app(settings)
    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        with patch.object(
            manager, "create_analyze_job", side_effect=JobValidationError("rejected")
        ):
            resp = client.post(
                "/api/analyze",
                files={"file": ("clip.mp4", b"fake-video-bytes", "video/mp4")},
            )
        assert resp.status_code == 400
        assert manager.known_in_memory_job_ids() == set()
    assert not downloads_dir.exists() or list(downloads_dir.iterdir()) == []


def test_storage_custom_broll_cache_dir_single_source_of_truth(tmp_path: Path) -> None:
    """get_broll_dir & /api/storage track settings.broll.cache_dir and protect nested paths."""
    from src.config import BRollConfig
    from src.web.storage import get_broll_dir

    base = _make_storage_settings(tmp_path)
    nested_broll = base.resolve_path(base.paths.downloads) / "cache" / "broll"
    settings = base.model_copy(
        update={"broll": BRollConfig(cache_dir=nested_broll)}
    )
    broll_file = nested_broll / "stock.mp4"
    broll_file.parent.mkdir(parents=True, exist_ok=True)
    broll_file.write_bytes(b"b" * 777)

    assert get_broll_dir(settings) == nested_broll.resolve()
    app = create_app(settings)
    with TestClient(app) as client:
        stats = client.get("/api/storage").json()
        assert stats["downloads_broll_bytes"] == 777
        assert stats["downloads_jobs_bytes"] == 0
        assert stats["total_bytes"] == 777

        assert client.post("/api/storage/clear-raw").status_code == 200
        assert broll_file.is_file()
        assert client.post("/api/storage/purge-all").status_code == 200
        assert broll_file.is_file()


def test_storage_win_extended_prefix_confinement() -> None:
    """Path confinement helpers handle \\\\?\\ and \\\\?\\UNC\\ case-insensitively."""
    from src.web.storage import (
        StorageValidationError,
        _strip_win_extended_prefix,
        is_path_within,
        resolve_confined_path,
    )

    assert str(_strip_win_extended_prefix(Path(r"\\?\C:\foo\bar"))) == r"C:\foo\bar"
    assert str(_strip_win_extended_prefix(Path(r"\\?\unc\srv\share\a"))) == r"\\srv\share\a"
    assert str(_strip_win_extended_prefix(Path(r"\\?\UNC\srv\share\a"))) == r"\\srv\share\a"

    ext_root = Path(r"\\?\C:\media\collections")
    plain_child = Path(r"C:\media\collections\default\clip.mp4")
    sibling = Path(r"C:\media\collections-evil\clip.mp4")

    import os

    with patch.object(Path, "resolve", lambda self: Path(os.path.normpath(self))):
        assert is_path_within(plain_child, ext_root, strict=True) is True
        assert is_path_within(sibling, ext_root, strict=True) is False
        resolved = resolve_confined_path(ext_root, "default", "clip.mp4")
        assert str(resolved).startswith(r"\\?\C:\media\collections")
        with pytest.raises(StorageValidationError):
            resolve_confined_path(ext_root, "..", "collections-evil", "clip.mp4")


def test_purge_all_locked_download_rolls_back_and_preserves_state(tmp_path: Path) -> None:
    """Locked downloads/<job> on purge-all returns 409 before wiping raw/, collections/, or logs."""
    from src.web import storage as storage_mod
    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    raw_file = settings.resolve_path(settings.paths.raw) / "temp.mp4"
    col_file = settings.resolve_path(settings.paths.output) / "collections" / "default" / "c.mp4"
    dl_file = settings.resolve_path(settings.paths.downloads) / "job-locked1" / "src.mp4"
    for f in (raw_file, col_file, dl_file):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"z" * 64)

    app = create_app(settings)
    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-locked1")
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            transcript=rec.transcript,
            candidates=[rec.candidates[0]],
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)
        job_log = manager.jobs_dir / f"{jr.job_id}.json"

        err = PermissionError(13, "The process cannot access the file")
        err.winerror = 32  # type: ignore[attr-defined]
        orig_replace = storage_mod.os.replace

        def _lock_dl_dir(src: Any, dst: Any) -> None:
            if Path(src).name == "job-locked1":
                raise err
            orig_replace(src, dst)

        with (
            patch.object(storage_mod.os, "replace", side_effect=_lock_dl_dir),
            patch.object(storage_mod.time, "sleep"),
        ):
            resp = client.post("/api/storage/purge-all")

        assert resp.status_code == 409
        assert raw_file.is_file()
        assert col_file.is_file()
        assert dl_file.is_file()
        assert job_log.is_file()
        assert client.get("/api/jobs/job-locked1").status_code == 200


def test_delete_job_removes_managed_artifacts_and_preserves_broll_and_external_source(
    tmp_path: Path,
) -> None:
    """DELETE /api/jobs/{job_id} deletes downloads/<job>, renders, covers, thumbs, and log."""
    from src.web.jobs import ClipUIState, JobRecord

    settings = _make_storage_settings(tmp_path)
    downloads_dir = settings.resolve_path(settings.paths.downloads)
    dl_file = downloads_dir / "job-del1" / "upload.mp4"
    broll_file = downloads_dir / "broll" / "shared.mp4"
    external_src = tmp_path / "external_source.mp4"
    render_file = (
        settings.resolve_path(settings.paths.output)
        / "collections"
        / "default"
        / "job-del1_clip-01.mp4"
    )
    cover_file = (
        settings.resolve_path(settings.paths.logs)
        / "jobs"
        / "covers"
        / "job-del1"
        / "clip-01.jpg"
    )
    thumb_file = (
        settings.resolve_path(settings.paths.raw)
        / "thumb_cache"
        / "job-del1_clip-01.jpg"
    )
    for f in (dl_file, broll_file, external_src, render_file, cover_file, thumb_file):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"a" * 200)

    app = create_app(settings)
    with TestClient(app) as client:
        assert client.delete("/api/jobs/job-missing").status_code == 404
        assert client.delete("/api/jobs/bad..id").status_code == 400

        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-del1")
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            source_path=str(external_src),
            transcript=rec.transcript,
            candidates=[rec.candidates[0]],
            clip_states={
                "clip-01": ClipUIState(
                    render_status="rendered",
                    render_progress=100,
                    cover_image_path=str(cover_file),
                    render_result=ClipRenderResultInfo(
                        output_path=str(render_file),
                        duration_sec=3.0,
                        encoder_used="libx264",
                        file_size_bytes=200,
                    ),
                )
            },
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)

        # Active job is protected with 409
        manager.register_pending_upload("job-del1")
        assert client.delete("/api/jobs/job-del1").status_code == 409
        manager.unregister_pending_upload("job-del1")

        resp = client.delete("/api/jobs/job-del1")
        assert resp.status_code == 200
        body = resp.json()
        assert body["deleted_job_id"] == "job-del1"
        assert body["freed_bytes"] > 0

        assert not dl_file.exists()
        assert not dl_file.parent.exists()
        assert not render_file.exists()
        assert not cover_file.exists()
        assert not thumb_file.exists()
        assert not (manager.jobs_dir / "job-del1.json").exists()
        assert broll_file.is_file()
        assert external_src.is_file()
        assert client.get("/api/jobs/job-del1").status_code == 404


def test_collection_delete_cleans_dangling_render_paths(tmp_path: Path) -> None:
    """DELETE /api/collections/{slug} deletes folder and clears dangling render_result refs."""
    settings = _make_storage_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        create_resp = client.post("/api/collections", json={"slug": "my-series"})
        assert create_resp.status_code == 201

        clip_file = (
            settings.resolve_path(settings.paths.output)
            / "collections"
            / "my-series"
            / "clip-01.mp4"
        )
        clip_file.parent.mkdir(parents=True, exist_ok=True)
        clip_file.write_bytes(b"mp4data")

        rec = _sample_analyze_result(tmp_path, job_id="job-col-clean")
        manager: JobManager = app.state.job_manager
        from src.web.jobs import ClipUIState, JobRecord

        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            collection="my-series",
            transcript=rec.transcript,
            candidates=rec.candidates,
            clip_states={
                "clip-01": ClipUIState(
                    render_status="rendered",
                    render_progress=100,
                    render_result=ClipRenderResultInfo(
                        output_path=str(clip_file),
                        duration_sec=3.0,
                        encoder_used="libx264",
                        file_size_bytes=7,
                    ),
                )
            },
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)

        del_resp = client.delete("/api/collections/my-series")
        assert del_resp.status_code == 200
        del_body = del_resp.json()
        assert del_body["deleted"] == "my-series"
        assert del_body["cleaned_render_refs"] == 1
        assert not clip_file.exists()

        updated = manager.get_job("job-col-clean")
        assert updated.clip_states["clip-01"].render_result is None
        assert updated.clip_states["clip-01"].render_status == "idle"


def test_storage_winerror32_returns_409_not_500(tmp_path: Path) -> None:
    """Locked file (WinError 32) retries 6x with 250ms backoff and returns HTTP 409."""
    from src.web import storage as storage_mod

    settings = _make_storage_settings(tmp_path)
    locked = settings.resolve_path(settings.paths.raw) / "busy.mp4"
    locked.parent.mkdir(parents=True, exist_ok=True)
    locked.write_bytes(b"locked")

    err = PermissionError(13, "The process cannot access the file")
    err.winerror = 32  # type: ignore[attr-defined]

    app = create_app(settings)
    with (
        patch.object(Path, "unlink", side_effect=err) as mock_unlink,
        patch.object(storage_mod.time, "sleep") as mock_sleep,
        TestClient(app) as client,
    ):
        resp = client.post("/api/storage/clear-raw")
        assert resp.status_code == 409
        body = resp.json()
        assert "locked_files" in body
        assert len(body["locked_files"]) == 1
        assert body["locked_files"][0]["name"] == "busy.mp4"
        assert mock_unlink.call_count == 7  # initial + 6 retries
        assert mock_sleep.call_count == 6
        mock_sleep.assert_called_with(0.25)


def test_ui_schema_structure_capabilities_and_conflicts(tmp_path: Path) -> None:
    """GET /api/ui-schema returns 4 groups, 4 recipes, live capabilities, and conflict rules."""
    settings = _make_storage_settings(
        tmp_path,
        pixabay_api_key="",
        gemini_api_key="",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get("/api/ui-schema")
        assert resp.status_code == 200
        schema = resp.json()

    caps = schema["capabilities"]
    assert caps["has_pixabay_key"] is False
    assert caps["has_gemini_key"] is False
    assert caps["audio_mastering_mode"] == "fast"
    assert caps["vision_model"] == "gemini-3.5-flash-lite"

    group_ids = [g["id"] for g in schema["groups"]]
    assert group_ids == ["essential", "finishing_fx", "audio", "export"]

    recipe_labels = [r["label"] for r in schema["recipes"]]
    assert recipe_labels == [
        "Podcast Clean",
        "Fast Viral",
        "Silent / Voiceover",
        "Minimal",
    ]

    opts = {o["key"]: o for o in schema["options"]}
    assert any(
        c["effect"] == "lock_false" and "replace" in c["when"]
        for c in opts["jump_cuts_enabled"]["conflicts"]
    )
    assert any(
        c["effect"] == "disable" and "has_pixabay_key" in c["when"]
        for c in opts["broll_enabled"]["conflicts"]
    )
    assert any(
        c["effect"] == "dim" and "captions_enabled" in c["when"]
        for c in opts["preset"]["conflicts"]
    )
    gemini_choice = next(
        ch for ch in opts["vision_curation_mode"]["choices"] if ch["value"] == "gemini_vision"
    )
    assert "note" in gemini_choice and "gemini" in gemini_choice["note"].lower()


def test_patch_clip_enforces_custom_audio_jump_cut_lock(tmp_path: Path) -> None:
    """Backend enforces jump_cuts_enabled=False when custom audio is attached in replace mode."""
    settings = _make_storage_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-lock")
        from src.web.jobs import ClipUIState, JobRecord

        audio_path = tmp_path / "vo.mp3"
        audio_path.write_bytes(b"vo")

        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            transcript=rec.transcript,
            candidates=rec.candidates,
            clip_states={
                "clip-01": ClipUIState(
                    custom_audio_path=str(audio_path),
                    custom_audio_mode="replace",
                    jump_cuts_enabled=True,
                )
            },
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)

        # Trying to force jump_cuts_enabled=True in replace mode must clamp to False
        resp = client.patch(
            "/api/jobs/job-lock/clips/clip-01",
            json={"jump_cuts_enabled": True},
        )
        assert resp.status_code == 200
        assert resp.json()["jump_cuts_enabled"] is False

        # Switching to mix mode unlocks jump_cuts_enabled
        resp_mix = client.patch(
            "/api/jobs/job-lock/clips/clip-01",
            json={"custom_audio_mode": "mix", "jump_cuts_enabled": True},
        )
        assert resp_mix.status_code == 200
        assert resp_mix.json()["jump_cuts_enabled"] is True


def test_attach_clip_audio_forces_jump_cut_lock_and_respects_lru_cache(tmp_path: Path) -> None:
    """attach_clip_audio disables jump_cuts_enabled in 'replace' mode and respects LRU=10."""
    settings = _make_storage_settings(tmp_path)
    manager = JobManager(settings)
    try:
        from src.web.jobs import ClipUIState, JobRecord

        audio_path = tmp_path / "voiceover.mp3"
        audio_path.write_bytes(b"fake-vo-mp3")

        # Seed 10 jobs so cache is full at cap=10
        for i in range(10):
            rec = _sample_analyze_result(tmp_path, job_id=f"job-seed-{i:02d}")
            jr = JobRecord(
                job_id=rec.job_id,
                status="ready",
                stage="ready",
                progress=100,
                transcript=rec.transcript,
                candidates=rec.candidates,
                clip_states={"clip-01": ClipUIState(jump_cuts_enabled=True)},
            )
            manager._cache_put(jr.job_id, jr)
            manager._persist_job(jr)

        assert manager.ram_cache_count == 10

        # Persist an 11th job on disk only (not yet in RAM cache)
        target_rec = _sample_analyze_result(tmp_path, job_id="job-attach-target")
        target_jr = JobRecord(
            job_id=target_rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            transcript=target_rec.transcript,
            candidates=target_rec.candidates,
            clip_states={"clip-01": ClipUIState(jump_cuts_enabled=True)},
        )
        manager._persist_job(target_jr)

        fake_tx = Transcript(
            duration_sec=2.0,
            text="Hello world",
            words=[
                WordToken(word="Hello", start=0.0, end=0.5),
                WordToken(word="world", start=0.5, end=1.0),
            ],
        )

        with patch(
            "src.web.jobs.transcribe_mod.transcribe_imported_audio",
            return_value=(fake_tx, 2.0),
        ):
            updated_clip = manager.attach_clip_audio(
                "job-attach-target",
                "clip-01",
                audio_path,
                audio_mode="replace",
            )

        assert updated_clip["custom_audio_mode"] == "replace"
        assert updated_clip["jump_cuts_enabled"] is False
        assert manager.ram_cache_count == 10
        assert "job-attach-target" in manager._jobs
        assert "job-seed-00" not in manager._jobs
    finally:
        manager.shutdown()


def test_render_writes_to_collection_dir_stream_zip_and_delete(tmp_path: Path) -> None:
    """_render_single_clip routes output to output/collections/<slug>/, not output/final/."""
    import io
    import zipfile

    from src.web.jobs import ClipUIState, JobRecord

    settings = _make_storage_settings(tmp_path)
    app = create_app(settings)
    captured: dict[str, Any] = {}
    expected_dir = settings.resolve_path(settings.paths.output) / "collections" / "podcast-alpha"
    legacy_final_dir = settings.resolve_path(settings.paths.final)
    mp4_bytes = b"0123456789ABCDEF" * 8

    def fake_render_selected(
        analyze_result: AnalyzeResult,
        clip_ids: list[str] | None = None,
        *,
        output_dir: Path | None = None,
        collection: str | None = None,
        **_: Any,
    ) -> list[RenderResult]:
        captured["output_dir"] = output_dir
        captured["collection"] = collection
        assert output_dir is not None
        out_file = Path(output_dir) / f"{analyze_result.job_id}_{clip_ids[0]}.mp4"
        out_file.write_bytes(mp4_bytes)
        cover_file = Path(output_dir) / f"{analyze_result.job_id}_{clip_ids[0]}.cover.jpg"
        cover_file.write_bytes(b"\xff\xd8\xffcover")
        return [
            RenderResult(
                job_id=analyze_result.job_id,
                clip_id=clip_ids[0],
                output_path=str(out_file),
                duration_sec=3.0,
                encoder_used="libx264",
                cover_image_path=str(cover_file),
                file_size_bytes=len(mp4_bytes),
                collection=collection or "default",
            )
        ]

    with (
        patch.object(pipeline_mod, "render_selected", side_effect=fake_render_selected),
        TestClient(app) as client,
    ):
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-col-render")
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            collection="podcast-alpha",
            transcript=rec.transcript,
            candidates=rec.candidates,
            clip_states={"clip-01": ClipUIState(selected=True)},
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)

        ok = manager._render_single_clip("job-col-render", "clip-01")
        assert ok is True
        assert captured["collection"] == "podcast-alpha"
        assert Path(captured["output_dir"]).resolve() == expected_dir.resolve()

        expected_mp4 = expected_dir / "job-col-render_clip-01.mp4"
        assert expected_mp4.is_file()
        assert not legacy_final_dir.exists() or not any(legacy_final_dir.iterdir())

        storage = client.get("/api/storage").json()
        col_entry = next(c for c in storage["collections"] if c["slug"] == "podcast-alpha")
        assert col_entry["size_bytes"] == len(mp4_bytes) + len(b"\xff\xd8\xffcover")
        assert col_entry["file_count"] == 2

        range_resp = client.get(
            "/api/jobs/job-col-render/clips/clip-01/video",
            headers={"Range": "bytes=0-9"},
        )
        assert range_resp.status_code == 206
        assert range_resp.content == mp4_bytes[:10]

        zip_resp = client.get("/api/jobs/job-col-render/export-zip")
        assert zip_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            mp4_names = [n for n in zf.namelist() if n.endswith(".mp4")]
            assert len(mp4_names) == 1
            assert zf.read(mp4_names[0]) == mp4_bytes

        del_resp = client.delete("/api/collections/podcast-alpha")
        assert del_resp.status_code == 200
        assert del_resp.json()["cleaned_render_refs"] == 1
        assert not expected_mp4.exists()

        after = manager.get_job("job-col-render")
        assert after.clip_states["clip-01"].render_result is None
        assert after.clip_states["clip-01"].cover_image_path is None
        assert after.clip_states["clip-01"].render_status == "idle"


def test_storage_purge_all_clears_legacy_final_and_clips_dirs(tmp_path: Path) -> None:
    """purge-all clears raw/, collections/, legacy final/, clips/, logs/; keeps library."""
    settings = _make_storage_settings(tmp_path)
    wipe_targets = [
        settings.resolve_path(settings.paths.raw) / "temp.mp4",
        settings.resolve_path(settings.paths.output) / "collections" / "series" / "clip.mp4",
        settings.resolve_path(settings.paths.final) / "legacy_final.mp4",
        settings.resolve_path(settings.paths.clips) / "legacy_clip.mp4",
        settings.resolve_path(settings.paths.logs) / "jobs" / "job-1.json",
    ]
    for f in wipe_targets:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"w" * 256)

    protected_files = [
        tmp_path / "presets" / "custom.json",
        settings.resolve_path(settings.paths.music) / "song.mp3",
        settings.resolve_path(settings.paths.backgrounds) / "bg.mp4",
        tmp_path / ".env",
        settings.resolve_path(settings.paths.credentials) / "client_secret.json",
    ]
    for pf in protected_files:
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text("KEEP", encoding="utf-8")

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/api/storage/purge-all")
        assert resp.status_code == 200
        assert resp.json()["cleared"] == "all"
        assert resp.json()["protected_library_untouched"] is True

    for f in wipe_targets:
        assert not f.exists(), f"Expected purged file to be removed: {f}"
    for pf in protected_files:
        assert pf.is_file(), f"Protected file was deleted: {pf}"


def test_cancel_active_jobs_cancels_lru_evicted_collection_job(tmp_path: Path) -> None:
    """Active jobs pinned outside LRU=10 are still cancelled by collection scope."""
    from concurrent.futures import Future

    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    manager = JobManager(settings)
    try:
        rec = _sample_analyze_result(tmp_path, job_id="job-evicted-active")
        active_jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            collection="pinned-col",
            transcript=rec.transcript,
            candidates=rec.candidates,
        )
        manager._cache_put(active_jr.job_id, active_jr)
        manager._persist_job(active_jr)

        pending_fut: Future[Any] = Future()
        manager._track_future(active_jr.job_id, pending_fut, collection="pinned-col")

        # Evict the active job from the LRU=10 RAM cache.
        for i in range(12):
            seed_rec = _sample_analyze_result(tmp_path, job_id=f"job-evict-{i:02d}")
            seed_jr = JobRecord(
                job_id=seed_rec.job_id,
                status="ready",
                stage="ready",
                progress=100,
                collection="other-col",
                transcript=seed_rec.transcript,
                candidates=seed_rec.candidates,
            )
            manager._cache_put(seed_jr.job_id, seed_jr)
            manager._persist_job(seed_jr)

        assert manager.ram_cache_count == 10
        assert "job-evicted-active" not in manager._jobs
        assert manager._active_jobs.get("job-evicted-active") == "pinned-col"

        assert manager.cancel_active_jobs(scope="collection:other-col") == 0
        assert pending_fut.cancelled() is False

        assert manager.cancel_active_jobs(scope="collection:pinned-col") == 1
        assert pending_fut.cancelled() is True
        assert "job-evicted-active" not in manager._active_jobs
        assert "job-evicted-active" not in manager._active_render_scopes
    finally:
        manager.shutdown()


def test_raw_video_range_thumbnail_and_waveform_peaks(tmp_path: Path) -> None:
    """raw-video streams HTTP 206, thumbnail returns JPEG, and clip emits waveform/output_dur."""
    import subprocess

    from src.contracts import VocalPeak
    from src.ffmpeg_utils import resolve_ffmpeg_binary
    from src.web.jobs import ClipUIState, JobRecord

    settings = _make_storage_settings(tmp_path)
    src_mp4 = tmp_path / "explainer.mp4"
    subprocess.run(
        [
            resolve_ffmpeg_binary(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x18181b:s=320x180:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=2.5",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
    )

    app = create_app(settings)
    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-raw-preview")
        cand = rec.candidates[0].model_copy(update={"start": 0.0, "end": 2.0})
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            source_path=str(src_mp4),
            transcript=rec.transcript,
            candidates=[cand],
            vocal_peaks=[
                VocalPeak(start=0.0, end=0.5, energy=0.8),
                VocalPeak(start=1.0, end=1.5, energy=0.4),
            ],
            clip_states={cand.clip_id: ClipUIState(layout_mode="fit_blur_bg")},
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)

        job_json = client.get("/api/jobs/job-raw-preview").json()
        clip_json = job_json["clips"][0]
        assert clip_json["layout_mode"] == "fit_blur_bg"
        assert clip_json["raw_video_url"].endswith("/raw-video")
        assert clip_json["thumbnail_url"].endswith("/thumbnail")
        assert len(clip_json["waveform_peaks"]) == 64
        assert clip_json["waveform_peaks"][0] > 0.0
        assert clip_json["output_duration_sec"] > 0.0

        raw_resp = client.get(
            clip_json["raw_video_url"],
            headers={"Range": "bytes=0-15"},
        )
        assert raw_resp.status_code == 206
        assert len(raw_resp.content) == 16

        thumb_resp = client.get(clip_json["thumbnail_url"])
        assert thumb_resp.status_code == 200
        assert thumb_resp.headers["content-type"].startswith("image/jpeg")
        assert thumb_resp.content[:2] == b"\xff\xd8"

        patch_resp = client.patch(
            f"/api/jobs/job-raw-preview/clips/{cand.clip_id}",
            json={"layout_mode": "fit_blur_bg"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["layout_mode"] == "fit_blur_bg"


def test_raw_video_filter_order_single_flight_encoder_and_timeout_503(
    tmp_path: Path,
) -> None:
    """raw-video puts fps=30 before scale, uses hw_encoder, single-flights, and 503s on timeout."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import src.hw_encoder as hw_encoder_mod
    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    src_mp4 = tmp_path / "source_4k120.mp4"
    src_mp4.write_bytes(b"fake-video-src")

    def _seed_job(manager: JobManager, job_id: str, start: float, end: float) -> str:
        rec = _sample_analyze_result(tmp_path, job_id=job_id)
        cand = rec.candidates[0].model_copy(update={"start": start, "end": end})
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            source_path=str(src_mp4),
            transcript=rec.transcript,
            candidates=[cand],
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)
        return cand.clip_id

    captured_cmds: list[list[str]] = []
    captured_timeouts: list[float] = []
    transcode_started = threading.Event()
    allow_finish = threading.Event()

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            self.cmd = cmd
            self.returncode = 0
            self.stdout = None
            self.stderr = None
            captured_cmds.append(cmd)

        def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
            captured_timeouts.append(float(timeout or 0.0))
            transcode_started.set()
            allow_finish.wait(timeout=3.0)
            Path(self.cmd[-1]).write_bytes(b"mp4-proxy-bytes")
            return b"", b""

        def kill(self) -> None:
            self.returncode = -9

        def wait(self) -> int:
            return self.returncode

    nvenc_sel = hw_encoder_mod.EncoderSelection(
        codec="h264_nvenc",
        is_hardware=True,
        output_args=["-c:v", "h264_nvenc"],
    )
    sw_sel = hw_encoder_mod.EncoderSelection(
        codec="libx264",
        is_hardware=False,
        output_args=["-c:v", "libx264"],
    )

    app = create_app(settings)
    with (
        patch.object(hw_encoder_mod, "probe_h264_encoder", return_value=nvenc_sel),
        patch.object(subprocess, "Popen", side_effect=_FakeProc),
        TestClient(app) as client,
    ):
        manager: JobManager = app.state.job_manager
        clip_id = _seed_job(manager, "job-raw-nvenc", 0.0, 40.0)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(manager.get_clip_raw_video_path, "job-raw-nvenc", clip_id)
            assert transcode_started.wait(timeout=2.0)
            f2 = pool.submit(manager.get_clip_raw_video_path, "job-raw-nvenc", clip_id)
            time.sleep(0.05)
            allow_finish.set()
            p1, p2 = f1.result(timeout=3.0), f2.result(timeout=3.0)

        assert p1 == p2
        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]
        vf_idx = cmd.index("-vf")
        assert cmd[vf_idx + 1] == "fps=30,scale=-2:'min(720,ih)'"
        assert "-r" not in cmd
        cv_idx = cmd.index("-c:v")
        assert cmd[cv_idx + 1 : cv_idx + 4] == ["h264_nvenc", "-preset", "p1"]
        mf_idx = cmd.index("-movflags")
        assert cmd[mf_idx + 1] == "+faststart"
        assert captured_timeouts[0] == 120.0

    # Verify software fallback args and HTTP 503 on TimeoutExpired
    captured_cmds.clear()
    captured_timeouts.clear()
    allow_finish.set()

    class _TimeoutProc(_FakeProc):
        def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
            captured_timeouts.append(float(timeout or 0.0))
            raise subprocess.TimeoutExpired(self.cmd, timeout=timeout or 0.0)

    app2 = create_app(settings)
    with (
        patch.object(hw_encoder_mod, "probe_h264_encoder", return_value=sw_sel),
        patch.object(subprocess, "Popen", side_effect=_TimeoutProc),
        TestClient(app2) as client,
    ):
        manager2: JobManager = app2.state.job_manager
        clip_id2 = _seed_job(manager2, "job-raw-timeout", 1.0, 11.0)
        resp = client.get(f"/api/jobs/job-raw-timeout/clips/{clip_id2}/raw-video")
        assert resp.status_code == 503
        assert len(captured_cmds) == 1
        sw_cmd = captured_cmds[0]
        sw_cv_idx = sw_cmd.index("-c:v")
        assert sw_cmd[sw_cv_idx + 1 : sw_cv_idx + 6] == [
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "24",
        ]
        assert captured_timeouts[0] == 90.0


def test_duplicate_inflight_render_rejected_and_stable_video_version(tmp_path: Path) -> None:
    """Duplicate POST /render returns 409 while active and completed render emits stable version."""
    import src.pipeline as pipeline_mod
    from src.contracts import RenderResult
    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    out_mp4 = tmp_path / "rendered_clip.mp4"
    render_started = threading.Event()
    allow_finish = threading.Event()

    def _blocking_render(
        analyze_result: Any,
        clip_ids: list[str] | None = None,
        **_kw: Any,
    ) -> list[RenderResult]:
        render_started.set()
        allow_finish.wait(timeout=3.0)
        out_mp4.write_bytes(b"mp4-stable-bytes")
        return [
            RenderResult(
                job_id=analyze_result.job_id,
                clip_id=(clip_ids or ["clip-01"])[0],
                output_path=str(out_mp4),
                duration_sec=10.0,
                encoder_used="libx264",
                file_size_bytes=out_mp4.stat().st_size,
            )
        ]

    app = create_app(settings)
    with (
        patch.object(pipeline_mod, "render_selected", side_effect=_blocking_render),
        TestClient(app) as client,
    ):
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-dup-render")
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            transcript=rec.transcript,
            candidates=[rec.candidates[0]],
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)
        clip_id = rec.candidates[0].clip_id

        first = client.post(f"/api/jobs/{jr.job_id}/render", json={"clip_ids": [clip_id]})
        assert first.status_code == 202
        assert render_started.wait(timeout=2.0)

        dup = client.post(f"/api/jobs/{jr.job_id}/render", json={"clip_ids": [clip_id]})
        assert dup.status_code == 409

        allow_finish.set()
        deadline = time.monotonic() + 5.0
        clip_json: dict[str, Any] = {}
        while time.monotonic() < deadline:
            clip_json = client.get(f"/api/jobs/{jr.job_id}").json()["clips"][0]
            if clip_json["render_status"] == "rendered":
                break
            time.sleep(0.02)

        assert clip_json["render_status"] == "rendered"
        rr1 = clip_json["render_result"]
        assert isinstance(rr1["rendered_at"], str) and rr1["rendered_at"]
        assert isinstance(rr1["mtime_ms"], int) and rr1["mtime_ms"] > 0

        rr2 = client.get(f"/api/jobs/{jr.job_id}").json()["clips"][0]["render_result"]
        assert rr2["rendered_at"] == rr1["rendered_at"]
        assert rr2["mtime_ms"] == rr1["mtime_ms"]


def test_purge_all_locked_raw_preserves_jobs_log_and_memory_cache(tmp_path: Path) -> None:
    """purge-all returning 409 on locked raw file leaves logs/jobs/ and RAM cache untouched."""
    from src.web import storage as storage_mod
    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    raw_file = settings.resolve_path(settings.paths.raw) / "busy.mp4"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_bytes(b"busy")

    app = create_app(settings)
    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-keep-on-409")
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            transcript=rec.transcript,
            candidates=[rec.candidates[0]],
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)
        job_log = manager.jobs_dir / f"{jr.job_id}.json"
        assert job_log.is_file()

        err = PermissionError(13, "The process cannot access the file")
        err.winerror = 32  # type: ignore[attr-defined]
        orig_unlink = Path.unlink

        def _selective_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
            if self.name == "busy.mp4":
                raise err
            orig_unlink(self, *args, **kwargs)

        with (
            patch.object(Path, "unlink", _selective_unlink),
            patch.object(storage_mod.time, "sleep"),
        ):
            resp = client.post("/api/storage/purge-all")

        assert resp.status_code == 409
        assert job_log.is_file()
        assert client.get(f"/api/jobs/{jr.job_id}").status_code == 200



def test_config_and_ui_schema_expose_remodel_and_api_modes(tmp_path: Path) -> None:
    """/config and /api/ui-schema expose 10 languages, 3 api_modes, key flags, and 16:9."""
    from src.config import AppSettings

    cfg = AppSettings(
        _env_file=None,
        groq_api_key="gsk-present",
        gemini_api_key="",
        paths=PathsConfig(
            downloads=tmp_path / "dl",
            raw=tmp_path / "raw",
            output=tmp_path / "out",
            library=tmp_path / "lib",
            clips=tmp_path / "out" / "clips",
            final=tmp_path / "out" / "final",
            logs=tmp_path / "out" / "logs",
            music=tmp_path / "music",
            credentials=tmp_path / "creds",
            fonts=tmp_path / "fonts",
            backgrounds=tmp_path / "bg",
        ),
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        conf = client.get("/config")
        assert conf.status_code == 200
        cdata = conf.json()
        assert cdata["api_modes"] == ["groq", "gemini", "both"]
        assert cdata["groq_configured"] is True
        assert cdata["gemini_configured"] is False
        assert cdata["has_groq_key"] is True
        assert cdata["has_gemini_key"] is False
        assert len(cdata["supported_languages"]) == 10
        assert "Hinglish" in cdata["supported_languages"]
        assert "Japanese" in cdata["supported_languages"]
        assert "Korean" in cdata["supported_languages"]
        assert "Arabic" in cdata["supported_languages"]

        schema_resp = client.get("/api/ui-schema")
        assert schema_resp.status_code == 200
        sdata = schema_resp.json()
        assert sdata["api_modes"] == ["groq", "gemini", "both"]
        assert len(sdata["supported_languages"]) == 10
        assert sdata["capabilities"]["groq_configured"] is True
        assert sdata["capabilities"]["gemini_configured"] is False
        aspect_choices: list[str] = []
        for opt in sdata["options"]:
            if opt["key"] == "aspect_ratio":
                aspect_choices = [c["value"] for c in opt["choices"]]
        assert "16:9" in aspect_choices
        assert {"9:16", "1:1", "4:5", "16:9"}.issubset(set(aspect_choices))


def test_analyze_forwards_api_mode_and_create_options(tmp_path: Path) -> None:
    """POST /api/analyze forwards api_mode and Create options into pipeline.analyze."""
    import src.pipeline as pipeline_mod

    settings = _make_storage_settings(tmp_path)
    captured: list[dict[str, Any]] = []
    done = threading.Event()

    def _fake_analyze(source: str, custom_prompt: str | None = None, **kwargs: Any) -> Any:
        captured.append({"source": source, "custom_prompt": custom_prompt, **kwargs})
        done.set()
        return _sample_analyze_result(tmp_path, job_id=kwargs.get("job_id") or "job-create-opts")

    app = create_app(settings)
    with (
        patch.object(pipeline_mod, "analyze", side_effect=_fake_analyze),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/api/analyze",
            json={
                "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "custom_prompt": "everytime he moves",
                "api_mode": "gemini",
                "clip_length_preset": "30-60",
                "language": "Hinglish",
                "genre": "Comedy",
                "default_aspect_ratio": "16:9",
                "default_preset": "minimal",
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        assert resp.json()["job"]["api_mode"] == "gemini"
        assert resp.json()["job"]["clip_length_preset"] == "30-60"
        assert resp.json()["job"]["language"] == "Hinglish"
        assert resp.json()["job"]["genre"] == "Comedy"
        assert resp.json()["job"]["default_aspect_ratio"] == "16:9"
        assert resp.json()["job"]["default_preset"] == "minimal"
        assert done.wait(timeout=5.0)

        deadline = time.monotonic() + 5.0
        job_data: dict[str, Any] = {}
        while time.monotonic() < deadline:
            job_data = client.get(f"/api/jobs/{job_id}").json()
            if job_data["status"] in {"ready", "failed"}:
                break
            time.sleep(0.02)
        assert job_data["status"] == "ready"
        assert job_data["clips"][0]["aspect_ratio"] == "16:9"
        assert job_data["clips"][0]["preset"] == "minimal"

    assert len(captured) == 1
    assert captured[0]["api_mode"] == "gemini"
    assert captured[0]["min_duration_sec"] == 30.0
    assert captured[0]["max_duration_sec"] == 60.0
    assert captured[0]["language"] == "Hinglish"
    assert captured[0]["genre"] == "Comedy"


def test_manual_clip_create_delete_and_active_render_conflict(tmp_path: Path) -> None:
    """POST /clips creates manual clips (201/400) and DELETE /clips enforces 200/404/409."""
    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-manual-crud")
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            transcript=rec.transcript,
            candidates=[rec.candidates[0]],
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)

        # Create manual clip (201)
        created = client.post(
            f"/api/jobs/{jr.job_id}/clips",
            json={
                "start_word_idx": 0,
                "end_word_idx": 2,
                "title": "My Manual Cut",
                "aspect_ratio": "16:9",
                "preset": "spotlight",
            },
        )
        assert created.status_code == 201
        manual_clip = created.json()["clip"]
        assert manual_clip["is_manual"] is True
        assert manual_clip["title"] == "My Manual Cut"
        assert manual_clip["aspect_ratio"] == "16:9"
        manual_id = manual_clip["clip_id"]

        # Invalid word range (400)
        bad_range = client.post(
            f"/api/jobs/{jr.job_id}/clips",
            json={"start_word_idx": 5, "end_word_idx": 1},
        )
        assert bad_range.status_code == 400

        # Active rendering/queued clip delete returns 409
        cur_job = manager.get_job(jr.job_id)
        cur_state = cur_job.clip_states[manual_id]
        rendering_states = {
            **cur_job.clip_states,
            manual_id: cur_state.model_copy(update={"render_status": "rendering"}),
        }
        manager._cache_put(
            jr.job_id,
            cur_job.model_copy(update={"clip_states": rendering_states}),
        )
        manager._active_render_scopes[jr.job_id] = {f"clip:{manual_id}"}
        conflict = client.delete(f"/api/jobs/{jr.job_id}/clips/{manual_id}")
        assert conflict.status_code == 409

        # Idle clip delete returns 200
        manager._active_render_scopes.pop(jr.job_id, None)
        idle_states = {
            **cur_job.clip_states,
            manual_id: cur_state.model_copy(update={"render_status": "draft"}),
        }
        manager._cache_put(
            jr.job_id,
            cur_job.model_copy(update={"clip_states": idle_states}),
        )
        deleted = client.delete(f"/api/jobs/{jr.job_id}/clips/{manual_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_clip_id"] == manual_id

        # Missing clip delete returns 404
        missing = client.delete(f"/api/jobs/{jr.job_id}/clips/{manual_id}")
        assert missing.status_code == 404


def test_clip_suggestions_translate_and_hook_variants_api_mode_forwarding(tmp_path: Path) -> None:
    """POST /suggestions, /translate, and /hook-variants forward api_mode and handle errors."""
    import src.clip_coach as clip_coach_mod
    from src.clip_coach import ClipImprovementReport, ClipSuggestionItem
    from src.llm.base import LLMConfigError
    from src.translator import TranslationResult
    from src.web.jobs import JobRecord

    settings = _make_storage_settings(tmp_path)
    app = create_app(settings)
    sample_report = ClipImprovementReport(
        overall_assessment="Strong opening moment.",
        estimated_score_lift=10,
        suggestions=[
            ClipSuggestionItem(
                category="hook",
                impact="high",
                title="Tighten hook",
                suggestion="Use sharper copy.",
                quick_action="apply_hook_banner",
                suggested_value="WATCH THIS SECOND",
            ),
            ClipSuggestionItem(
                category="pacing",
                impact="medium",
                title="Enable punch zoom",
                suggestion="Keep energy high.",
                quick_action="enable_punch_zoom",
            ),
            ClipSuggestionItem(
                category="seo",
                impact="low",
                title="Update tags",
                suggestion="Add niche tags.",
                quick_action="apply_hashtags",
                suggested_value="#shorts #tips #video",
            ),
        ],
    )

    with TestClient(app) as client:
        manager: JobManager = app.state.job_manager
        rec = _sample_analyze_result(tmp_path, job_id="job-coach-api")
        jr = JobRecord(
            job_id=rec.job_id,
            status="ready",
            stage="ready",
            progress=100,
            transcript=rec.transcript,
            candidates=[rec.candidates[0]],
        )
        manager._cache_put(jr.job_id, jr)
        manager._persist_job(jr)
        clip_id = rec.candidates[0].clip_id

        # 1. /suggestions forwards api_mode and persists improvement_report
        with patch.object(
            clip_coach_mod, "generate_clip_improvements", return_value=sample_report
        ) as mock_coach:
            resp = client.post(
                f"/api/jobs/{jr.job_id}/clips/{clip_id}/suggestions",
                json={"api_mode": "groq"},
            )
        assert resp.status_code == 200
        assert resp.json()["improvement_report"]["estimated_score_lift"] == 10
        assert mock_coach.call_args.kwargs["api_mode"] == "groq"
        persisted = client.get(f"/api/jobs/{jr.job_id}").json()["clips"][0]
        assert persisted["improvement_report"]["estimated_score_lift"] == 10

        # 2. /suggestions returns 503 on LLMConfigError
        with patch.object(
            clip_coach_mod,
            "generate_clip_improvements",
            side_effect=LLMConfigError("GEMINI_API_KEY missing"),
        ):
            err_resp = client.post(
                f"/api/jobs/{jr.job_id}/clips/{clip_id}/suggestions",
                json={"api_mode": "gemini"},
            )
        assert err_resp.status_code == 503

        # 3. /translate forwards api_mode
        import src.web.jobs as jobs_mod

        fake_tr = TranslationResult(
            target_language="Hinglish",
            title="Translated",
            hook_banner="YEH DEKHO",
            words=rec.candidates[0].words,
            transcript_text=rec.candidates[0].transcript_text,
            phrases_translated=1,
        )
        with patch.object(jobs_mod, "translate_clip", return_value=fake_tr) as mock_tr:
            tr_resp = client.post(
                f"/api/jobs/{jr.job_id}/clips/{clip_id}/translate",
                json={"target_language": "Hinglish", "api_mode": "gemini"},
            )
        assert tr_resp.status_code == 200
        assert mock_tr.call_args.kwargs["api_mode"] == "gemini"

        # 4. /hook-variants forwards api_mode
        from src.hook_variants import HookVariantBatch, HookVariantItem

        class _FakeHookProvider:
            def generate_structured(self, **_kw: Any) -> Any:
                return HookVariantBatch(
                    variants=[
                        HookVariantItem(
                            style="Contrarian",
                            hook_banner="STOP DOING THIS",
                            title="Why Everyone Gets This Wrong",
                        ),
                        HookVariantItem(
                            style="Curiosity Gap",
                            hook_banner="NOBODY TELLS YOU",
                            title="The Hidden Editing Trick",
                        ),
                        HookVariantItem(
                            style="Outcome-First",
                            hook_banner="DOUBLE YOUR RETENTION",
                            title="How This Cut Doubled Views",
                        ),
                    ]
                )

        with patch("src.api_router.resolve_llm_provider", return_value=_FakeHookProvider()) as mr:
            hv_resp = client.post(
                f"/api/jobs/{jr.job_id}/clips/{clip_id}/hook-variants",
                json={"api_mode": "groq"},
            )
        assert hv_resp.status_code == 200
        assert mr.call_args.kwargs["api_mode"] == "groq"


def test_static_assets_and_remodel_dom_ids_without_banned_tokens(tmp_path: Path) -> None:
    """Verify logo.svg, yeah-baby-preview.png, new DOM IDs, pure preview img, no banned tokens."""
    import re

    static_root = Path(__file__).resolve().parent.parent / "src" / "web" / "static"
    settings = _make_storage_settings(tmp_path)
    app = create_app(settings, static_dir=static_root)

    with TestClient(app) as client:
        logo_resp = client.get("/static/logo.svg")
        assert logo_resp.status_code == 200
        assert "<svg" in logo_resp.text

        img_resp = client.get("/static/yeah-baby-preview.png")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/png")
        assert len(img_resp.content) > 1000

    html = (static_root / "index.html").read_text(encoding="utf-8")
    css = (static_root / "styles.css").read_text(encoding="utf-8")
    js = (static_root / "app.js").read_text(encoding="utf-8")

    for required_id in (
        'id="apiModeGroqBtn"',
        'id="apiModeGeminiBtn"',
        'id="apiModeBothBtn"',
        'id="createConfigCard"',
        'id="selectionClipBar"',
        'id="storagePopover"',
        'id="storageDownloadsJobsMb"',
        'id="storageDownloadsBrollMb"',
        'id="analyzeBtn"',
    ):
        assert required_id in html, f"Missing {required_id} in index.html"

    # Pure preview img inside create-preview-box (zero overlays)
    box_start = html.index('class="create-preview-box"')
    box_end = html.index("</div>", box_start)
    box_snippet = html[box_start:box_end]
    assert "/static/yeah-baby-preview.png" in box_snippet
    assert "<img" in box_snippet
    assert "<button" not in box_snippet and "<span" not in box_snippet and "<p" not in box_snippet

    combined = f"{html}\n{css}\n{js}".lower()
    for banned in ("backdrop-filter", "cdn.tailwindcss", "<video controls", "<audio controls"):
        assert banned not in combined, f"Banned token {banned!r} found in static UI"
    for banned_color in ("indigo", "violet", "purple", "fuchsia"):
        assert not re.search(rf"\b{banned_color}\b", combined), f"Banned color {banned_color}"
