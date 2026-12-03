"""Comprehensive API, SSE, persistence, rendering, streaming, and CLI serve tests."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import cli
import src.pipeline as pipeline_mod
from src.config import AppSettings, HighlightConfig, PathsConfig
from src.contracts import (
    AnalyzeResult,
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
from src.web.jobs import apply_forced_layout_mode
from src.web.server import create_app


def _make_settings(tmp_path: Path, *, presets_dir: Path | None = None) -> AppSettings:
    paths = PathsConfig(
        downloads=tmp_path / "downloads",
        clips=tmp_path / "output" / "clips",
        final=tmp_path / "output" / "final",
        logs=tmp_path / "output" / "logs",
        music=tmp_path / "music",
        credentials=tmp_path / "credentials",
        fonts=tmp_path / "assets" / "fonts",
    )
    return AppSettings(
        groq_api_key="test-groq-key",
        pexels_api_key="test-pexels-key",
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
    for name in ("hormozi", "pillbox", "minimal", "neon"):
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
        assert "Shorts Studio API Running" in r_root.text
        assert client.get("/health").json() == {"status": "ok"}
        assert set(client.get("/presets").json()["presets"]) == {
            "hormozi",
            "minimal",
            "neon",
            "pillbox",
        }
        r_cfg = client.get("/config")
        assert r_cfg.status_code == 200
        cfg_json = r_cfg.json()
        assert cfg_json["transcription_model"] == "whisper-large-v3-turbo"
        assert cfg_json["llm_model"] == "openai/gpt-oss-120b"
        assert "test-groq-key" not in r_cfg.text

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
        assert "hormozi" in endpoints["/presets"]()["presets"]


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
        assert loaded["clips"][0]["preset"] == "hormozi"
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
    presets_dir = tmp_path / "presets"
    _seed_presets(presets_dir)
    cfg = _make_settings(tmp_path)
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
        assert set(names) == {"hormozi", "minimal", "neon", "pillbox"}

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

