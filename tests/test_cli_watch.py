"""Unit tests for headless folder watching (`cli.py watch`) and job_template.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import cli
from src.config import PROJECT_ROOT, AppSettings, PathsConfig
from src.contracts import AnalyzeResult, ClipCandidate, RenderResult, Transcript


def _make_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        groq_api_key="test-groq-key",
        paths=PathsConfig(
            downloads=tmp_path / "downloads",
            raw=tmp_path / "raw",
            output=tmp_path / "output",
            library=tmp_path / "library",
            clips=tmp_path / "output" / "clips",
            final=tmp_path / "output" / "final",
            logs=tmp_path / "output" / "logs",
            music=tmp_path / "music",
            credentials=tmp_path / "credentials",
            fonts=PROJECT_ROOT / "assets" / "fonts",
        ),
    )


def _sample_analyze_and_renders(tmp_path: Path) -> tuple[AnalyzeResult, list[RenderResult]]:
    candidates = [
        ClipCandidate(
            clip_id="clip-01",
            start=0.0,
            end=25.0,
            title="Hook One",
            description="Desc one #Shorts",
            hashtags=["#ai", "#shorts"],
            virality_score=94.0,
        ),
        ClipCandidate(
            clip_id="clip-02",
            start=30.0,
            end=55.0,
            title="Hook Two",
            description="Desc two #Shorts",
            hashtags=["#creator", "#tips"],
            virality_score=86.0,
        ),
    ]
    analyze_res = AnalyzeResult(
        job_id="job-watch-1",
        source_url="https://www.youtube.com/watch?v=abc123",
        audio_path=str(tmp_path / "audio.mp3"),
        title="Source Video",
        duration_sec=60.0,
        transcript=Transcript(),
        candidates=candidates,
    )
    renders = [
        RenderResult(
            job_id="job-watch-1",
            clip_id="clip-01",
            output_path=str(tmp_path / "final" / "clip-01.mp4"),
            duration_sec=24.0,
            encoder_used="libx264",
        ),
        RenderResult(
            job_id="job-watch-1",
            clip_id="clip-02",
            output_path=str(tmp_path / "final" / "clip-02.mp4"),
            duration_sec=23.5,
            encoder_used="libx264",
        ),
    ]
    return analyze_res, renders


def test_job_template_json_is_valid_v2_schema() -> None:
    template_path = PROJECT_ROOT / "config" / "job_template.json"
    assert template_path.is_file()
    payload = json.loads(template_path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    assert "source" in payload
    assert payload["top_k"] == 3
    assert payload["preset"] == "spotlight"
    assert payload["jump_cuts"] is True
    assert payload["captions"] is True
    assert isinstance(payload["upload"], dict)
    assert payload["upload"]["enabled"] is False
    assert payload["upload"]["privacy"] == "private"


def test_watch_parser_defaults_and_flags() -> None:
    parser = cli.build_parser()
    args_default = parser.parse_args(["watch", "queue_dir"])
    assert args_default.command == "watch"
    assert args_default.jobs_dir == "queue_dir"
    assert args_default.interval == 5.0
    assert args_default.once is False

    args_custom = parser.parse_args(
        ["watch", "queue_dir", "--interval", "2.5", "--once", "--config", "cfg.yaml"]
    )
    assert args_custom.interval == 2.5
    assert args_custom.once is True
    assert args_custom.config == "cfg.yaml"


def test_watch_once_processes_render_only_and_ignores_non_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True)
    (jobs_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    (jobs_dir / "done").mkdir()
    (jobs_dir / "done" / "old.json").write_text("{}", encoding="utf-8")

    out_dir = tmp_path / "custom_out"
    job_spec = {
        "source": "https://www.youtube.com/watch?v=xyz",
        "prompt": "funny quotes",
        "top_k": 2,
        "preset": "neon",
        "music_track": "bg.mp3",
        "jump_cuts": False,
        "captions": False,
        "output_dir": str(out_dir),
        "upload": {"enabled": False},
    }
    job_file = jobs_dir / "01_job.json"
    job_file.write_text(json.dumps(job_spec), encoding="utf-8")

    analyze_res, renders = _sample_analyze_and_renders(tmp_path)
    settings = _make_settings(tmp_path)

    with (
        patch("cli.load_settings", return_value=settings),
        patch("cli.analyze", return_value=analyze_res) as m_analyze,
        patch("cli.render_selected", return_value=renders) as m_render,
        patch("cli.get_uploader") as m_uploader,
    ):
        rc = cli.main(["watch", str(jobs_dir), "--once"])

    assert rc == 0
    assert not job_file.exists()
    assert (jobs_dir / "done" / "01_job.json").is_file()
    assert (jobs_dir / "notes.txt").is_file()
    assert (jobs_dir / "done" / "old.json").is_file()

    m_analyze.assert_called_once()
    assert m_analyze.call_args.args[0] == "https://www.youtube.com/watch?v=xyz"
    assert m_analyze.call_args.kwargs["custom_prompt"] == "funny quotes"

    m_render.assert_called_once()
    kw = m_render.call_args.kwargs
    assert kw["top_k"] == 2
    assert kw["brand_kit"].name == "neon"
    assert kw["brand_kit"].music_track == "bg.mp3"
    assert kw["output_dir"] == out_dir
    assert kw["jump_cuts_enabled"] is False
    assert kw["burn_captions"] is False
    m_uploader.assert_not_called()

    printed = json.loads(capsys.readouterr().out)
    assert len(printed) == 1
    assert printed[0]["status"] == "done"
    assert printed[0]["rendered_count"] == 2
    assert printed[0]["uploaded_count"] == 0


def test_watch_once_with_upload_enabled_uploads_rendered_clips(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True)
    job_file = jobs_dir / "upload_job.json"
    job_file.write_text(
        json.dumps(
            {
                "url": "https://youtu.be/legacy_url",
                "top_k": 2,
                "preset": "spotlight",
                "upload": {
                    "enabled": True,
                    "privacy": "unlisted",
                    "publish_at": "2026-12-25T15:00:00Z",
                    "tags": ["#custom", "shorts"],
                },
            }
        ),
        encoding="utf-8",
    )

    analyze_res, renders = _sample_analyze_and_renders(tmp_path)
    settings = _make_settings(tmp_path)
    mock_uploader = MagicMock()
    mock_uploader.upload.side_effect = [{"id": "yt_1"}, {"id": "yt_2"}]

    with (
        patch("cli.load_settings", return_value=settings),
        patch("cli.analyze", return_value=analyze_res),
        patch("cli.render_selected", return_value=renders),
        patch("cli.get_uploader", return_value=mock_uploader) as m_get_uploader,
    ):
        rc = cli.main(["watch", str(jobs_dir), "--once"])

    assert rc == 0
    assert (jobs_dir / "done" / "upload_job.json").is_file()
    m_get_uploader.assert_called_once_with(settings)
    assert mock_uploader.upload.call_count == 2

    first_call = mock_uploader.upload.call_args_list[0]
    assert first_call.args[0] == renders[0].output_path
    assert first_call.args[1] == {
        "title": "Hook One",
        "description": "Desc one #Shorts",
        "tags": ["custom", "shorts"],
        "privacy_status": "unlisted",
        "publish_at": "2026-12-25T15:00:00Z",
    }

    second_call = mock_uploader.upload.call_args_list[1]
    assert second_call.args[0] == renders[1].output_path
    assert second_call.args[1]["title"] == "Hook Two"


def test_watch_quarantines_failed_jobs_with_error_logs_and_continues(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True)
    # Pre-seed a colliding filename in failed/ to verify collision-safe archiving.
    (jobs_dir / "failed").mkdir()
    (jobs_dir / "failed" / "01_bad_json.json").write_text("previous", encoding="utf-8")

    bad_json = jobs_dir / "01_bad_json.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    missing_source = jobs_dir / "02_missing_source.json"
    missing_source.write_text(json.dumps({"top_k": 1}), encoding="utf-8")

    runtime_fail = jobs_dir / "03_runtime_fail.json"
    runtime_fail.write_text(json.dumps({"source": "https://youtu.be/fail"}), encoding="utf-8")

    good_job = jobs_dir / "04_good.json"
    good_job.write_text(json.dumps({"source": "https://youtu.be/ok", "top_k": 1}), encoding="utf-8")

    analyze_res, renders = _sample_analyze_and_renders(tmp_path)
    settings = _make_settings(tmp_path)

    def fake_analyze(source: str, **kwargs: Any) -> AnalyzeResult:
        if "fail" in source:
            raise RuntimeError("Groq upstream failure")
        return analyze_res

    with (
        patch("cli.load_settings", return_value=settings),
        patch("cli.analyze", side_effect=fake_analyze),
        patch("cli.render_selected", return_value=renders[:1]),
    ):
        rc = cli.main(["watch", str(jobs_dir), "--once"])

    assert rc == 0
    # Pending directory should now have zero .json specs left.
    assert [p for p in jobs_dir.glob("*.json")] == []

    # Colliding bad_json archived with _1 suffix + matching error log.
    assert (jobs_dir / "failed" / "01_bad_json.json").read_text(encoding="utf-8") == "previous"
    assert (jobs_dir / "failed" / "01_bad_json_1.json").is_file()
    err1 = (jobs_dir / "failed" / "01_bad_json_1.error.log").read_text(encoding="utf-8")
    assert "JSONDecodeError" in err1

    assert (jobs_dir / "failed" / "02_missing_source.json").is_file()
    err2 = (jobs_dir / "failed" / "02_missing_source.error.log").read_text(encoding="utf-8")
    assert "source" in err2

    assert (jobs_dir / "failed" / "03_runtime_fail.json").is_file()
    err3 = (jobs_dir / "failed" / "03_runtime_fail.error.log").read_text(encoding="utf-8")
    assert "Groq upstream failure" in err3
    assert "Traceback" in err3

    # The healthy job after the failing ones still ran and succeeded.
    assert (jobs_dir / "done" / "04_good.json").is_file()


def test_watch_continuous_polling_and_interval_validation(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "watch_loop"
    jobs_dir.mkdir(parents=True)
    settings = _make_settings(tmp_path)
    analyze_res, renders = _sample_analyze_and_renders(tmp_path)

    with pytest.raises(ValueError, match="--interval"):
        with patch("cli.load_settings", return_value=settings):
            cli.main(["watch", str(jobs_dir), "--interval", "0"])

    sleep_calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        if len(sleep_calls) == 1:
            # Drop a second job during the watch loop.
            (jobs_dir / "second.json").write_text(
                json.dumps({"source": "https://youtu.be/two", "top_k": 1}),
                encoding="utf-8",
            )
            return
        raise KeyboardInterrupt

    (jobs_dir / "first.json").write_text(
        json.dumps({"source": "https://youtu.be/one", "top_k": 1}),
        encoding="utf-8",
    )

    with (
        patch("cli.load_settings", return_value=settings),
        patch("cli.analyze", return_value=analyze_res) as m_analyze,
        patch("cli.render_selected", return_value=renders[:1]),
        patch("cli.time.sleep", side_effect=fake_sleep),
    ):
        rc = cli.main(["watch", str(jobs_dir), "--interval", "2.0"])

    assert rc == 0
    assert sleep_calls == [2.0, 2.0]
    assert m_analyze.call_count == 2
    assert (jobs_dir / "done" / "first.json").is_file()
    assert (jobs_dir / "done" / "second.json").is_file()
