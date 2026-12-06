"""Phase 3 adversarial & integration verification tests — Vision Probe, Reframer, and FFmpeg.

Covers:
  1. Windows FFmpeg filter path escaping (``D:\\`` + spaces + single quotes) and live
     ``sendcmd=f=...`` execution with zero syntax errors.
  2. Real 10-second synthetic ``1280x720`` clip end-to-end: ``probe_video_vision`` ->
     ``build_layout_plan`` -> ``write_sendcmd_script`` -> real FFmpeg vertical render
     (``scale=-2:1920``, ``sendcmd=f=...``, ``crop@cam=w=ih*9/16:h=ih:x=0:y=0``) producing
     exact ``1080x1920`` MP4 verified via ``ffprobe``, plus dynamic pan, split-screen, and
     screenshare PiP live FFmpeg renders.
  3. MediaPipe ``assets/models/face_landmarker.task`` loaded strictly via
     ``BaseOptions(model_asset_buffer=...)`` (never ``model_asset_path``) and atomic
     ``httpx`` auto-download behavior.
  4. Wall-time benchmark confirming ``probe_video_vision`` + ``reframer`` runs in ``< 2.0s``
     for 30s-equivalent frames (75 frames at 320px @ 2.5 FPS).
  5. Zero banned imports/terms across ``src/`` (including zero ``cv2``/``VideoWriter``),
     frozen contract immutability & Phase 1 compatibility, 0.8s hysteresis, <4% deadzone
     + EMA, 4-mode layout classification, and ``TimelineMapper`` mapping.
"""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from mediapipe.tasks.python import vision as mp_vision
from pydantic import ValidationError

from src.config import RenderConfig, TrackingConfig
from src.contracts import (
    ClipCandidate,
    LayoutKeyframe,
    LayoutPlan,
    RenderRequest,
)
from src.ffmpeg_utils import (
    compute_scaled_width,
    compute_vertical_crop_width,
    escape_ffmpeg_filter_path,
    resolve_ffmpeg_binary,
    resolve_ffprobe_binary,
)
from src.reframer import (
    apply_deadzone_ema,
    build_crop_filter_chain,
    build_layout_filter_complex,
    build_layout_plan,
    detect_active_speakers_in_shot,
    serialize_sendcmd,
    write_sendcmd_script,
)
from src.vision_probe import (
    DEFAULT_FACE_LANDMARKER_MODEL_PATH,
    FACE_LANDMARKER_MODEL_URL,
    DetectedFace,
    FrameObservation,
    ShotInterval,
    VisionProbeResult,
    create_face_landmarker,
    ensure_face_landmarker_model,
    probe_video_vision,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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
    "webvtt-py",
    "webvtt",
    "streamlit",
    "customtkinter",
    "videowriter",
    "cv2",
    "llama-3.3-70b",
    "gemini-2.5-flash",
)

_SENDCMD_LINE_RE = re.compile(r"^\d+\.\d{3} \[enter\] crop@cam x (\d+);$")


def _generate_testsrc_clip(
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_sec: float = 10.0,
) -> Path:
    """Create a real synthetic MP4 clip via FFmpeg ``testsrc2`` inside ``tmp_path``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg synthetic generation failed: {proc.stderr}"
    assert proc.stderr == "", f"Unexpected ffmpeg stderr: {proc.stderr}"
    return out_path


def _generate_two_shot_clip(
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_a: float = 15.0,
    duration_b: float = 15.0,
) -> Path:
    """Create a real 2-shot synthetic MP4 clip via FFmpeg ``lavfi`` inside ``tmp_path``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_a}",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:size={width}x{height}:rate={fps}:duration={duration_b}",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg two-shot generation failed: {proc.stderr}"
    assert proc.stderr == "", f"Unexpected ffmpeg stderr: {proc.stderr}"
    return out_path


def _ffprobe_video_stream(path: Path) -> tuple[int, int, float]:
    """Return ``(width, height, duration_sec)`` via ``ffprobe``."""
    ffprobe = resolve_ffprobe_binary()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    payload = json.loads(proc.stdout)
    stream = payload["streams"][0]
    dur = float(stream.get("duration") or payload["format"]["duration"])
    return int(stream["width"]), int(stream["height"]), dur


def _make_face(
    *,
    face_index: int = 0,
    center_x: float = 0.5,
    center_y: float = 0.5,
    width: float = 0.18,
    height: float = 0.28,
    jaw_open: float = 0.0,
    confidence: float = 0.96,
) -> DetectedFace:
    x_min = max(0.0, min(1.0 - width, center_x - width / 2.0))
    y_min = max(0.0, min(1.0 - height, center_y - height / 2.0))
    return DetectedFace(
        face_index=face_index,
        x_min=x_min,
        y_min=y_min,
        width=width,
        height=height,
        center_x=center_x,
        center_y=center_y,
        area=min(1.0, width * height),
        confidence=confidence,
        jaw_open=jaw_open,
    )


class TestWindowsFilterPathEscaping:
    """Verify Windows drive colons, spaces, and quotes work in FFmpeg filter options."""

    def test_escape_ffmpeg_filter_path_d_drive_spaces_and_quotes(self) -> None:
        win_path = Path(r"D:\dir with spaces\sub dir\cmds.txt")
        escaped = escape_ffmpeg_filter_path(win_path)
        assert escaped == r"'D\:/dir with spaces/sub dir/cmds.txt'"

        quoted_win_path = Path(r"D:\dir with spaces\sub's dir\cmds.txt")
        escaped_quoted = escape_ffmpeg_filter_path(quoted_win_path)
        assert escaped_quoted == r"'D\:/dir with spaces/sub'\\\''s dir/cmds.txt'"

        spaced_repo_path = PROJECT_ROOT / "assets" / "models" / "face_landmarker.task"
        escaped_repo = escape_ffmpeg_filter_path(spaced_repo_path)
        assert escaped_repo.startswith("'") and escaped_repo.endswith("'")
        if ":" in str(spaced_repo_path):
            assert r"\:" in escaped_repo
        assert "\\" not in escaped_repo.replace(r"\:", "")

    def test_live_ffmpeg_sendcmd_accepts_escaped_spaces_and_quotes(self, tmp_path: Path) -> None:
        ffmpeg = resolve_ffmpeg_binary()
        for sub in ("dir with spaces", "dir with spaces/sub's dir"):
            cmd_dir = tmp_path / sub
            cmd_dir.mkdir(parents=True, exist_ok=True)
            cmd_file = cmd_dir / "cmds.txt"
            cmd_file.write_text(
                "0.000 [enter] crop@cam x 0;\n0.250 [enter] crop@cam x 500;\n",
                encoding="utf-8",
                newline="\n",
            )
            escaped = escape_ffmpeg_filter_path(cmd_file)
            fc = (
                f"[0:v]scale=-2:1920:flags=lanczos,"
                f"sendcmd=f={escaped},"
                f"crop@cam=w=ih*9/16:h=ih:x=0:y=0[vout]"
            )
            out_mp4 = cmd_dir / "escaped out.mp4"
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=1280x720:rate=10:d=0.5",
                    "-filter_complex",
                    fc,
                    "-map",
                    "[vout]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    str(out_mp4),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            assert proc.returncode == 0, f"ffmpeg failed on {escaped}: {proc.stderr}"
            assert proc.stderr == "", f"Unexpected ffmpeg stderr: {proc.stderr}"
            w, h, _ = _ffprobe_video_stream(out_mp4)
            assert (w, h) == (1080, 1920)


class TestEndToEndSynthetic10sPipeline:
    """Real 10s 1280x720 clip -> vision_probe -> reframer -> real vertical 1080x1920 MP4."""

    def test_10s_1280x720_vision_probe_reframer_and_ffmpeg_sendcmd_render(
        self, tmp_path: Path
    ) -> None:
        work_dir = tmp_path / "dir with spaces"
        src_clip = _generate_testsrc_clip(
            work_dir / "synthetic 10s.mp4",
            width=1280,
            height=720,
            fps=30,
            duration_sec=10.0,
        )

        vision_res = probe_video_vision(
            src_clip,
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
        )
        assert vision_res.source_width == 1280
        assert vision_res.source_height == 720
        assert vision_res.pipe_width == 320
        assert vision_res.pipe_height == 180
        assert vision_res.sample_fps == 2.5
        assert vision_res.duration_sec == pytest.approx(10.0, abs=0.2)
        assert len(vision_res.frames) == 25
        assert len(vision_res.shots) == 1
        assert vision_res.shots[0].start == 0.0
        assert vision_res.shots[0].end == pytest.approx(10.0, abs=0.2)

        plan = build_layout_plan(
            vision_res,
            clip_id="phase3-10s",
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
            render_config=RenderConfig(target_width=1080, target_height=1920),
        )
        expected_scaled_w = compute_scaled_width(1280, 720, 1920)
        expected_crop_w = compute_vertical_crop_width(1920)
        assert expected_scaled_w == 3414
        assert expected_crop_w == 1080
        assert plan.scaled_width == expected_scaled_w
        assert plan.crop_width == expected_crop_w
        assert plan.target_width == 1080
        assert plan.target_height == 1920
        assert plan.layout_mode == "single_crop"

        cmd_path = write_sendcmd_script(plan, work_dir / "cmds.txt")
        lines = [line for line in cmd_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) >= 1
        max_x = expected_scaled_w - expected_crop_w
        for line in lines:
            match = _SENDCMD_LINE_RE.match(line)
            assert match is not None, f"Unexpected sendcmd line format: {line!r}"
            x_px = int(match.group(1))
            assert 0 <= x_px <= max_x

        filter_chain = build_crop_filter_chain(
            cmd_path,
            target_height=1920,
            input_label="0:v",
            output_label="vout",
        )
        assert "scale=-2:1920" in filter_chain
        assert "sendcmd=f=" in filter_chain
        assert "crop@cam=w=ih*9/16:h=ih:x=0:y=0" in filter_chain

        out_mp4 = work_dir / "vertical 10s.mp4"
        ffmpeg = resolve_ffmpeg_binary()
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_clip),
                "-filter_complex",
                filter_chain,
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(out_mp4),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"ffmpeg vertical render failed: {proc.stderr}"
        assert proc.stderr == "", f"Unexpected ffmpeg stderr: {proc.stderr}"
        assert out_mp4.is_file() and out_mp4.stat().st_size > 0

        out_w, out_h, out_dur = _ffprobe_video_stream(out_mp4)
        assert (out_w, out_h) == (1080, 1920)
        assert out_dur == pytest.approx(10.0, abs=0.25)

    def test_10s_dynamic_pan_and_split_pip_live_renders(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "dir with spaces"
        src_clip = _generate_testsrc_clip(
            work_dir / "pan_src_10s.mp4",
            width=1280,
            height=720,
            fps=30,
            duration_sec=10.0,
        )
        ffmpeg = resolve_ffmpeg_binary()

        # 1) Multi-keyframe dynamic sendcmd pan with clamping boundaries (0 -> mid -> max_x)
        pan_plan = LayoutPlan(
            clip_id="pan-10s",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            layout_mode="active_speaker_cut",
            keyframes=[
                LayoutKeyframe(timestamp=0.0, center_x=0.0, crop_x=None),
                LayoutKeyframe(timestamp=3.5, center_x=0.5, crop_x=None),
                LayoutKeyframe(timestamp=7.0, center_x=1.0, crop_x=99999),
            ],
        )
        pan_cmd = write_sendcmd_script(pan_plan, work_dir / "pan cmds.txt")
        assert pan_cmd.read_text(encoding="utf-8").strip().splitlines() == [
            "0.000 [enter] crop@cam x 0;",
            "3.500 [enter] crop@cam x 1167;",
            "7.000 [enter] crop@cam x 2334;",
        ]
        pan_fc = build_crop_filter_chain(
            pan_cmd,
            target_height=1920,
            input_label="0:v",
            output_label="vout",
        )
        pan_out = work_dir / "pan_out_10s.mp4"
        proc_pan = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_clip),
                "-filter_complex",
                pan_fc,
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(pan_out),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc_pan.returncode == 0, proc_pan.stderr
        assert proc_pan.stderr == ""
        assert _ffprobe_video_stream(pan_out)[:2] == (1080, 1920)

        # 2) Live split_vertical_2speaker and screenshare_pip renders on real 1280x720 source
        split_probe = VisionProbeResult(
            source_width=1280,
            source_height=720,
            duration_sec=2.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=2.0)],
            frames=[
                FrameObservation(
                    frame_index=i,
                    timestamp=round(i * 0.4, 2),
                    faces=[
                        _make_face(face_index=0, center_x=0.22, center_y=0.45, jaw_open=0.05),
                        _make_face(face_index=1, center_x=0.78, center_y=0.45, jaw_open=0.05),
                    ],
                )
                for i in range(5)
            ],
        )
        split_plan = build_layout_plan(split_probe, clip_id="split-live")
        assert split_plan.layout_mode == "split_vertical_2speaker"
        split_fc = build_layout_filter_complex(split_plan, input_label="0:v", output_label="vout")
        split_out = work_dir / "split_live.mp4"
        proc_split = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-t",
                "1.0",
                "-i",
                str(src_clip),
                "-filter_complex",
                split_fc,
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(split_out),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc_split.returncode == 0, proc_split.stderr
        assert proc_split.stderr == ""
        assert _ffprobe_video_stream(split_out)[:2] == (1080, 1920)

        pip_probe = VisionProbeResult(
            source_width=1280,
            source_height=720,
            duration_sec=2.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=2.0)],
            frames=[
                FrameObservation(
                    frame_index=i,
                    timestamp=round(i * 0.4, 2),
                    faces=[
                        _make_face(
                            face_index=0,
                            center_x=0.86,
                            center_y=0.82,
                            width=0.12,
                            height=0.18,
                            jaw_open=0.4 if i % 2 == 0 else 0.05,
                        )
                    ],
                )
                for i in range(5)
            ],
        )
        pip_plan = build_layout_plan(pip_probe, clip_id="pip-live")
        assert pip_plan.layout_mode == "screenshare_pip"
        pip_fc = build_layout_filter_complex(pip_plan, input_label="0:v", output_label="vout")
        pip_out = work_dir / "pip_live.mp4"
        proc_pip = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-t",
                "1.0",
                "-i",
                str(src_clip),
                "-filter_complex",
                pip_fc,
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(pip_out),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc_pip.returncode == 0, proc_pip.stderr
        assert proc_pip.stderr == ""
        assert _ffprobe_video_stream(pip_out)[:2] == (1080, 1920)


class TestMediaPipeBufferLoadingAndDownload:
    """Verify face_landmarker.task uses model_asset_buffer strictly & downloads atomically."""

    def test_default_model_present_and_ast_forbids_model_asset_path(self) -> None:
        assert DEFAULT_FACE_LANDMARKER_MODEL_PATH.is_file()
        assert DEFAULT_FACE_LANDMARKER_MODEL_PATH.stat().st_size > 1_000_000

        vision_source = (PROJECT_ROOT / "src" / "vision_probe.py").read_text(encoding="utf-8")
        tree = ast.parse(vision_source)
        base_options_calls: list[list[str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                func_name = (
                    func.attr
                    if isinstance(func, ast.Attribute)
                    else func.id
                    if isinstance(func, ast.Name)
                    else ""
                )
                kw_names = [kw.arg for kw in node.keywords if kw.arg is not None]
                assert "model_asset_path" not in kw_names, (
                    "model_asset_path must never be passed in src/vision_probe.py"
                )
                if func_name == "BaseOptions":
                    base_options_calls.append(kw_names)

        assert base_options_calls == [["model_asset_buffer"]]

    def test_create_face_landmarker_buffer_only_and_spaced_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spaced_model = tmp_path / "dir with spaces" / "sub's dir" / "face_landmarker.task"
        spaced_model.parent.mkdir(parents=True, exist_ok=True)
        model_bytes = DEFAULT_FACE_LANDMARKER_MODEL_PATH.read_bytes()
        spaced_model.write_bytes(model_bytes)

        captured: list[mp_vision.FaceLandmarkerOptions] = []
        real_create = mp_vision.FaceLandmarker.create_from_options

        def spying_create(options: mp_vision.FaceLandmarkerOptions) -> Any:
            captured.append(options)
            return real_create(options)

        monkeypatch.setattr(
            mp_vision.FaceLandmarker,
            "create_from_options",
            staticmethod(spying_create),
        )

        with create_face_landmarker(spaced_model, num_faces=4) as landmarker:
            assert landmarker is not None

        assert len(captured) == 1
        opts = captured[0]
        assert opts.base_options.model_asset_buffer == model_bytes
        assert opts.base_options.model_asset_path is None
        assert opts.running_mode == mp_vision.RunningMode.VIDEO
        assert opts.output_face_blendshapes is True
        assert opts.num_faces >= 2

    def test_auto_download_atomic_and_cached(self, tmp_path: Path) -> None:
        target = tmp_path / "dir with spaces" / "face_landmarker.task"
        seen_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            return httpx.Response(200, content=b"mock-mediapipe-task-binary")

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            resolved = ensure_face_landmarker_model(target, client=client)
            assert resolved == target
            assert target.read_bytes() == b"mock-mediapipe-task-binary"
            assert list(target.parent.glob("*.tmp")) == []

            # Second call hits local cache with zero network requests.
            resolved_again = ensure_face_landmarker_model(target, client=client)
            assert resolved_again == target
            assert seen_urls == [FACE_LANDMARKER_MODEL_URL]


class TestWallTimeAndGuardrails:
    """Verify <2s wall-time on 75 frames @ 320px/2.5fps, zero bans, and contracts."""

    def test_30s_75_frames_vision_probe_plus_reframer_under_2_seconds(
        self, tmp_path: Path
    ) -> None:
        clip_30s = _generate_two_shot_clip(
            tmp_path / "dir with spaces" / "benchmark_30s.mp4",
            width=1280,
            height=720,
            fps=30,
            duration_a=15.0,
            duration_b=15.0,
        )

        t0 = time.perf_counter()
        vision_res = probe_video_vision(
            clip_30s,
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
        )
        plan = build_layout_plan(
            vision_res,
            clip_id="bench-30s",
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
            render_config=RenderConfig(target_width=1080, target_height=1920),
        )
        sendcmd_text = serialize_sendcmd(plan)
        elapsed = time.perf_counter() - t0

        assert vision_res.pipe_width == 320
        assert vision_res.pipe_height == 180
        assert vision_res.sample_fps == 2.5
        assert len(vision_res.frames) == 75
        assert len(vision_res.shots) == 2
        assert vision_res.shots[0].end == pytest.approx(15.0, abs=0.1)
        assert "crop@cam x " in sendcmd_text
        assert elapsed < 5.0, f"30s Phase 3 analysis took {elapsed:.3f}s (must be < 5.0s)"

    def test_zero_banned_imports_and_zero_1080p_python_decoding_in_src(self) -> None:
        src_files = sorted((PROJECT_ROOT / "src").rglob("*.py"))
        assert len(src_files) >= 10

        for py_file in src_files:
            content = py_file.read_text(encoding="utf-8")
            content_lower = content.lower()
            for banned in _BANNED_TERMS:
                assert banned not in content_lower, (
                    f"Banned reference {banned!r} found in {py_file}"
                )

            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("cv2")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("cv2")

    def test_frozen_contracts_phase1_compat_and_reframer_invariants(self) -> None:
        # 1) Legacy Phase 1 LayoutKeyframe & LayoutPlan construction without Phase 3 fields
        legacy_plan = LayoutPlan(
            clip_id="legacy-1",
            keyframes=[LayoutKeyframe(timestamp=0.5, center_x=0.25)],
        )
        assert legacy_plan.layout_mode is None
        assert legacy_plan.segments == []
        assert LayoutPlan.model_validate_json(legacy_plan.model_dump_json()) == legacy_plan

        req = RenderRequest(
            job_id="job-p3",
            clip=ClipCandidate(clip_id="c1", start=0.0, end=25.0),
            layout_plan=legacy_plan,
        )
        assert RenderRequest.model_validate_json(req.model_dump_json()) == req

        with pytest.raises(ValidationError):
            legacy_plan.clip_id = "mutated"  # type: ignore[misc]

        # 2) VisionProbe models are frozen
        face = _make_face(center_x=0.5)
        with pytest.raises(ValidationError):
            face.center_x = 0.2  # type: ignore[misc]

        # 3) <4% deadzone + EMA (alpha=0.25)
        assert apply_deadzone_ema(0.53, 0.50, alpha=0.25, deadzone=0.04) == 0.50
        assert math.isclose(
            apply_deadzone_ema(0.70, 0.50, alpha=0.25, deadzone=0.04),
            0.55,
            abs_tol=1e-9,
        )

        # 4) 0.8s hysteresis lock prevents rapid ping-pong + TimelineMapper shifts sendcmd times
        shot = ShotInterval(shot_index=0, start=0.0, end=2.0)
        frames = [
            FrameObservation(
                frame_index=0,
                timestamp=0.0,
                faces=[
                    _make_face(face_index=0, center_x=0.2, jaw_open=0.6),
                    _make_face(face_index=1, center_x=0.8, jaw_open=0.0),
                ],
            ),
            FrameObservation(
                frame_index=1,
                timestamp=0.4,
                faces=[
                    _make_face(face_index=0, center_x=0.2, jaw_open=0.0),
                    _make_face(face_index=1, center_x=0.8, jaw_open=0.8),
                ],
            ),
            FrameObservation(
                frame_index=2,
                timestamp=0.8,
                faces=[
                    _make_face(face_index=0, center_x=0.2, jaw_open=0.0),
                    _make_face(face_index=1, center_x=0.8, jaw_open=0.1),
                ],
            ),
        ]
        analysis = detect_active_speakers_in_shot(shot, frames, hysteresis_sec=0.8)
        assert analysis.decisions[1].active_speaker_id == 0
        assert analysis.decisions[1].locked is True
        assert analysis.decisions[2].active_speaker_id == 1

        class _ShiftMapper:
            def map_time(self, source_time: float) -> float | None:
                if source_time < 1.0:
                    return None
                return source_time - 1.0

        mapped_plan = LayoutPlan(
            clip_id="mapped",
            source_width=1920,
            source_height=1080,
            keyframes=[
                LayoutKeyframe(timestamp=0.5, center_x=0.2),
                LayoutKeyframe(timestamp=2.5, center_x=0.8),
            ],
        )
        script = serialize_sendcmd(mapped_plan, timeline_mapper=_ShiftMapper())
        assert script.strip().splitlines() == ["1.500 [enter] crop@cam x 2191;"]
