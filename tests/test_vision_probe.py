"""Unit and integration tests for src.vision_probe."""

from __future__ import annotations

import io
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import mediapipe as mp
import pytest
from mediapipe.tasks.python import vision as mp_vision
from pydantic import ValidationError

from src.config import TrackingConfig
from src.vision_probe import (
    DEFAULT_FACE_LANDMARKER_MODEL_PATH,
    FACE_LANDMARKER_MODEL_URL,
    DetectedFace,
    FrameObservation,
    ShotBoundary,
    ShotInterval,
    VisionProbeError,
    VisionProbeResult,
    build_shot_intervals,
    clear_mediapipe_cache,
    compute_scaled_height,
    create_face_landmarker,
    detect_shots,
    ensure_face_landmarker_model,
    extract_faces_from_result,
    parse_showinfo_pts_times,
    probe_video_metadata,
    probe_video_vision,
)


def _make_synthetic_video(
    out_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    duration_a: float = 2.0,
    duration_b: float = 2.0,
) -> Path:
    """Create a real multi-shot synthetic MP4 via FFmpeg lavfi in tmp_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate=30:duration={duration_a}",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:size={width}x{height}:rate=30:duration={duration_b}",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(out_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return out_path


class _ChunkedBinaryPipe(io.BytesIO):
    """Stream yielding small chunks to verify exact-frame assembly without short-read bugs."""

    def __init__(self, data: bytes, max_read: int = 4096) -> None:
        super().__init__(data)
        self._max_read = max_read

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            return super().read()
        return super().read(min(size, self._max_read))

    def readinto(self, b: Any) -> int:
        chunk = self.read(len(b))
        n = len(chunk)
        b[:n] = chunk
        return n


class TestContractsAndMath:
    """Validate immutable schema bounds, shot partitioning, and even-height math."""

    def test_models_are_frozen_and_validated(self) -> None:
        face = DetectedFace(
            face_index=0,
            x_min=0.2,
            y_min=0.1,
            width=0.3,
            height=0.4,
            center_x=0.35,
            center_y=0.3,
            area=0.12,
            confidence=0.95,
            jaw_open=0.42,
        )
        assert face.x_max == pytest.approx(0.5)
        assert face.y_max == pytest.approx(0.5)
        with pytest.raises(ValidationError):
            face.jaw_open = 0.9  # type: ignore[misc]

        shot = ShotInterval(shot_index=0, start=1.0, end=4.5)
        assert ShotBoundary is ShotInterval
        assert shot.duration == pytest.approx(3.5)
        with pytest.raises(ValidationError):
            ShotInterval(shot_index=0, start=5.0, end=2.0)

    def test_frames_in_shot_partitions_cleanly(self) -> None:
        shots = [
            ShotInterval(shot_index=0, start=0.0, end=1.0),
            ShotInterval(shot_index=1, start=1.0, end=2.0),
        ]
        frames = [
            FrameObservation(frame_index=0, timestamp=0.0),
            FrameObservation(frame_index=1, timestamp=0.4),
            FrameObservation(frame_index=2, timestamp=1.0),
            FrameObservation(frame_index=3, timestamp=2.0),
        ]
        res = VisionProbeResult(
            source_path="clip.mp4",
            source_width=1280,
            source_height=720,
            duration_sec=2.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=shots,
            frames=frames,
        )
        assert [f.frame_index for f in res.frames_in_shot(shots[0])] == [0, 1]
        assert [f.frame_index for f in res.frames_in_shot(shots[1])] == [2, 3]

    @pytest.mark.parametrize(
        ("src_w", "src_h", "pipe_w", "expected_h"),
        [
            (1920, 1080, 320, 180),
            (1280, 720, 320, 180),
            (1080, 1920, 320, 568),
            (854, 480, 320, 180),
            (1000, 2, 320, 2),
        ],
    )
    def test_compute_scaled_height_even_and_ge_2(
        self, src_w: int, src_h: int, pipe_w: int, expected_h: int
    ) -> None:
        scaled_h = compute_scaled_height(src_w, src_h, pipe_w)
        assert scaled_h == expected_h
        assert scaled_h >= 2
        assert scaled_h % 2 == 0

    def test_compute_scaled_height_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            compute_scaled_height(0, 720, 320)
        with pytest.raises(ValueError):
            compute_scaled_height(1280, 720, 0)


class TestShotBoundariesAndMetadata:
    """Verify showinfo parsing, shot interval construction, and ffprobe parsing."""

    def test_parse_showinfo_pts_times_sorted_and_filtered(self) -> None:
        stderr = (
            "[Parsed_showinfo_1 @ 000] n: 0 pts: 90000 pts_time:6.800 duration:10\n"
            "[Parsed_showinfo_1 @ 000] n: 1 pts: N/A pts_time:N/A duration:10\n"
            "[Parsed_showinfo_1 @ 000] n: 2 pts: 36000 pts_time:2.4   duration:10\n"
            "[Parsed_showinfo_1 @ 000] n: 3 pts: -10 pts_time:-0.5 duration:10\n"
        )
        assert parse_showinfo_pts_times(stderr) == [2.4, 6.8]

    def test_build_shot_intervals_deduplicates_and_covers_duration(self) -> None:
        assert build_shot_intervals([], 10.0) == [
            ShotInterval(shot_index=0, start=0.0, end=10.0)
        ]
        assert build_shot_intervals([0.0, 2.4, 2.40001, 6.8, 10.0], 10.0) == [
            ShotInterval(shot_index=0, start=0.0, end=2.4),
            ShotInterval(shot_index=1, start=2.4, end=6.8),
            ShotInterval(shot_index=2, start=6.8, end=10.0),
        ]
        assert build_shot_intervals([1.0], 0.0) == []

    def test_detect_shots_mocked_ffmpeg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = tmp_path / "sample.mp4"
        video.write_bytes(b"fake")
        recorded_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            recorded_cmds.append(cmd)
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr="[Parsed_showinfo_1] n:0 pts_time:3.250\n",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)
        shots = detect_shots(video, scene_threshold=0.3, duration_sec=8.0, ffmpeg_bin="ffmpeg")

        assert len(recorded_cmds) == 1
        cmd = recorded_cmds[0]
        assert "info" in cmd
        assert any("select='gt(scene,0.3)',showinfo" in arg for arg in cmd)
        assert shots == [
            ShotInterval(shot_index=0, start=0.0, end=3.25),
            ShotInterval(shot_index=1, start=3.25, end=8.0),
        ]

    def test_detect_shots_real_ffmpeg(self, tmp_path: Path) -> None:
        video = _make_synthetic_video(tmp_path / "two shots.mp4", duration_a=2.0, duration_b=2.0)
        shots = detect_shots(video, scene_threshold=0.3)
        assert len(shots) == 2
        assert shots[0].start == pytest.approx(0.0)
        assert shots[0].end == pytest.approx(2.0, abs=0.1)
        assert shots[1].start == pytest.approx(shots[0].end)
        assert shots[1].end == pytest.approx(4.0, abs=0.1)

    def test_probe_video_metadata_rotation_and_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = tmp_path / "portrait.mp4"
        video.write_bytes(b"fake")

        payload = {
            "streams": [
                {
                    "width": 1920,
                    "height": 1080,
                    "duration": "12.5",
                    "side_data_list": [{"rotation": -90}],
                }
            ],
            "format": {"duration": "12.5"},
        }

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
            )

        monkeypatch.setattr(subprocess, "run", fake_run)
        w, h, dur = probe_video_metadata(video, ffprobe_bin="ffprobe")
        assert (w, h, dur) == (1080, 1920, 12.5)

        def fail_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="boom")

        monkeypatch.setattr(subprocess, "run", fail_run)
        with pytest.raises(VisionProbeError, match="ffprobe failed"):
            probe_video_metadata(video, ffprobe_bin="ffprobe")

    def test_detect_shots_invalid_threshold_and_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            detect_shots(tmp_path / "missing.mp4")

        video = tmp_path / "empty.mp4"
        video.write_bytes(b"fake")
        with pytest.raises(ValueError, match="scene_threshold"):
            detect_shots(video, scene_threshold=1.5)


class TestModelDownloadAndBufferLoading:
    """Verify atomic httpx model auto-download and Windows model_asset_buffer loading."""

    def test_ensure_model_atomic_download_and_cache(self, tmp_path: Path) -> None:
        model_path = tmp_path / "dir with spaces" / "face_landmarker.task"
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            return httpx.Response(200, content=b"fake-tflite-task-bytes")

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            resolved = ensure_face_landmarker_model(model_path, client=client)
            assert resolved == model_path
            assert model_path.read_bytes() == b"fake-tflite-task-bytes"
            assert list(model_path.parent.glob("*.tmp")) == []

            # Second call uses cached file without HTTP requests.
            resolved_cached = ensure_face_landmarker_model(model_path, client=client)
            assert resolved_cached == model_path
            assert calls == [FACE_LANDMARKER_MODEL_URL]

    def test_ensure_model_rejects_empty_response_and_cleans_tmp(self, tmp_path: Path) -> None:
        model_path = tmp_path / "models" / "face_landmarker.task"

        def empty_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"")

        with httpx.Client(transport=httpx.MockTransport(empty_handler)) as client:
            with pytest.raises(VisionProbeError, match="Downloaded empty MediaPipe model"):
                ensure_face_landmarker_model(model_path, client=client)

        assert not model_path.exists()
        assert list(model_path.parent.glob("*.tmp")) == []

    def test_ensure_model_cleans_temp_file_on_http_error(self, tmp_path: Path) -> None:
        model_path = tmp_path / "models" / "face_landmarker.task"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, content=b"unavailable")

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(VisionProbeError, match="Failed to download"):
                ensure_face_landmarker_model(model_path, client=client)

        assert not model_path.exists()
        assert not model_path.parent.exists() or list(model_path.parent.glob("*.tmp")) == []

    def test_create_face_landmarker_uses_model_asset_buffer_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model_path = tmp_path / "path with spaces" / "face_landmarker.task"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_bytes = b"binary-model-payload"
        model_path.write_bytes(model_bytes)

        captured: dict[str, Any] = {}

        def fake_create_from_options(options: mp_vision.FaceLandmarkerOptions) -> str:
            captured["options"] = options
            return "fake-landmarker"

        monkeypatch.setattr(
            mp_vision.FaceLandmarker,
            "create_from_options",
            staticmethod(fake_create_from_options),
        )

        handle = create_face_landmarker(model_path, num_faces=4)
        assert handle == "fake-landmarker"
        opts: mp_vision.FaceLandmarkerOptions = captured["options"]
        assert opts.base_options.model_asset_buffer == model_bytes
        assert opts.base_options.model_asset_path is None
        assert opts.running_mode == mp_vision.RunningMode.VIDEO
        assert opts.output_face_blendshapes is True
        assert opts.num_faces == 4

    def test_create_face_landmarker_loads_real_model_from_path_with_spaces(
        self, tmp_path: Path
    ) -> None:
        assert DEFAULT_FACE_LANDMARKER_MODEL_PATH.is_file()
        spaced_model = tmp_path / "dir with spaces" / "sub dir" / "face_landmarker.task"
        spaced_model.parent.mkdir(parents=True, exist_ok=True)
        spaced_model.write_bytes(DEFAULT_FACE_LANDMARKER_MODEL_PATH.read_bytes())

        with create_face_landmarker(spaced_model, num_faces=4) as landmarker:
            assert landmarker is not None


class TestFaceExtractionAndPipeFraming:
    """Verify bbox clamping, jawOpen extraction, and 320px rgb24 FFmpeg piping."""

    def test_extract_faces_clamps_bbox_and_extracts_jaw_open(self) -> None:
        lm_face_0 = [
            SimpleNamespace(x=-0.05, y=0.10, presence=0.90, visibility=None),
            SimpleNamespace(x=0.35, y=1.08, presence=0.80, visibility=None),
        ]
        lm_face_1 = [
            SimpleNamespace(x=0.60, y=0.20, presence=None, visibility=None),
            SimpleNamespace(x=0.80, y=0.60, presence=None, visibility=None),
        ]
        bs_face_0 = [
            SimpleNamespace(category_name="_neutral", score=0.1),
            SimpleNamespace(category_name="jawOpen", score=0.78),
        ]
        bs_face_1 = [
            SimpleNamespace(category_name="jawOpen", score=1.25),
        ]
        fake_result = SimpleNamespace(
            face_landmarks=[lm_face_0, lm_face_1],
            face_blendshapes=[bs_face_0, bs_face_1],
        )

        faces = extract_faces_from_result(fake_result)
        assert len(faces) == 2

        f0 = faces[0]
        assert f0.face_index == 0
        assert f0.x_min == pytest.approx(0.0)
        assert f0.y_min == pytest.approx(0.10)
        assert f0.width == pytest.approx(0.35)
        assert f0.height == pytest.approx(0.90)
        assert f0.center_x == pytest.approx(0.175)
        assert f0.center_y == pytest.approx(0.55)
        assert f0.area == pytest.approx(0.315)
        assert f0.confidence == pytest.approx(0.85)
        assert f0.jaw_open == pytest.approx(0.78)

        f1 = faces[1]
        assert f1.face_index == 1
        assert f1.confidence == pytest.approx(1.0)
        assert f1.jaw_open == pytest.approx(1.0)

    def test_probe_video_vision_pipes_320px_rgb24_and_maps_observations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = tmp_path / "dir with spaces" / "interview.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"video-bytes")

        monkeypatch.setattr(
            "src.vision_probe.probe_video_metadata",
            lambda _path, ffprobe_bin=None: (1280, 720, 2.0),
        )

        clear_mediapipe_cache()
        frame_w, frame_h = 320, 180
        frame_bytes = frame_w * frame_h * 3
        # Frame 0-1 dark (10), Frame 2-4 bright (220) -> real shot cut at frame 2 (0.8s).
        pixel_vals = [10, 12, 220, 222, 224]
        raw_stream = b"".join(bytes([val]) * frame_bytes for val in pixel_vals)

        seen_calls: list[tuple[tuple[int, ...], mp.ImageFormat, int]] = []
        closed_flag = {"closed": False}

        class _FakeLandmarker:
            def __enter__(self) -> _FakeLandmarker:
                return self

            def __exit__(self, *_: Any) -> None:
                closed_flag["closed"] = True

            def close(self) -> None:
                closed_flag["closed"] = True

            def detect_for_video(self, image: mp.Image, timestamp_ms: int) -> Any:
                arr = image.numpy_view()
                seen_calls.append((tuple(arr.shape), image.image_format, timestamp_ms))
                jaw = 0.65 if timestamp_ms >= 800 else 0.05
                return SimpleNamespace(
                    face_landmarks=[
                        [
                            SimpleNamespace(x=0.2, y=0.2, presence=0.9, visibility=None),
                            SimpleNamespace(x=0.4, y=0.5, presence=0.9, visibility=None),
                        ]
                    ],
                    face_blendshapes=[[SimpleNamespace(category_name="jawOpen", score=jaw)]],
                )

        create_count = {"n": 0}

        def _fake_create(*args: Any, **kwargs: Any) -> _FakeLandmarker:
            create_count["n"] += 1
            return _FakeLandmarker()

        monkeypatch.setattr("src.vision_probe.create_face_landmarker", _fake_create)

        recorded_cmds: list[list[str]] = []

        class _FakePopen:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                recorded_cmds.append(cmd)
                self.stdout = _ChunkedBinaryPipe(raw_stream, max_read=7777)
                self.stderr = io.BytesIO(b"")
                self.returncode = 0

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

            def kill(self) -> None:
                self.returncode = -9

        monkeypatch.setattr(subprocess, "Popen", _FakePopen)

        result = probe_video_vision(
            video,
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
            ffmpeg_bin="ffmpeg",
        )

        # Cached across calls on same thread without closing.
        assert closed_flag["closed"] is False
        assert create_count["n"] == 1
        assert len(recorded_cmds) == 1
        cmd = recorded_cmds[0]
        assert "rawvideo" in cmd
        assert "rgb24" in cmd
        assert "pipe:1" in cmd
        assert "-filter_complex" not in cmd
        assert any("fps=2.5,scale=320:180" in arg for arg in cmd)
        assert not any("showinfo" in arg for arg in cmd)

        assert result.source_width == 1280
        assert result.source_height == 720
        assert result.pipe_width == 320
        assert result.pipe_height == 180
        assert result.sample_fps == 2.5
        assert result.shots == [
            ShotInterval(shot_index=0, start=0.0, end=0.8),
            ShotInterval(shot_index=1, start=0.8, end=2.0),
        ]
        assert len(result.frames) == 5
        assert [c[0] for c in seen_calls] == [(180, 320, 3)] * 5
        assert all(c[1] == mp.ImageFormat.SRGB for c in seen_calls)
        assert [c[2] for c in seen_calls] == [0, 400, 800, 1200, 1600]
        assert result.frames[0].timestamp == pytest.approx(0.0)
        assert result.frames[2].timestamp == pytest.approx(0.8)
        assert result.frames[0].faces[0].jaw_open == pytest.approx(0.05)
        assert result.frames[2].faces[0].jaw_open == pytest.approx(0.65)

        # Second call reuses cached landmarker with strictly increasing mp timestamps.
        probe_video_vision(
            video,
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
            ffmpeg_bin="ffmpeg",
        )
        assert create_count["n"] == 1
        assert seen_calls[5][2] > seen_calls[4][2]

        # clear_mediapipe_cache closes cached instance and forces recreation on next call.
        clear_mediapipe_cache()
        assert closed_flag["closed"] is True
        probe_video_vision(
            video,
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
            ffmpeg_bin="ffmpeg",
        )
        assert create_count["n"] == 2
        clear_mediapipe_cache()

    def test_probe_video_vision_raises_on_ffmpeg_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = tmp_path / "broken.mp4"
        video.write_bytes(b"bad")
        monkeypatch.setattr(
            "src.vision_probe.probe_video_metadata",
            lambda _path, ffprobe_bin=None: (1280, 720, 2.0),
        )

        class _DummyLandmarker:
            def __enter__(self) -> _DummyLandmarker:
                return self

            def __exit__(self, *_: Any) -> None:
                return None

        monkeypatch.setattr(
            "src.vision_probe.create_face_landmarker",
            lambda *args, **kwargs: _DummyLandmarker(),
        )

        class _FailPopen:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO(b"Invalid data found when processing input")
                self.returncode = 1

            def poll(self) -> int:
                return 1

            def wait(self) -> int:
                return 1

            def kill(self) -> None:
                return None

        clear_mediapipe_cache()
        monkeypatch.setattr(subprocess, "Popen", _FailPopen)
        with pytest.raises(VisionProbeError, match="ffmpeg vision probe failed"):
            probe_video_vision(video, ffmpeg_bin="ffmpeg")
        clear_mediapipe_cache()

    def test_extract_faces_handles_empty_and_missing_blendshapes(self) -> None:
        empty_res = SimpleNamespace(face_landmarks=[], face_blendshapes=[])
        assert extract_faces_from_result(empty_res) == []

        partial_res = SimpleNamespace(
            face_landmarks=[[SimpleNamespace(x=1.2, y=1.3, presence=None, visibility=None)]],
            face_blendshapes=[],
        )
        faces = extract_faces_from_result(partial_res)
        assert len(faces) == 1
        assert faces[0].x_min == 1.0
        assert faces[0].y_min == 1.0
        assert faces[0].width == 0.0
        assert faces[0].jaw_open == 0.0

    def test_probe_video_vision_zero_duration_derives_from_frames(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = tmp_path / "nodur.mp4"
        video.write_bytes(b"fake")
        monkeypatch.setattr(
            "src.vision_probe.probe_video_metadata",
            lambda _path, ffprobe_bin=None: (1280, 720, 0.0),
        )

        class _NoFaceLandmarker:
            def __enter__(self) -> _NoFaceLandmarker:
                return self

            def __exit__(self, *_: Any) -> None:
                return None

            def detect_for_video(self, image: mp.Image, timestamp_ms: int) -> Any:
                return SimpleNamespace(face_landmarks=[], face_blendshapes=[])

        monkeypatch.setattr(
            "src.vision_probe.create_face_landmarker",
            lambda *args, **kwargs: _NoFaceLandmarker(),
        )

        raw_stream = b"\x00" * (320 * 180 * 3 * 5)

        class _OkPopen:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                self.stdout = io.BytesIO(raw_stream)
                self.stderr = io.BytesIO(b"")
                self.returncode = 0

            def poll(self) -> int:
                return 0

            def wait(self) -> int:
                return 0

            def kill(self) -> None:
                return None

        clear_mediapipe_cache()
        monkeypatch.setattr(subprocess, "Popen", _OkPopen)
        result = probe_video_vision(video, ffmpeg_bin="ffmpeg")
        clear_mediapipe_cache()
        assert result.duration_sec == pytest.approx(2.0)
        assert result.shots == [ShotInterval(shot_index=0, start=0.0, end=2.0)]

    def test_probe_video_vision_real_ffmpeg_and_mediapipe_fast_wall_time(
        self, tmp_path: Path
    ) -> None:
        assert DEFAULT_FACE_LANDMARKER_MODEL_PATH.is_file()
        assert DEFAULT_FACE_LANDMARKER_MODEL_PATH.stat().st_size > 0

        video = _make_synthetic_video(
            tmp_path / "folder with spaces" / "real_30s.mp4",
            width=1280,
            height=720,
            duration_a=18.0,
            duration_b=12.0,
        )

        t0 = time.perf_counter()
        result = probe_video_vision(video)
        elapsed = time.perf_counter() - t0

        assert result.source_width == 1280
        assert result.source_height == 720
        assert result.pipe_width == 320
        assert result.pipe_height == 180
        assert result.sample_fps == 2.5
        assert result.duration_sec == pytest.approx(30.0, abs=0.2)
        assert len(result.frames) == 75
        assert len(result.shots) == 2
        assert result.shots[0].end == pytest.approx(18.0, abs=0.1)
        assert elapsed < 5.0, f"30s vision probe took {elapsed:.3f}s (must be < 5.0s)"

    def test_probe_video_vision_single_shot_zero_cuts_real_ffmpeg(
        self, tmp_path: Path
    ) -> None:
        video = tmp_path / "single shot" / "continuous.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=1280x720:rate=30:duration=4",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                str(video),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        result = probe_video_vision(video)
        assert result.source_width == 1280
        assert result.source_height == 720
        assert result.pipe_width == 320
        assert result.pipe_height == 180
        assert len(result.frames) == 10
        assert len(result.shots) == 1
        assert result.shots[0].start == pytest.approx(0.0)
        assert result.shots[0].end == pytest.approx(4.0, abs=0.2)
