"""Unit and live-FFmpeg tests for src.ffmpeg_utils and src.reframer."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import RenderConfig, TrackingConfig
from src.contracts import LayoutKeyframe, LayoutPlan
from src.ffmpeg_utils import (
    center_x_to_crop_x,
    clamp_crop_x,
    compute_scaled_height,
    compute_scaled_width,
    compute_vertical_crop_width,
    ensure_even,
    escape_ffmpeg_filter_path,
    resolve_binary,
    resolve_ffmpeg_binary,
    resolve_ffprobe_binary,
)
from src.reframer import (
    apply_deadzone_ema,
    build_crop_filter_chain,
    build_layout_filter_complex,
    build_layout_plan,
    classify_shot_layout,
    compute_rolling_jaw_variance,
    detect_active_speakers_in_shot,
    serialize_sendcmd,
    write_sendcmd_script,
)
from src.vision_probe import DetectedFace, FrameObservation, ShotInterval, VisionProbeResult


def _make_face(
    *,
    face_index: int = 0,
    center_x: float = 0.5,
    center_y: float = 0.5,
    width: float = 0.18,
    height: float = 0.28,
    jaw_open: float = 0.0,
    confidence: float = 0.98,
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


def _ffprobe_video_dims(path: Path) -> tuple[int, int]:
    ffprobe = resolve_ffprobe_binary()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    stream = json.loads(proc.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def _run_ffmpeg_lavfi_filter(
    filter_complex: str,
    out_path: Path,
    *,
    size: str = "1280x720",
    duration: float = 0.4,
) -> None:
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
            f"testsrc2=s={size}:r=10:d={duration}",
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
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
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg failed ({filter_complex}): {proc.stderr}"


class TestFFmpegUtils:
    """Tests for Windows filter path escaping, binary resolution, and crop math."""

    def test_escape_ffmpeg_filter_path_windows_patterns_and_validation(self) -> None:
        sample_d = Path(r"D:\dir with spaces\sub dir\cmds.txt")
        assert escape_ffmpeg_filter_path(sample_d) == r"'D\:/dir with spaces/sub dir/cmds.txt'"

        sample_quote = Path(r"D:\dir with spaces\sub's dir\cmds.txt")
        assert (
            escape_ffmpeg_filter_path(sample_quote)
            == r"'D\:/dir with spaces/sub'\\\''s dir/cmds.txt'"
        )

        with pytest.raises(ValueError):
            escape_ffmpeg_filter_path("   ")

    def test_escape_ffmpeg_filter_path_live_sendcmd_spaces_and_quotes(self, tmp_path: Path) -> None:
        for sub in ("sub dir", "sub's dir"):
            folder = tmp_path / "dir with spaces" / sub
            folder.mkdir(parents=True, exist_ok=True)
            cmd_file = folder / "crop cmds.txt"
            cmd_file.write_text(
                "0.000 [enter] crop@cam x 100;\n0.200 [enter] crop@cam x 200;\n",
                encoding="utf-8",
            )
            out_mp4 = folder / "out clip.mp4"
            fc = build_crop_filter_chain(
                cmd_file,
                target_height=720,
                input_label="0:v",
                output_label="vout",
            )
            _run_ffmpeg_lavfi_filter(fc, out_mp4, size="640x360", duration=0.4)
            w, h = _ffprobe_video_dims(out_mp4)
            assert h == 720
            assert w in (404, 405)

    def test_scale_minus2_matches_compute_scaled_width(self, tmp_path: Path) -> None:
        ffmpeg = resolve_ffmpeg_binary()
        for src_w, src_h, tgt_h in [(1920, 1080, 1920), (1280, 720, 1920), (640, 480, 1920)]:
            out_mp4 = tmp_path / f"scaled_{src_w}x{src_h}.mp4"
            subprocess.run(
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
                    f"color=c=black:s={src_w}x{src_h}:r=5:d=0.2",
                    "-vf",
                    f"scale=-2:{tgt_h}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-frames:v",
                    "1",
                    str(out_mp4),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            w, h = _ffprobe_video_dims(out_mp4)
            assert w == compute_scaled_width(src_w, src_h, tgt_h)
            assert h == tgt_h

    def test_escape_ffmpeg_filter_path_live_ass_and_fontsdir(self, tmp_path: Path) -> None:
        folder = tmp_path / "dir with spaces" / "subs dir"
        fonts_dir = folder / "fonts dir"
        fonts_dir.mkdir(parents=True, exist_ok=True)
        ass_path = folder / "captions test.ass"
        ass_path.write_text(
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            "PlayResX: 1080\n"
            "PlayResY: 1920\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
            "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
            "MarginV, Encoding\n"
            "Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
            "0,0,0,0,100,100,0,0,1,2,0,2,60,60,420,1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:00.00,0:00:00.40,Default,,0,0,0,,Hello\n",
            encoding="utf-8",
        )
        fc = (
            f"[0:v]ass={escape_ffmpeg_filter_path(ass_path)}"
            f":fontsdir={escape_ffmpeg_filter_path(fonts_dir)}[vout]"
        )
        out_mp4 = folder / "ass_out.mp4"
        _run_ffmpeg_lavfi_filter(fc, out_mp4, size="1080x1920", duration=0.3)
        assert _ffprobe_video_dims(out_mp4) == (1080, 1920)

    def test_binary_resolution_and_crop_math_helpers(self) -> None:
        assert resolve_binary("ffmpeg", explicit=" C:/bin/ffmpeg.exe ") == "C:/bin/ffmpeg.exe"
        assert Path(resolve_ffmpeg_binary()).name.lower().startswith("ffmpeg")
        assert Path(resolve_ffprobe_binary()).name.lower().startswith("ffprobe")

        assert ensure_even(321) == 320
        assert ensure_even(323) == 324
        assert ensure_even(1, minimum=2) == 2
        assert compute_scaled_height(1920, 1080, 320) == 180
        assert compute_vertical_crop_width(1920) == 1080
        assert clamp_crop_x(-50, 3414, 1080) == 0
        assert clamp_crop_x(5000, 3414, 1080) == 2334
        assert center_x_to_crop_x(0.5, 3414, 1080) == 1167
        assert center_x_to_crop_x(0.0, 3414, 1080) == 0
        assert center_x_to_crop_x(1.0, 3414, 1080) == 2334


class TestActiveSpeakerAndSmoothing:
    """Tests for rolling jawOpen variance, 0.8s hysteresis lock, and <4% deadzone + EMA."""

    def test_compute_rolling_jaw_variance(self) -> None:
        samples = [(0.0, 0.1), (0.4, 0.5), (0.8, 0.1), (1.2, 0.5)]
        var_1s = compute_rolling_jaw_variance(samples, current_time=1.2, window_sec=1.0)
        assert var_1s == pytest.approx(0.03555556, abs=1e-6)
        var_all = compute_rolling_jaw_variance(samples, current_time=1.2, window_sec=1.2)
        assert var_all == pytest.approx(0.04, abs=1e-6)
        assert compute_rolling_jaw_variance([(0.0, 0.5)], current_time=0.0) == 0.0

    def test_hysteresis_lock_prevents_sub_800ms_ping_pong(self) -> None:
        # 5 FPS (0.2s step) makes sub-0.8s burst vs sustained turn-taking crystal clear.
        shot = ShotInterval(shot_index=0, start=0.0, end=2.6)
        frames: list[FrameObservation] = []
        times = [round(i * 0.2, 2) for i in range(13)]  # 0.0 .. 2.4
        for idx, t in enumerate(times):
            if t <= 0.2:
                # Speaker A active at t=0.0..0.2, B silent
                jaw_a = 0.65 if idx % 2 == 0 else 0.05
                jaw_b = 0.02
            elif t <= 0.8:
                # B takes over at t=0.4..0.8:
                # at t=0.4..0.6 (< 0.8s since A locked at 0.0), lock MUST hold A!
                # at t=0.8 (0.8s >= 0.8s since t=0.0), lock expires -> switches to B!
                jaw_a = 0.02
                jaw_b = 0.85 if idx % 2 == 0 else 0.05
            elif t <= 1.4:
                # Brief interruption by A at t=1.0..1.4 (< 0.8s since B locked at 0.8 -> holds B!)
                jaw_a = 0.95 if idx in (5, 7) else 0.02
                jaw_b = 0.02
            else:
                # Sustained A speech past t=1.6 (1.6 - 0.8 = 0.8s -> unlocks & switches to A)
                jaw_a = 0.85 if idx % 2 == 0 else 0.05
                jaw_b = 0.02

            frames.append(
                FrameObservation(
                    frame_index=idx,
                    timestamp=t,
                    faces=[
                        _make_face(face_index=0, center_x=0.22, jaw_open=jaw_a),
                        _make_face(face_index=1, center_x=0.78, jaw_open=jaw_b),
                    ],
                )
            )

        analysis = detect_active_speakers_in_shot(shot, frames, hysteresis_sec=0.8)
        by_t = {d.timestamp: d for d in analysis.decisions}

        assert by_t[0.0].active_speaker_id == 0
        # t=0.6 is < 0.8s after lock at 0.0 -> must still hold speaker 0
        assert by_t[0.6].active_speaker_id == 0
        assert by_t[0.6].locked is True
        # t=0.8 reaches 0.8s since 0.0 -> allowed to switch to speaker 1
        assert by_t[0.8].active_speaker_id == 1
        assert by_t[0.8].switched is True
        # t=1.0, 1.2, 1.4 are < 0.8s after lock at 0.8 -> must hold speaker 1
        assert by_t[1.2].active_speaker_id == 1
        assert by_t[1.4].active_speaker_id == 1
        assert by_t[1.4].locked is True
        # t=1.6..2.4 -> >= 0.8s elapsed and A dominates -> switches back to speaker 0
        assert by_t[2.0].active_speaker_id == 0

    def test_hysteresis_boundary_at_2_5_fps_float_precision(self) -> None:
        # Specifically verify 1.2 - 0.4 == 0.7999999999999999 still unlocks at 0.8s!
        shot = ShotInterval(shot_index=0, start=0.0, end=2.0)
        frames = [
            FrameObservation(
                frame_index=0,
                timestamp=0.0,
                faces=[
                    _make_face(face_index=0, center_x=0.25, jaw_open=0.5),
                    _make_face(face_index=1, center_x=0.75, jaw_open=0.0),
                ],
            ),
            FrameObservation(
                frame_index=1,
                timestamp=0.4,
                faces=[
                    _make_face(face_index=0, center_x=0.25, jaw_open=0.0),
                    _make_face(face_index=1, center_x=0.75, jaw_open=0.0),
                ],
            ),
            # At t=0.8 (>= 0.8s from 0.0), B starts oscillating cleanly
            FrameObservation(
                frame_index=2,
                timestamp=0.8,
                faces=[
                    _make_face(face_index=0, center_x=0.25, jaw_open=0.0),
                    _make_face(face_index=1, center_x=0.75, jaw_open=0.6),
                ],
            ),
            # At t=1.2, A starts oscillating (only 0.4s after 0.8 -> locked on B)
            FrameObservation(
                frame_index=3,
                timestamp=1.2,
                faces=[
                    _make_face(face_index=0, center_x=0.25, jaw_open=0.8),
                    _make_face(face_index=1, center_x=0.75, jaw_open=0.0),
                ],
            ),
            # At t=1.6 (0.8s after 0.8!), lock must expire cleanly despite float subtraction
            FrameObservation(
                frame_index=4,
                timestamp=1.6,
                faces=[
                    _make_face(face_index=0, center_x=0.25, jaw_open=0.0),
                    _make_face(face_index=1, center_x=0.75, jaw_open=0.0),
                ],
            ),
        ]
        analysis = detect_active_speakers_in_shot(shot, frames, hysteresis_sec=0.8)
        assert analysis.decisions[2].active_speaker_id == 1
        assert analysis.decisions[3].active_speaker_id == 1
        assert analysis.decisions[3].locked is True
        assert analysis.decisions[4].active_speaker_id == 0
        assert analysis.decisions[4].switched is True

    def test_deadzone_and_ema_smoothing_ignores_under_4_percent_jitter(self) -> None:
        assert apply_deadzone_ema(0.50, None, alpha=0.25, deadzone=0.04) == 0.50
        # 3.9% delta -> completely ignored
        assert apply_deadzone_ema(0.539, 0.50, alpha=0.25, deadzone=0.04) == 0.50
        assert apply_deadzone_ema(0.461, 0.50, alpha=0.25, deadzone=0.04) == 0.50
        # 20% delta -> EMA applied: 0.25 * 0.70 + 0.75 * 0.50 = 0.55
        assert apply_deadzone_ema(0.70, 0.50, alpha=0.25, deadzone=0.04) == pytest.approx(0.55)

        # Verify through full build_layout_plan on a single speaker
        frames = [
            FrameObservation(
                frame_index=0,
                timestamp=0.0,
                faces=[_make_face(center_x=0.35, jaw_open=0.2)],
            ),
            FrameObservation(
                frame_index=1,
                timestamp=0.4,
                faces=[_make_face(center_x=0.375, jaw_open=0.4)],  # +2.5% jitter < 4%
            ),
            FrameObservation(
                frame_index=2,
                timestamp=0.8,
                faces=[_make_face(center_x=0.325, jaw_open=0.2)],  # -2.5% jitter < 4%
            ),
            FrameObservation(
                frame_index=3,
                timestamp=1.2,
                faces=[_make_face(center_x=0.75, jaw_open=0.4)],  # +40% move >= 4%
            ),
        ]
        probe = VisionProbeResult(
            source_width=1920,
            source_height=1080,
            duration_sec=1.6,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=1.6)],
            frames=frames,
        )
        plan = build_layout_plan(probe, tracking_config=TrackingConfig(smoothing_alpha=0.25))
        assert plan.layout_mode == "single_crop"
        assert [round(kf.center_x, 4) for kf in plan.keyframes] == [0.35, 0.35, 0.35, 0.45]
        assert plan.keyframes[0].crop_x == plan.keyframes[1].crop_x == plan.keyframes[2].crop_x
        assert plan.keyframes[3].crop_x > plan.keyframes[2].crop_x


class TestFourModeClassifierAndMetadata:
    """Tests for single_crop, active_speaker_cut, split_vertical_2speaker, screenshare_pip."""

    def test_single_crop_zero_face_centered_fallback(self) -> None:
        probe = VisionProbeResult(
            source_width=1920,
            source_height=1080,
            duration_sec=2.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=2.0)],
            frames=[
                FrameObservation(frame_index=0, timestamp=0.0, faces=[]),
                FrameObservation(frame_index=1, timestamp=0.4, faces=[]),
            ],
        )
        plan = build_layout_plan(probe, clip_id="clip-empty")
        assert plan.layout_mode == "fit_blur_bg"
        assert plan.mode == "fit_blur_bg"
        assert plan.keyframes[0].center_x == 0.5
        assert plan.keyframes[0].mode == "fit_blur_bg"
        assert plan.keyframes[0].crop_x == center_x_to_crop_x(0.5, 3414, 1080)

    def test_fit_blur_bg_rejects_low_confidence_split_and_renders(self, tmp_path: Path) -> None:
        # Flat/circle false positives (low confidence or tiny area) must NOT trigger 2-up split.
        fp_frames = [
            FrameObservation(
                frame_index=i,
                timestamp=round(i * 0.4, 2),
                faces=[
                    _make_face(
                        face_index=0,
                        center_x=0.22,
                        width=0.08,
                        height=0.10,
                        confidence=0.45,
                    ),
                    _make_face(
                        face_index=1,
                        center_x=0.78,
                        width=0.08,
                        height=0.10,
                        confidence=0.45,
                    ),
                ],
            )
            for i in range(6)
        ]
        probe_fp = VisionProbeResult(
            source_width=1280,
            source_height=720,
            duration_sec=2.4,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=2.4)],
            frames=fp_frames,
        )
        plan_fp = build_layout_plan(probe_fp, clip_id="clip-graphic")
        assert plan_fp.layout_mode == "fit_blur_bg"

        fit_fc = build_layout_filter_complex(plan_fp, input_label="0:v", output_label="vout")
        assert "boxblur=20:2" in fit_fc
        out_mp4 = tmp_path / "fit_blur_out.mp4"
        _run_ffmpeg_lavfi_filter(fit_fc, out_mp4, size="1280x720", duration=0.3)
        assert _ffprobe_video_dims(out_mp4) == (1080, 1920)

    def test_active_speaker_cut_two_alternating_speakers(self) -> None:
        frames: list[FrameObservation] = []
        # 0.0..2.0s: speaker 0 (x=0.20) speaks; 2.4..4.4s: speaker 1 (x=0.80) speaks
        for idx in range(12):
            t = round(idx * 0.4, 2)
            if idx < 6:
                jaw0 = 0.60 if idx % 2 == 0 else 0.05
                jaw1 = 0.02
            else:
                jaw0 = 0.02
                jaw1 = 0.65 if idx % 2 == 0 else 0.05
            frames.append(
                FrameObservation(
                    frame_index=idx,
                    timestamp=t,
                    faces=[
                        _make_face(face_index=0, center_x=0.20, jaw_open=jaw0),
                        _make_face(face_index=1, center_x=0.80, jaw_open=jaw1),
                    ],
                )
            )

        probe = VisionProbeResult(
            source_width=1920,
            source_height=1080,
            duration_sec=4.8,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=4.8)],
            frames=frames,
        )
        plan = build_layout_plan(probe, clip_id="clip-podcast-cut")
        assert plan.layout_mode == "active_speaker_cut"
        assert plan.mode == "single"
        assert plan.segments[0].layout_mode == "active_speaker_cut"
        assert plan.keyframes[0].center_x == pytest.approx(0.20)
        assert plan.keyframes[-1].center_x == pytest.approx(0.80)

    def test_split_vertical_2speaker_separated_and_coactive(self, tmp_path: Path) -> None:
        # 1) Separated speakers >= 0.35 (both quiet)
        sep_frames = [
            FrameObservation(
                frame_index=i,
                timestamp=round(i * 0.4, 2),
                faces=[
                    _make_face(face_index=0, center_x=0.20, center_y=0.45, jaw_open=0.05),
                    _make_face(face_index=1, center_x=0.80, center_y=0.45, jaw_open=0.05),
                ],
            )
            for i in range(6)
        ]
        probe_sep = VisionProbeResult(
            source_width=1280,
            source_height=720,
            duration_sec=2.4,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=2.4)],
            frames=sep_frames,
        )
        plan_sep = build_layout_plan(probe_sep, clip_id="clip-split")
        assert plan_sep.layout_mode == "split_vertical_2speaker"
        assert plan_sep.mode == "split"
        assert plan_sep.split_metadata is not None
        top = plan_sep.split_metadata.top_region
        bot = plan_sep.split_metadata.bottom_region
        assert (top.dst_x, top.dst_y, top.dst_w, top.dst_h) == (0, 0, 1080, 960)
        assert (bot.dst_x, bot.dst_y, bot.dst_w, bot.dst_h) == (0, 960, 1080, 960)
        assert "vstack=inputs=2" in plan_sep.split_metadata.filter_complex

        # Verify emitted split filter_complex produces exact 1080x1920 MP4 with real ffmpeg
        split_fc = build_layout_filter_complex(plan_sep, input_label="0:v", output_label="vout")
        out_mp4 = tmp_path / "split_out.mp4"
        _run_ffmpeg_lavfi_filter(split_fc, out_mp4, size="1280x720", duration=0.3)
        assert _ffprobe_video_dims(out_mp4) == (1080, 1920)

        # 2) Close speakers (< 0.35) yet co-active -> still split_vertical_2speaker
        co_frames = [
            FrameObservation(
                frame_index=i,
                timestamp=round(i * 0.4, 2),
                faces=[
                    _make_face(
                        face_index=0,
                        center_x=0.38,
                        jaw_open=0.6 if i % 2 == 0 else 0.05,
                    ),
                    _make_face(
                        face_index=1,
                        center_x=0.58,
                        jaw_open=0.55 if i % 2 == 0 else 0.05,
                    ),
                ],
            )
            for i in range(6)
        ]
        shot = ShotInterval(shot_index=0, start=0.0, end=2.4)
        co_analysis = detect_active_speakers_in_shot(shot, co_frames)
        assert classify_shot_layout(co_analysis, split_screen_threshold=0.35) == (
            "split_vertical_2speaker"
        )

        # 3) Close silent speakers (< 0.35, not co-active) -> single_crop
        close_quiet_frames = [
            FrameObservation(
                frame_index=i,
                timestamp=round(i * 0.4, 2),
                faces=[
                    _make_face(face_index=0, center_x=0.40, jaw_open=0.05),
                    _make_face(face_index=1, center_x=0.55, jaw_open=0.05),
                ],
            )
            for i in range(6)
        ]
        close_analysis = detect_active_speakers_in_shot(shot, close_quiet_frames)
        assert classify_shot_layout(close_analysis, split_screen_threshold=0.35) == "single_crop"

    def test_screenshare_pip_corner_face_and_live_filter(self, tmp_path: Path) -> None:
        pip_frames = [
            FrameObservation(
                frame_index=i,
                timestamp=round(i * 0.4, 2),
                faces=[
                    _make_face(
                        face_index=0,
                        center_x=0.88,
                        center_y=0.82,
                        width=0.12,
                        height=0.18,
                        jaw_open=0.4 if i % 2 == 0 else 0.05,
                    )
                ],
            )
            for i in range(6)
        ]
        probe = VisionProbeResult(
            source_width=1280,
            source_height=720,
            duration_sec=2.4,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=2.4)],
            frames=pip_frames,
        )
        plan = build_layout_plan(probe, clip_id="clip-pip")
        assert plan.layout_mode == "screenshare_pip"
        assert plan.mode == "wide"
        assert plan.pip_metadata is not None
        assert plan.pip_metadata.corner == "bottom_right"
        assert plan.pip_metadata.background_region.role == "background"
        assert plan.pip_metadata.face_region.role == "pip_face"
        assert "overlay=" in plan.pip_metadata.filter_complex

        pip_fc = build_layout_filter_complex(plan, input_label="0:v", output_label="vout")
        out_mp4 = tmp_path / "pip_out.mp4"
        _run_ffmpeg_lavfi_filter(pip_fc, out_mp4, size="1280x720", duration=0.3)
        assert _ffprobe_video_dims(out_mp4) == (1080, 1920)


class TestSendcmdSerializationAndContracts:
    """Tests for constant-crop sendcmd serialization, clamping, TimelineMapper, and contracts."""

    def test_sendcmd_clamping_constant_crop_and_live_execution(self, tmp_path: Path) -> None:
        # 1920x1080 -> scale=-2:1920 gives scaled_width=3414, crop_width=1080, max_x=2334
        plan = LayoutPlan(
            clip_id="clip-sendcmd",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            mode="single",
            layout_mode="single_crop",
            keyframes=[
                LayoutKeyframe(timestamp=0.0, center_x=0.0, crop_x=None),
                LayoutKeyframe(timestamp=0.2, center_x=0.5, crop_x=None),
                LayoutKeyframe(timestamp=0.4, center_x=1.0, crop_x=9999),  # clamped to 2334
            ],
        )
        script = serialize_sendcmd(plan)
        lines = script.strip().splitlines()
        assert lines == [
            "0.000 [enter] crop@cam x 0;",
            "0.200 [enter] crop@cam x 1167;",
            "0.400 [enter] crop@cam x 2334;",
        ]
        for line in lines:
            assert "crop@cam w " not in line
            assert "crop@cam h " not in line

        cmd_path = write_sendcmd_script(
            plan,
            tmp_path / "dir with spaces" / "crop_cmds.txt",
        )
        fc = build_crop_filter_chain(
            cmd_path,
            target_height=1920,
            input_label="0:v",
            output_label="vout",
        )
        assert "scale=-2:1920" in fc
        assert "crop@cam=w=ih*9/16:h=ih:x=0:y=0" in fc

        out_mp4 = tmp_path / "vertical_sendcmd.mp4"
        _run_ffmpeg_lavfi_filter(fc, out_mp4, size="1280x720", duration=0.5)
        assert _ffprobe_video_dims(out_mp4) == (1080, 1920)

    def test_sendcmd_with_timeline_mapper_and_empty_fallback(self) -> None:
        class _FakeTimelineMapper:
            def map_time(self, source_time: float) -> float | None:
                # Cut out silence gap [1.0, 2.0) and shift timestamps >= 2.0 by -1.0s
                if 1.0 <= source_time < 2.0:
                    return None
                if source_time >= 2.0:
                    return source_time - 1.0
                return source_time

        plan = LayoutPlan(
            clip_id="clip-mapped",
            source_width=1920,
            source_height=1080,
            target_width=1080,
            target_height=1920,
            keyframes=[
                LayoutKeyframe(timestamp=0.5, center_x=0.25),
                LayoutKeyframe(timestamp=1.5, center_x=0.50),  # inside removed cut -> omitted
                LayoutKeyframe(timestamp=2.5, center_x=0.75),  # maps to 1.500
            ],
        )
        default_script = serialize_sendcmd(plan)
        assert "0.500 [enter] crop@cam x " in default_script
        assert "1.500 [enter] crop@cam x " in default_script
        assert "2.500 [enter] crop@cam x " in default_script

        mapped_script = serialize_sendcmd(plan, timeline_mapper=_FakeTimelineMapper())
        mapped_lines = mapped_script.strip().splitlines()
        assert len(mapped_lines) == 2
        assert mapped_lines[0].startswith("0.500 [enter] crop@cam x ")
        assert mapped_lines[1].startswith("1.500 [enter] crop@cam x ")

        empty_plan = LayoutPlan(clip_id="empty")
        assert serialize_sendcmd(empty_plan).strip() == "0.000 [enter] crop@cam x 1167;"

    def test_start_end_windowing_and_frozen_contract_roundtrip(self) -> None:
        frames = [
            FrameObservation(
                frame_index=i,
                timestamp=round(i * 0.5, 2),
                faces=[_make_face(center_x=0.30 if i < 4 else 0.70, jaw_open=0.4)],
            )
            for i in range(8)  # 0.0 .. 3.5
        ]
        probe = VisionProbeResult(
            source_width=1920,
            source_height=1080,
            duration_sec=4.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.0,
            shots=[
                ShotInterval(shot_index=0, start=0.0, end=2.0),
                ShotInterval(shot_index=1, start=2.0, end=4.0),
            ],
            frames=frames,
        )
        windowed = build_layout_plan(
            probe,
            clip_id="clip-window",
            render_config=RenderConfig(),
            start_sec=2.0,
            end_sec=4.0,
        )
        assert all(kf.timestamp >= 2.0 for kf in windowed.keyframes)
        assert math.isclose(windowed.keyframes[0].center_x, 0.70, abs_tol=1e-6)
        assert LayoutPlan.model_validate_json(windowed.model_dump_json()) == windowed

        with pytest.raises(ValidationError):
            windowed.clip_id = "mutated"  # type: ignore[misc]
