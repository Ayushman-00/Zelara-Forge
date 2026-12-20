"""Unit, MediaPipe, and live FFmpeg integration tests for Phase 9 (v2.2) modules.

Covers:
  1. Zero-model NumPy motion tracking (`src.vision_probe` + `src.reframer`).
  2. Multi-aspect crop math (`9:16`, `1:1`, `4:5`) and `retention_split` framing (`src.reframer`).
  3. FCPXML v1.10 export (`src.fcpxml_export`) with rational `Fraction` timing and markers.
  4. 1-click translation (`src.translator`) via `get_llm_provider` strict JSON schema & revert.
  5. Viral cover frame scoring and FFmpeg JPEG extraction (`src.cover_extractor`).
"""

from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.config import AppSettings, TrackingConfig
from src.contracts import (
    BrandKit,
    BRollCue,
    ClipCandidate,
    KeepInterval,
    LayoutPlan,
    WordToken,
)
from src.cover_extractor import (
    CoverExtractionError,
    compute_face_expressiveness,
    compute_frame_sharpness,
    extract_cover_frame,
    score_frame_candidates,
)
from src.fcpxml_export import (
    FCPXMLExportError,
    build_fcpxml_document,
    export_fcpxml,
    format_frame_duration,
    format_rational_time,
    quantize_frames,
)
from src.ffmpeg_utils import resolve_ffmpeg_binary, resolve_ffprobe_binary
from src.llm import (
    LLMConfigError,
    LLMProviderError,
    build_strict_json_schema,
    get_llm_provider,
)
from src.reframer import (
    build_crop_filter_chain,
    build_layout_filter_complex,
    build_layout_plan,
    compute_retention_split_dimensions,
    serialize_sendcmd,
    write_sendcmd_script,
)
from src.translator import (
    SUPPORTED_LANGUAGES,
    TranslationBatchOutput,
    apply_translation_to_clip,
    distribute_phrase_timestamps,
    group_words_into_phrases,
    normalize_target_language,
    revert_clip_translation,
    translate_clip,
)
from src.vision_probe import (
    DetectedFace,
    FrameObservation,
    ShotInterval,
    VisionProbeResult,
    compute_frame_motion,
    probe_video_vision,
)


def _ffprobe_dims(path: Path) -> tuple[int, int]:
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


def _run_ffmpeg_cmd(args: list[str]) -> None:
    proc = subprocess.run(
        [resolve_ffmpeg_binary(), "-nostdin", "-y", "-hide_banner", "-loglevel", "error", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"


def _make_moving_box_video(out_path: Path) -> Path:
    """Create a 1280x720 MP4 with a bright box smoothly moving from left to right."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg_cmd(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1280x720:r=25:d=3.2",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=180x180:r=25:d=3.2",
            "-filter_complex",
            "[0:v][1:v]overlay=x='80+310*t':y=270:shortest=1[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ]
    )
    return out_path


class TestNonFaceMotionTracking:
    """Tests for zero-model NumPy motion centroid telemetry and EMA sendcmd tracking."""

    def test_compute_frame_motion_centroid_and_noise_suppression(self) -> None:
        base = np.zeros((180, 320, 3), dtype=np.uint8)
        cx0, e0, prev_i16 = compute_frame_motion(base, None)
        assert (cx0, e0) == (0.5, 0.0)

        # Identical frame -> zero energy
        cx1, e1, prev_i16 = compute_frame_motion(base, prev_i16)
        assert (cx1, e1) == (0.5, 0.0)

        # Left-quadrant motion + subtle +-2 background shimmer
        rng = np.random.default_rng(7)
        shimmer = rng.integers(0, 3, size=(180, 320, 3), dtype=np.uint8)
        left_frame = shimmer.copy()
        left_frame[40:140, 20:60, :] = 220
        cx_left, e_left, prev_i16 = compute_frame_motion(left_frame, prev_i16)
        assert e_left > 0.01
        assert cx_left < 0.25

        # Right-quadrant motion
        right_frame = shimmer.copy()
        right_frame[40:140, 250:300, :] = 220
        cx_right, e_right, _ = compute_frame_motion(right_frame, prev_i16)
        assert e_right > 0.01
        assert cx_right > 0.50

        # Weak diff <= noise floor still falls back cleanly to raw centroid
        weak_prev = np.zeros((10, 100, 3), dtype=np.int16)
        weak_curr = np.zeros((10, 100, 3), dtype=np.uint8)
        weak_curr[:, 75:95, :] = 3
        cx_weak, e_weak, _ = compute_frame_motion(weak_curr, weak_prev)
        assert e_weak > 0.0
        assert cx_weak > 0.75

    def test_reframer_ema_tracks_non_face_motion_and_keeps_static_centered(self) -> None:
        frames = [
            FrameObservation(
                frame_index=0, timestamp=0.0, faces=[], motion_x=0.80, motion_energy=0.05
            ),
            FrameObservation(
                frame_index=1, timestamp=0.4, faces=[], motion_x=0.83, motion_energy=0.05
            ),
            FrameObservation(
                frame_index=2, timestamp=0.8, faces=[], motion_x=0.20, motion_energy=0.05
            ),
            FrameObservation(
                frame_index=3, timestamp=1.2, faces=[], motion_x=0.20, motion_energy=0.05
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
        assert plan.mode == "single"
        assert len(plan.keyframes) == 4
        # Deadzone ignores +0.03 move at 0.4s; large jump to 0.20 at 0.8s smooths via EMA:
        # 0.25*0.20 + 0.75*0.80 = 0.65
        assert plan.keyframes[0].center_x == pytest.approx(0.80)
        assert plan.keyframes[1].center_x == pytest.approx(0.80)
        assert plan.keyframes[2].center_x == pytest.approx(0.65)
        assert plan.keyframes[3].center_x < plan.keyframes[2].center_x

        static_probe = probe.model_copy(
            update={
                "frames": [
                    FrameObservation(frame_index=i, timestamp=i * 0.4, faces=[], motion_energy=0.0)
                    for i in range(4)
                ]
            }
        )
        static_plan = build_layout_plan(static_probe)
        assert static_plan.mode == "fit_blur_bg"
        assert len(static_plan.keyframes) == 1
        assert static_plan.keyframes[0].center_x == 0.5

    def test_live_ffmpeg_non_face_motion_tracking_e2e(self, tmp_path: Path) -> None:
        src = _make_moving_box_video(tmp_path / "moving_box.mp4")
        vision_res = probe_video_vision(
            src,
            tracking_config=TrackingConfig(pipe_width=320, sample_fps=2.5),
            scene_threshold=0.95,
        )
        assert all(not f.faces for f in vision_res.frames)
        active_motion = [f for f in vision_res.frames if f.motion_energy > 0.003]
        assert len(active_motion) >= 4
        assert active_motion[0].motion_x < 0.35
        assert active_motion[-1].motion_x > 0.70

        plan = build_layout_plan(vision_res, clip_id="motion-e2e")
        assert plan.mode == "single"
        assert len(plan.keyframes) >= 4
        assert plan.keyframes[0].center_x < 0.55
        assert plan.keyframes[-1].center_x > plan.keyframes[0].center_x

        cmd_file = write_sendcmd_script(plan, tmp_path / "motion_cmds.txt")
        fc = build_crop_filter_chain(
            cmd_file,
            target_width=plan.target_width,
            target_height=plan.target_height,
            aspect_ratio=plan.aspect_ratio,
            source_width=plan.source_width,
            source_height=plan.source_height,
            input_label="0:v",
            output_label="vout",
        )
        out_mp4 = tmp_path / "motion_cropped.mp4"
        _run_ffmpeg_cmd(
            [
                "-i",
                str(src),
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
            ]
        )
        assert _ffprobe_dims(out_mp4) == (1080, 1920)


class TestMultiAspectAndRetentionSplit:
    """Tests for 9:16, 1:1, 4:5 crop math and retention_split framing."""

    @pytest.mark.parametrize(
        ("aspect_ratio", "expected_dims", "expected_scaled_w", "expected_max_x"),
        [
            ("9:16", (1080, 1920), 3414, 2334),
            ("1:1", (1080, 1080), 1920, 840),
            ("4:5", (1080, 1350), 2400, 1320),
        ],
    )
    def test_multi_aspect_crop_math_sendcmd_and_live_ffmpeg(
        self,
        tmp_path: Path,
        aspect_ratio: Any,
        expected_dims: tuple[int, int],
        expected_scaled_w: int,
        expected_max_x: int,
    ) -> None:
        probe = VisionProbeResult(
            source_width=1920,
            source_height=1080,
            duration_sec=0.8,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=0.8)],
            frames=[
                FrameObservation(
                    frame_index=0,
                    timestamp=0.0,
                    faces=[
                        DetectedFace(
                            x_min=0.25,
                            y_min=0.25,
                            width=0.25,
                            height=0.35,
                            center_x=0.375,
                            center_y=0.425,
                            area=0.0875,
                        )
                    ],
                ),
                FrameObservation(
                    frame_index=1,
                    timestamp=0.4,
                    faces=[
                        DetectedFace(
                            x_min=0.40,
                            y_min=0.25,
                            width=0.25,
                            height=0.35,
                            center_x=0.525,
                            center_y=0.425,
                            area=0.0875,
                        )
                    ],
                ),
            ],
        )
        plan = build_layout_plan(probe, clip_id=f"aspect-{aspect_ratio}", aspect_ratio=aspect_ratio)
        assert (plan.target_width, plan.target_height) == expected_dims
        assert plan.aspect_ratio == aspect_ratio
        assert plan.layout_mode == "single_crop"
        assert plan.scaled_width == expected_scaled_w
        assert plan.crop_width == 1080

        # Ensure clamping holds even on an out-of-range crop_x
        over_plan = plan.model_copy(
            update={
                "keyframes": [
                    plan.keyframes[0].model_copy(update={"crop_x": 0}),
                    plan.keyframes[1].model_copy(update={"crop_x": 99999}),
                ]
            }
        )
        sendcmd_txt = serialize_sendcmd(over_plan)
        lines = sendcmd_txt.strip().splitlines()
        assert lines == [
            "0.000 [enter] crop@cam x 0;",
            f"0.400 [enter] crop@cam x {expected_max_x};",
        ]
        for line in lines:
            assert "crop@cam w " not in line
            assert "crop@cam h " not in line

        cmd_path = write_sendcmd_script(over_plan, tmp_path / f"cmds_{expected_dims[1]}.txt")
        fc = build_layout_filter_complex(
            over_plan, sendcmd_path=cmd_path, input_label="0:v", output_label="vout"
        )
        out_mp4 = tmp_path / f"out_{expected_dims[1]}.mp4"
        _run_ffmpeg_cmd(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=1920x1080:r=10:d=0.6",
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
            ]
        )
        assert _ffprobe_dims(out_mp4) == expected_dims

    def test_narrow_vertical_source_to_square_and_portrait_4_5(self, tmp_path: Path) -> None:
        plan = LayoutPlan(
            clip_id="vert-to-square",
            source_width=1080,
            source_height=1920,
            target_width=1080,
            target_height=1080,
            aspect_ratio="1:1",
            layout_mode="single_crop",
        )
        cmd_path = write_sendcmd_script(plan, tmp_path / "vert_square.txt")
        assert cmd_path.read_text(encoding="utf-8").strip() == "0.000 [enter] crop@cam x 0;"
        fc = build_layout_filter_complex(
            plan, sendcmd_path=cmd_path, input_label="0:v", output_label="vout"
        )
        out_mp4 = tmp_path / "vert_square.mp4"
        _run_ffmpeg_cmd(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=540x960:r=10:d=0.4",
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
            ]
        )
        assert _ffprobe_dims(out_mp4) == (1080, 1080)

    @pytest.mark.parametrize(
        ("aspect_ratio", "expected_dims"),
        [
            ("9:16", (1080, 1920)),
            ("1:1", (1080, 1080)),
            ("4:5", (1080, 1350)),
        ],
    )
    def test_multi_aspect_split_screen_live_ffmpeg(
        self,
        tmp_path: Path,
        aspect_ratio: Any,
        expected_dims: tuple[int, int],
    ) -> None:
        probe = VisionProbeResult(
            source_width=1920,
            source_height=1080,
            duration_sec=0.8,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=0.8)],
            frames=[
                FrameObservation(
                    frame_index=i,
                    timestamp=i * 0.4,
                    faces=[
                        DetectedFace(
                            face_index=0,
                            x_min=0.1,
                            y_min=0.3,
                            width=0.18,
                            height=0.28,
                            center_x=0.19,
                            center_y=0.44,
                            area=0.05,
                        ),
                        DetectedFace(
                            face_index=1,
                            x_min=0.7,
                            y_min=0.3,
                            width=0.18,
                            height=0.28,
                            center_x=0.79,
                            center_y=0.44,
                            area=0.05,
                        ),
                    ],
                )
                for i in range(2)
            ],
        )
        plan = build_layout_plan(probe, aspect_ratio=aspect_ratio)
        assert plan.layout_mode == "split_vertical_2speaker"
        fc = build_layout_filter_complex(plan, input_label="0:v", output_label="vout")
        out_mp4 = tmp_path / f"split_{expected_dims[1]}.mp4"
        _run_ffmpeg_cmd(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=1920x1080:r=10:d=0.4",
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
            ]
        )
        assert _ffprobe_dims(out_mp4) == expected_dims

    @pytest.mark.parametrize(
        ("aspect_ratio", "expected_dims", "expected_top_dims", "expected_bot_dims"),
        [
            ("9:16", (1080, 1920), (1080, 960), (1080, 960)),
            ("1:1", (1080, 1080), (1080, 540), (1080, 540)),
            ("4:5", (1080, 1350), (1080, 674), (1080, 676)),
        ],
    )
    def test_retention_split_layout_and_live_vstack(
        self,
        tmp_path: Path,
        aspect_ratio: Any,
        expected_dims: tuple[int, int],
        expected_top_dims: tuple[int, int],
        expected_bot_dims: tuple[int, int],
    ) -> None:
        top_dims, bot_dims = compute_retention_split_dimensions(*expected_dims)
        assert top_dims == expected_top_dims
        assert bot_dims == expected_bot_dims
        assert top_dims[1] % 2 == 0 and bot_dims[1] % 2 == 0

        probe = VisionProbeResult(
            source_width=1920,
            source_height=1080,
            duration_sec=1.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=1.0)],
            frames=[
                FrameObservation(
                    frame_index=0, timestamp=0.0, faces=[], motion_x=0.3, motion_energy=0.05
                ),
                FrameObservation(
                    frame_index=1, timestamp=0.4, faces=[], motion_x=0.7, motion_energy=0.05
                ),
            ],
        )
        plan = build_layout_plan(
            probe,
            clip_id=f"ret-{aspect_ratio}",
            aspect_ratio=aspect_ratio,
            layout_mode="retention_split",
            retention_background="subway.mp4",
        )
        assert plan.mode == "retention_split"
        assert plan.layout_mode == "retention_split"
        assert plan.aspect_ratio == aspect_ratio
        assert plan.retention_background == "subway.mp4"
        assert (plan.target_width, plan.target_height) == expected_dims
        assert plan.segments[0].layout_mode == "retention_split"
        top_region = plan.segments[0].regions[0]
        assert (top_region.dst_w, top_region.dst_h) == expected_top_dims

        cmd_path = write_sendcmd_script(plan, tmp_path / f"ret_{expected_dims[1]}.txt")
        fc = build_layout_filter_complex(
            plan,
            sendcmd_path=cmd_path,
            input_label="0:v",
            output_label="vout",
            bg_input_label="1:v",
            duration_sec=0.5,
        )
        out_mp4 = tmp_path / f"ret_{expected_dims[1]}.mp4"
        _run_ffmpeg_cmd(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=1280x720:r=10:d=0.5",
                "-f",
                "lavfi",
                "-i",
                "color=c=green:s=640x360:r=10:d=0.5",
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
            ]
        )
        assert _ffprobe_dims(out_mp4) == expected_dims


class TestFCPXMLExporter:
    """Tests for pure-Python FCPXML v1.10 generation and rational timing."""

    def test_rational_time_quantization_and_aspect_xml_markers(self, tmp_path: Path) -> None:
        assert format_frame_duration(30) == "100/3000s"
        assert format_frame_duration(29.97) == "1001/30000s"
        assert quantize_frames(1.0 / 30.0, 30) == 1
        assert format_rational_time(1.0 / 30.0, 30) == "100/3000s"
        assert format_rational_time(0.0, 30) == "0s"

        media_dir = tmp_path / "folder with spaces"
        media_dir.mkdir(parents=True, exist_ok=True)
        src_media = media_dir / "podcast source.mp4"
        src_media.write_bytes(b"placeholder")

        words = [
            WordToken(start=1.0, end=1.4, word="Hello"),
            WordToken(start=1.4, end=1.8, word="world!"),
            WordToken(start=5.0, end=5.4, word="Check"),
            WordToken(start=5.4, end=5.9, word="this."),
        ]
        clip = ClipCandidate(
            clip_id="clip-1",
            start=1.0,
            end=6.0,
            title="Big Reveal & Insights",
            hook_banner="WAIT FOR THIS",
            aspect_ratio="4:5",
            words=words,
            broll_cues=[
                BRollCue(start=1.1, end=1.7, query="rocket launch", opacity=0.8),
                BRollCue(start=2.5, end=3.2, query="cut out silence", opacity=1.0),
            ],
            keep_intervals=[
                KeepInterval(start=1.0, end=2.0),
                KeepInterval(start=5.0, end=6.0),
            ],
        )

        out_xml_path = tmp_path / "timeline.fcpxml"
        written = export_fcpxml(
            clip,
            out_xml_path,
            source_path=src_media,
            source_width=1920,
            source_height=1080,
            source_duration_sec=10.0,
            fps=30,
        )
        assert written == out_xml_path
        raw_xml = out_xml_path.read_text(encoding="utf-8")
        assert raw_xml.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n')

        xml_no_doctype = raw_xml.replace("<!DOCTYPE fcpxml>\n", "")
        root = ET.fromstring(xml_no_doctype)
        assert root.tag == "fcpxml"
        assert root.attrib["version"] == "1.10"

        fmt_r1 = root.find("./resources/format[@id='r1']")
        assert fmt_r1 is not None
        assert (fmt_r1.attrib["width"], fmt_r1.attrib["height"]) == ("1080", "1350")
        assert fmt_r1.attrib["frameDuration"] == "100/3000s"

        fmt_r3 = root.find("./resources/format[@id='r3']")
        assert fmt_r3 is not None
        assert (fmt_r3.attrib["width"], fmt_r3.attrib["height"]) == ("1920", "1080")

        media_rep = root.find("./resources/asset[@id='r2']/media-rep")
        assert media_rep is not None
        assert media_rep.attrib["src"] == src_media.resolve().as_uri()
        assert media_rep.attrib["src"].startswith("file:///")

        seq = root.find("./library/event/project/sequence")
        assert seq is not None
        assert seq.attrib["format"] == "r1"
        seq_dur_frac = Fraction(seq.attrib["duration"].rstrip("s"))
        assert seq_dur_frac == Fraction(2, 1)

        asset_clips = root.findall("./library/event/project/sequence/spine/asset-clip")
        assert len(asset_clips) == 2

        cumulative_offset = Fraction(0)
        frame_step = Fraction(1, 30)
        for ac in asset_clips:
            off_f = Fraction(ac.attrib["offset"].rstrip("s"))
            start_f = Fraction(ac.attrib["start"].rstrip("s"))
            dur_f = Fraction(ac.attrib["duration"].rstrip("s"))
            assert off_f == cumulative_offset
            assert off_f % frame_step == 0
            assert start_f % frame_step == 0
            assert dur_f % frame_step == 0
            cumulative_offset += dur_f
        assert cumulative_offset == seq_dur_frac

        markers = [m.attrib["value"] for ac in asset_clips for m in ac.findall("./marker")]
        assert any(v.startswith("Hook: WAIT FOR THIS") for v in markers)
        assert any(v == "B-Roll: rocket launch" for v in markers)
        assert all("cut out silence" not in v for v in markers)
        assert any(v.startswith("Caption: ") for v in markers)

    def test_fcpxml_requires_media_uri(self) -> None:
        clip = ClipCandidate(clip_id="c1", start=0.0, end=2.0)
        with pytest.raises(FCPXMLExportError):
            build_fcpxml_document(clip, source_path="")


class TestCaptionTranslator:
    """Tests for 1-click translation via get_llm_provider, proportional timing, and revert."""

    def test_phrase_grouping_and_proportional_char_weight_distribution(self) -> None:
        words = [
            WordToken(start=1.0, end=1.3, word="Wait"),
            WordToken(start=1.35, end=1.8, word="for"),
            WordToken(start=1.85, end=2.5, word="it!"),
            WordToken(start=3.2, end=3.6, word="Watch"),
            WordToken(start=3.65, end=4.0, word="now."),
        ]
        phrases = group_words_into_phrases(words)
        assert len(phrases) == 2
        assert [w.word for w in phrases[0]] == ["Wait", "for", "it!"]
        assert [w.word for w in phrases[1]] == ["Watch", "now."]

        # Distribute 1 word -> 4 words proportionally
        dist = distribute_phrase_timestamps("ab cdef gh", start=1.0, end=3.0)
        assert len(dist) == 3
        assert dist[0].start == pytest.approx(1.0)
        assert dist[0].end == pytest.approx(1.5)  # 2/8 of 2.0s = 0.5s
        assert dist[1].start == pytest.approx(1.5)
        assert dist[1].end == pytest.approx(2.5)  # 4/8 of 2.0s = 1.0s
        assert dist[2].start == pytest.approx(2.5)
        assert dist[2].end == pytest.approx(3.0)

        for lang in SUPPORTED_LANGUAGES:
            assert normalize_target_language(lang.lower()) == lang
        with pytest.raises(ValueError, match="Unsupported target language"):
            normalize_target_language("Klingon")

    def test_translate_clip_strict_schema_groq_provider_and_revert(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        schema = build_strict_json_schema(TranslationBatchOutput)
        assert schema["additionalProperties"] is False
        assert schema["properties"]["phrases"]["items"]["additionalProperties"] is False

        class _FakeCompletions:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            def create(self, **kwargs: Any) -> Any:
                self.calls.append(kwargs)
                user_msg = kwargs["messages"][1]["content"]
                if "Target Language: Hindi" in user_msg:
                    payload = {
                        "title": "कमाल का सच",
                        "hook_banner": "आखिर तक देखो",
                        "phrases": [
                            {"phrase_index": 0, "translated_text": "यह बहुत बढ़िया ट्रिक है।"},
                            {"phrase_index": 1, "translated_text": "अभी आज़माएं।"},
                        ],
                    }
                else:
                    payload = {
                        "title": "Amazing Hinglish Truth",
                        "hook_banner": "END TAK DEKHO",
                        "phrases": [
                            {"phrase_index": 0, "translated_text": "Yeh ek awesome trick hai!"},
                            {"phrase_index": 1, "translated_text": "Abhi try karo."},
                        ],
                    }
                return SimpleNamespace(
                    usage=SimpleNamespace(total_tokens=210),
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                )

        fake_completions = _FakeCompletions()
        fake_groq_sdk = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

        monkeypatch.setattr(
            "src.llm.groq_provider._build_groq_client",
            lambda _key: fake_groq_sdk,
        )
        settings = AppSettings(groq_api_key="test-key-123")
        provider = get_llm_provider(settings)

        orig_words = [
            WordToken(start=0.5, end=0.8, word="This"),
            WordToken(start=0.85, end=1.1, word="is"),
            WordToken(start=1.15, end=1.9, word="awesome."),
            WordToken(start=2.5, end=2.9, word="Try"),
            WordToken(start=2.95, end=3.5, word="now."),
        ]
        clip = ClipCandidate(
            clip_id="c-trans",
            start=0.5,
            end=3.5,
            title="Original Title",
            hook_banner="WATCH THIS NOW",
            hook_line="WATCH THIS NOW",
            words=orig_words,
            transcript_text="This is awesome. Try now.",
        )

        # Call translate_clip using get_llm_provider(config) path
        res_hindi = translate_clip(clip, "hindi", config=settings)
        assert res_hindi.target_language == "Hindi"
        assert res_hindi.title == "कमाल का सच"
        assert res_hindi.hook_banner == "आखिर तक देखो"
        assert res_hindi.phrases_translated == 2
        assert len(res_hindi.words) == 7  # variable word count: 5 original -> 7 Hindi words
        assert res_hindi.words[0].start == pytest.approx(0.5)
        assert res_hindi.words[-1].end == pytest.approx(3.5)
        for idx, tok in enumerate(res_hindi.words):
            assert tok.end >= tok.start
            if idx > 0:
                assert tok.start >= res_hindi.words[idx - 1].end

        assert len(fake_completions.calls) == 1
        call_kwargs = fake_completions.calls[0]
        assert call_kwargs["model"] == "openai/gpt-oss-120b"
        assert call_kwargs["reasoning_effort"] == "low"
        assert call_kwargs["response_format"]["json_schema"]["strict"] is True

        # Apply translation & verify original snapshot preserved across multiple translations
        clip_hindi = apply_translation_to_clip(clip, res_hindi)
        assert clip_hindi.translated_language == "Hindi"
        assert clip_hindi.original_words == orig_words
        assert clip_hindi.original_title == "Original Title"
        assert clip_hindi.original_hook_banner == "WATCH THIS NOW"

        res_hinglish = translate_clip(clip_hindi, "Hinglish", provider=provider)
        clip_hinglish = apply_translation_to_clip(clip_hindi, res_hinglish)
        assert clip_hinglish.translated_language == "Hinglish"
        assert clip_hinglish.original_words == orig_words

        reverted = revert_clip_translation(clip_hinglish)
        assert reverted.translated_language is None
        assert reverted.words == orig_words
        assert reverted.title == "Original Title"
        assert reverted.hook_banner == "WATCH THIS NOW"
        assert reverted.original_words == []

    def test_translate_clip_fails_loudly_without_fallback(self) -> None:
        clip = ClipCandidate(clip_id="c1", start=0.0, end=2.0)
        with pytest.raises(LLMConfigError):
            translate_clip(clip, "Spanish", config=AppSettings(groq_api_key=""))

        class _FailingProvider:
            provider_name = "groq"
            model_name = "openai/gpt-oss-120b"

            def generate_structured(self, **_: Any) -> Any:
                raise LLMProviderError("429 exhausted")

        with pytest.raises(LLMProviderError, match="429 exhausted"):
            translate_clip(clip, "French", provider=_FailingProvider())

    def test_translate_clip_multi_batch_token_chunking(self) -> None:
        words = [
            WordToken(start=i * 0.5, end=i * 0.5 + 0.4, word=f"word{i}.")
            for i in range(6)
        ]
        clip = ClipCandidate(
            clip_id="c-batch",
            start=0.0,
            end=3.0,
            title="Long Clip",
            hook_banner="MULTI BATCH",
            words=words,
        )

        class _CountingProvider:
            provider_name = "groq"
            model_name = "openai/gpt-oss-120b"

            def __init__(self) -> None:
                self.calls = 0

            def generate_structured(
                self,
                *,
                system_prompt: str,
                user_prompt: str,
                response_model: Any,
                **_: Any,
            ) -> Any:
                self.calls += 1
                phrase_lines = [
                    line for line in user_prompt.splitlines() if ": word" in line
                ]
                return response_model(
                    title="Clip Largo",
                    hook_banner="MULTI LOTE",
                    phrases=[
                        {
                            "phrase_index": idx,
                            "translated_text": f"palabra_{self.calls}_{idx}",
                        }
                        for idx in range(len(phrase_lines))
                    ],
                )

        provider = _CountingProvider()
        res = translate_clip(
            clip,
            "Spanish",
            provider=provider,
            max_words_per_phrase=1,
            max_input_tokens=80,
        )
        assert provider.calls >= 2
        assert res.phrases_translated == 6
        assert len(res.words) == 6
        for idx, tok in enumerate(res.words):
            assert tok.end >= tok.start
            if idx > 0:
                assert tok.start >= res.words[idx - 1].end


class TestViralCoverExtractor:
    """Tests for pure-NumPy sharpness scoring, MediaPipe face scoring, and FFmpeg JPG export."""

    def test_sharpness_expressiveness_and_scoring_fallback(self) -> None:
        flat = np.full((64, 64, 3), 120, dtype=np.uint8)
        lap_flat, std_flat = compute_frame_sharpness(flat)
        assert lap_flat == 0.0
        assert std_flat == 0.0

        checker = np.zeros((64, 64, 3), dtype=np.uint8)
        checker[::2, ::2] = 255
        checker[1::2, 1::2] = 255
        lap_sharp, std_sharp = compute_frame_sharpness(checker)
        assert lap_sharp > 1000.0
        assert std_sharp > 100.0

        quiet_small = DetectedFace(
            x_min=0.4,
            y_min=0.4,
            width=0.1,
            height=0.1,
            center_x=0.45,
            center_y=0.45,
            area=0.01,
            confidence=0.9,
            jaw_open=0.02,
        )
        expressive_big = DetectedFace(
            x_min=0.3,
            y_min=0.2,
            width=0.35,
            height=0.4,
            center_x=0.475,
            center_y=0.4,
            area=0.14,
            confidence=0.98,
            jaw_open=0.82,
        )
        assert compute_face_expressiveness([expressive_big]) > compute_face_expressiveness(
            [quiet_small]
        )

        # Fallback with zero faces picks sharpest high-contrast frame
        best_no_face, scored_no_face = score_frame_candidates(
            [
                (0, 0.0, 0.0, 10.0, 5.0, False),
                (1, 1.0, 0.0, 1500.0, 80.0, False),
                (2, 2.0, 0.0, 200.0, 20.0, False),
            ]
        )
        assert best_no_face == 1
        assert not scored_no_face[best_no_face].has_face

        # With faces, expressive + sharp face wins
        best_with_face, _ = score_frame_candidates(
            [
                (0, 0.0, 0.1, 1200.0, 70.0, True),
                (1, 1.0, 0.9, 1300.0, 75.0, True),
                (2, 2.0, 0.0, 1400.0, 80.0, False),
            ]
        )
        assert best_with_face == 1

        with pytest.raises(CoverExtractionError):
            score_frame_candidates([])

    def test_extract_cover_frame_real_ffmpeg_and_hook_overlay(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "cover dir"
        work_dir.mkdir(parents=True, exist_ok=True)
        src_clip = work_dir / "sharpness_test.mp4"

        # 0..1.5s solid flat black (zero sharpness), 1.5..3.0s crisp testsrc2 pattern
        _run_ffmpeg_cmd(
            [
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=720x1280:r=25:d=1.5",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=720x1280:r=25:d=1.5",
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
                str(src_clip),
            ]
        )

        cover_plain = work_dir / "plain_cover.jpg"
        res_plain = extract_cover_frame(src_clip, cover_plain)
        assert Path(res_plain.output_path).is_file()
        assert res_plain.width == 720 and res_plain.height == 1280
        assert res_plain.timestamp >= 1.2
        assert res_plain.file_size_bytes > 1000
        assert cover_plain.read_bytes()[:2] == b"\xff\xd8"
        assert res_plain.hook_text_applied is None

        cover_hook = work_dir / "sub's dir" / "hook_cover.jpg"
        res_hook = extract_cover_frame(
            src_clip,
            cover_hook,
            hook_text="DON'T MISS THIS: 100% TRUTH",
            brand_kit=BrandKit(),
        )
        assert Path(res_hook.output_path).is_file()
        assert res_hook.width == 720 and res_hook.height == 1280
        assert res_hook.hook_text_applied == "DON'T MISS THIS: 100% TRUTH"
        assert cover_hook.read_bytes()[:2] == b"\xff\xd8"
        assert cover_hook.read_bytes() != cover_plain.read_bytes()

    def test_extract_cover_frame_prefers_expressive_face_frame(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src_clip = tmp_path / "face_cover.mp4"
        _run_ffmpeg_cmd(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=640x360:r=25:d=2.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(src_clip),
            ]
        )

        class _FakeLandmarker:
            def __enter__(self) -> _FakeLandmarker:
                return self

            def __exit__(self, *_: Any) -> None:
                return None

            def detect_for_video(self, _image: Any, timestamp_ms: int) -> Any:
                # Peak jawOpen around 1300ms
                jaw = 0.88 if 1100 <= timestamp_ms <= 1600 else 0.03
                return SimpleNamespace(
                    face_landmarks=[
                        [
                            SimpleNamespace(x=0.35, y=0.25, presence=0.95, visibility=None),
                            SimpleNamespace(x=0.65, y=0.65, presence=0.95, visibility=None),
                        ]
                    ],
                    face_blendshapes=[[SimpleNamespace(category_name="jawOpen", score=jaw)]],
                )

        monkeypatch.setattr(
            "src.cover_extractor.create_face_landmarker",
            lambda *args, **kwargs: _FakeLandmarker(),
        )
        out_jpg = tmp_path / "best_face.jpg"
        res = extract_cover_frame(src_clip, out_jpg, sample_fps=2.0)
        assert res.has_face is True
        assert 0.8 <= res.timestamp <= 1.8
        assert out_jpg.is_file() and out_jpg.read_bytes()[:2] == b"\xff\xd8"
