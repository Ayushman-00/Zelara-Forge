"""Unit, integration, and live-FFmpeg tests for renderer, pipeline, and headless CLI."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

import cli
from src.ass_builder import FontConfig, load_brand_preset
from src.config import (
    AppSettings,
    BRollConfig,
    HighlightConfig,
    RenderConfig,
    TrackingConfig,
    load_settings,
)
from src.contracts import (
    AnalyzeResult,
    BrandKit,
    BRollCue,
    ClipCandidate,
    KeepInterval,
    LayoutKeyframe,
    LayoutPlan,
    RenderRequest,
    RenderResult,
    Transcript,
    TranscriptSegment,
    WordToken,
)
from src.ffmpeg_utils import (
    escape_ffmpeg_filter_path,
    resolve_ffmpeg_binary,
    resolve_ffprobe_binary,
)
from src.hw_encoder import EncoderSelection
from src.pipeline import analyze, render_selected, resolve_brand_kit
from src.reframer import (
    build_screenshare_pip_metadata,
    build_split_screen_metadata,
    detect_active_speakers_in_shot,
)
from src.renderer import (
    MediaProbeInfo,
    RenderError,
    build_single_pass_filtergraph,
    compute_punch_zoom_intervals,
    extract_profanity_intervals,
    render_clip,
    resolve_background_path,
    resolve_brand_clip_path,
    resolve_music_path,
)
from src.timeline import TimelineMapper
from src.vision_probe import DetectedFace, FrameObservation, ShotInterval, VisionProbeResult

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


def _word(text: str, start: float, end: float) -> WordToken:
    return WordToken(word=text, start=start, end=end, probability=0.95)


def _ffprobe_info(path: Path) -> tuple[int, int, float, bool, bool]:
    ffprobe = resolve_ffprobe_binary()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,sample_rate,duration:format=duration",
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
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    assert v_streams, f"No video stream in {path}"
    w = int(v_streams[0]["width"])
    h = int(v_streams[0]["height"])
    dur = float(data["format"]["duration"])
    if a_streams:
        assert int(a_streams[0]["sample_rate"]) == 48000
        v_dur = float(v_streams[0]["duration"])
        a_dur = float(a_streams[0]["duration"])
        assert abs(v_dur - a_dur) < 0.05
    return w, h, dur, bool(v_streams), bool(a_streams)


def _generate_av_mp4(
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_sec: float = 4.0,
    with_audio: bool = True,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s={width}x{height}:rate={fps}:duration={duration_sec}",
    ]
    if with_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=44100:duration={duration_sec}",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
            ]
        )
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ]
    )
    proc = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


def _generate_mp3(out_path: Path, *, freq: float = 220.0, duration_sec: float = 1.5) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=44100:duration={duration_sec}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(out_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


def _make_face(center_x: float, center_y: float = 0.5, jaw_open: float = 0.1) -> DetectedFace:
    w, h = 0.14, 0.22
    return DetectedFace(
        face_index=0,
        x_min=max(0.0, min(1.0 - w, center_x - w / 2)),
        y_min=max(0.0, min(1.0 - h, center_y - h / 2)),
        width=w,
        height=h,
        center_x=center_x,
        center_y=center_y,
        area=w * h,
        confidence=0.98,
        jaw_open=jaw_open,
    )


class TestBuildSinglePassFiltergraph:
    """Verify filtergraph construction across jump-cuts, framing, B-roll, ASS, watermark, audio."""

    def test_full_feature_filtergraph_with_spaced_windows_paths(self, tmp_path: Path) -> None:
        spaced_dir = tmp_path / "dir with spaces" / "sub's folder"
        spaced_dir.mkdir(parents=True)

        sendcmd_path = spaced_dir / "crop cmds.txt"
        sendcmd_path.write_text("0.000 [enter] crop@cam x 500;\n", encoding="utf-8")

        ass_path = spaced_dir / "clip captions.ass"
        ass_path.write_text("[Script Info]\n", encoding="utf-8")

        fonts_dir = spaced_dir / "fonts dir"
        fonts_dir.mkdir()

        broll_mp4 = spaced_dir / "broll asset.mp4"
        broll_mp4.write_bytes(b"fake-mp4")

        music_mp3 = spaced_dir / "bg music.mp3"
        music_mp3.write_bytes(b"fake-mp3")

        keeps = [KeepInterval(start=1.0, end=3.0), KeepInterval(start=5.0, end=8.0)]
        mapper = TimelineMapper(keeps)
        assert mapper.output_duration == pytest.approx(5.0)

        plan = LayoutPlan(
            clip_id="c1",
            source_width=1920,
            source_height=1080,
            target_width=1080,
            target_height=1920,
            layout_mode="single_crop",
            keyframes=[LayoutKeyframe(timestamp=1.5, center_x=0.35)],
        )
        cues = [
            BRollCue(
                start=2.0,
                end=6.5,  # spans jump-cut -> mapped to [1.0, 3.5]
                query="rocket",
                asset_path=str(broll_mp4),
                opacity=0.80,
            ),
            BRollCue(
                start=3.2,
                end=4.5,  # completely inside cut gap -> excluded
                query="cut out",
                asset_path=str(broll_mp4),
            ),
            BRollCue(
                start=5.5,
                end=7.0,  # missing file -> excluded
                query="missing",
                asset_path=str(spaced_dir / "does_not_exist.mp4"),
            ),
        ]
        kit = BrandKit(watermark_text="@Creator: Live's 100%", watermark_opacity=0.75)
        font_cfg = FontConfig(
            requested_font="Montserrat-Black",
            resolved_font="Arial Black",
            font_dir=fonts_dir,
            font_file=None,
            used_fallback=True,
        )

        fg = build_single_pass_filtergraph(
            keep_intervals=keeps,
            timeline_mapper=mapper,
            layout_plan=plan,
            sendcmd_path=sendcmd_path,
            broll_cues=cues,
            captions_path=ass_path,
            font_config=font_cfg,
            brand_kit=kit,
            music_path=music_mp3,
            music_volume=0.22,
            duck_threshold=0.03,
            duck_ratio=6.0,
        )

        fc = fg.filter_complex
        # Jump-cut trim/atrim + concat
        assert "[0:v]trim=start=1.000000:end=3.000000,setpts=PTS-STARTPTS[vseg_0]" in fc
        assert "[0:a]atrim=start=1.000000:end=3.000000,asetpts=PTS-STARTPTS[aseg_0]" in fc
        assert "[0:v]trim=start=5.000000:end=8.000000,setpts=PTS-STARTPTS[vseg_1]" in fc
        assert "[vseg_0][aseg_0][vseg_1][aseg_1]concat=n=2:v=1:a=1[vcut][acut]" in fc

        # Escaped sendcmd & ass + fontsdir
        assert f"sendcmd=f={escape_ffmpeg_filter_path(sendcmd_path)}" in fc
        assert "crop@cam=w=ih*9/16:h=ih:x=0:y=0[vframed]" in fc
        assert "[vframed]scale=1080:1920:flags=lanczos,setsar=1[vbase]" in fc
        assert (
            f"ass={escape_ffmpeg_filter_path(ass_path)}:fontsdir={escape_ffmpeg_filter_path(fonts_dir)}"
            in fc
        )

        # B-roll overlay mapped to [1.0, 3.5] with opacity and -stream_loop -1 input
        assert len(fg.broll_cues_applied) == 1
        assert "[1:v]trim=start=0:end=2.500000,setpts=PTS-STARTPTS+1.000000/TB" in fc
        assert "colorchannelmixer=aa=0.800[broll_0]" in fc
        assert "overlay=0:0:enable='between(t,1.000000,3.500000)':eof_action=pass" in fc

        # Text watermark
        assert "drawtext=" in fc
        assert "expansion=none" in fc

        # Fast default voice chain + sidechaincompress music ducking (zero afftdn/loudnorm stall)
        assert (
            "[acut]aformat=sample_rates=48000:channel_layouts=stereo,"
            "highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
            "alimiter=limit=0.95[avoice]"
        ) in fc
        assert "afftdn" not in fc
        assert "loudnorm" not in fc
        assert "[avoice]asplit=2[av_sc][av_mix]" in fc
        assert "[2:a]atrim=start=0:end=5.000000,asetpts=PTS-STARTPTS" in fc
        assert "volume=0.220[amusic]" in fc
        assert (
            "[amusic][av_sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250[aducked]"
            in fc
        )
        assert "[av_mix][aducked]amix=inputs=2:duration=first:dropout_transition=2[aout]" in fc

        assert fg.extra_input_args == [
            "-stream_loop",
            "-1",
            "-i",
            str(broll_mp4),
            "-stream_loop",
            "-1",
            "-i",
            str(music_mp3.resolve()),
        ]

    def test_split_screen_and_screenshare_pip_filtergraphs_and_image_watermark(
        self, tmp_path: Path
    ) -> None:
        shot = ShotInterval(shot_index=0, start=0.0, end=2.0)
        split_frames = [
            FrameObservation(
                frame_index=i,
                timestamp=i * 0.4,
                faces=[_make_face(0.20, 0.45), _make_face(0.80, 0.45)],
            )
            for i in range(5)
        ]
        split_analysis = detect_active_speakers_in_shot(shot, split_frames)
        split_meta = build_split_screen_metadata(
            split_analysis,
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
        )
        split_plan = LayoutPlan(
            clip_id="split",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            layout_mode="split_vertical_2speaker",
            split_metadata=split_meta,
        )

        wm_png = tmp_path / "logo.png"
        wm_png.write_bytes(b"png-bytes")
        fg_split = build_single_pass_filtergraph(
            keep_intervals=[KeepInterval(start=0.0, end=2.0)],
            layout_plan=split_plan,
            brand_kit=BrandKit(watermark_path=str(wm_png), watermark_opacity=0.6),
        )
        assert "vstack=inputs=2[vframed]" in fg_split.filter_complex
        assert "[1:v]format=rgba,colorchannelmixer=aa=0.600[vwm]" in fg_split.filter_complex
        assert "overlay=W-w-40:40[vout]" in fg_split.filter_complex
        assert "[avoice]anull[aout]" in fg_split.filter_complex
        assert fg_split.extra_input_args == ["-i", str(wm_png.resolve())]

        pip_frames = [
            FrameObservation(
                frame_index=i,
                timestamp=i * 0.4,
                faces=[
                    DetectedFace(
                        face_index=0,
                        x_min=0.80,
                        y_min=0.72,
                        width=0.12,
                        height=0.18,
                        center_x=0.86,
                        center_y=0.81,
                        area=0.0216,
                        confidence=0.95,
                        jaw_open=0.3,
                    )
                ],
            )
            for i in range(5)
        ]
        pip_analysis = detect_active_speakers_in_shot(shot, pip_frames)
        pip_meta = build_screenshare_pip_metadata(
            pip_analysis,
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
        )
        pip_plan = LayoutPlan(
            clip_id="pip",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            layout_mode="screenshare_pip",
            pip_metadata=pip_meta,
        )
        fg_pip = build_single_pass_filtergraph(
            keep_intervals=[KeepInterval(start=0.0, end=2.0)],
            layout_plan=pip_plan,
        )
        assert "force_original_aspect_ratio=decrease" in fg_pip.filter_complex
        assert "[vbg][vpip]overlay=" in fg_pip.filter_complex
        assert "[vframed]scale=1080:1920:flags=lanczos,setsar=1[vout]" in fg_pip.filter_complex

    def test_resolve_music_path_finds_relative_and_music_dir_files(self, tmp_path: Path) -> None:
        music_dir = tmp_path / "music_lib"
        music_dir.mkdir()
        track = music_dir / "lofi.mp3"
        track.write_bytes(b"mp3-data")

        settings = AppSettings(paths={"music": music_dir})
        assert resolve_music_path(BrandKit(music_track="lofi.mp3"), settings=settings) == (
            track.resolve()
        )
        assert resolve_music_path(BrandKit(music_track=str(track)), settings=settings) == (
            track.resolve()
        )
        assert resolve_music_path(BrandKit(music_track="missing.mp3"), settings=settings) is None

    def test_v22_retention_split_punch_zoom_profanity_and_intro_outro_filtergraph(
        self, tmp_path: Path
    ) -> None:
        bg_dir = tmp_path / "backgrounds"
        bg_dir.mkdir()
        bg_file = bg_dir / "subway.mp4"
        bg_file.write_bytes(b"bg-mp4")

        intro_file = tmp_path / "intro.mp4"
        intro_file.write_bytes(b"intro-mp4")
        outro_file = tmp_path / "outro.mp4"
        outro_file.write_bytes(b"outro-mp4")
        music_file = tmp_path / "beat.mp3"
        music_file.write_bytes(b"beat-mp3")

        settings = AppSettings(paths={"backgrounds": bg_dir})
        assert resolve_background_path("subway.mp4", settings=settings) == bg_file.resolve()
        with pytest.raises(ValueError, match="Invalid retention background"):
            resolve_background_path("../escape.mp4", settings=settings)
        with pytest.raises(FileNotFoundError):
            resolve_background_path("nonexistent.mp4", settings=settings)
        assert resolve_brand_clip_path("missing_intro.mp4", settings=settings) is None

        keeps = [KeepInterval(start=0.0, end=2.0), KeepInterval(start=3.0, end=12.0)]
        mapper = TimelineMapper(keeps)
        assert mapper.output_duration == pytest.approx(11.0)

        words = [
            _word("Classic", 0.2, 0.5),  # benign 'ass' substring -> MUST NOT bleep
            _word("Shit!", 0.6, 1.0),  # profane -> remapped [0.6, 1.0]
            _word("cut_fuck", 2.2, 2.7),  # inside cut gap -> ignored
            _word("fuck", 2.2, 2.7),  # inside cut gap -> ignored
            _word("class", 3.5, 4.0),  # benign 'ass' -> MUST NOT bleep
            _word("assistant", 4.1, 4.5),  # benign -> MUST NOT bleep
            _word("cocktail", 4.6, 5.0),  # benign -> MUST NOT bleep
            _word("dickens", 5.1, 5.5),  # benign -> MUST NOT bleep
            _word("secret", 6.0, 6.4),  # emphasis -> remapped [5.0, 5.85]
            _word("asshole,", 8.0, 8.6),  # profane -> remapped [7.0, 7.6]
        ]

        bleep_spans = extract_profanity_intervals(words, mapper)
        assert bleep_spans == [
            (pytest.approx(0.6), pytest.approx(1.0)),
            (pytest.approx(7.0), pytest.approx(7.6)),
        ]

        punch_spans = compute_punch_zoom_intervals(words, ["secret"], mapper)
        assert punch_spans == [(pytest.approx(5.0), pytest.approx(5.85))]

        # Empty emphasis words fall back to periodic 1.0s holds every 7.0s
        periodic_spans = compute_punch_zoom_intervals(words, [], mapper)
        assert periodic_spans == [(pytest.approx(7.0), pytest.approx(8.0))]

        plan_4_5 = LayoutPlan(
            clip_id="ret-4-5",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1350,
            aspect_ratio="4:5",
            mode="retention_split",
            layout_mode="retention_split",
            retention_background="subway.mp4",
        )
        fg = build_single_pass_filtergraph(
            keep_intervals=keeps,
            timeline_mapper=mapper,
            aspect_ratio="4:5",
            fps=30,
            layout_plan=plan_4_5,
            brand_kit=BrandKit(intro_clip=str(intro_file), outro_clip=str(outro_file)),
            music_path=music_file,
            music_volume=0.20,
            punch_zoom_enabled=True,
            profanity_bleep_enabled=True,
            words=words,
            emphasis_words=["secret"],
            intro_path=intro_file,
            intro_info=MediaProbeInfo(
                width=1920, height=1080, duration_sec=1.2, has_video=True, has_audio=False
            ),
            outro_path=outro_file,
            outro_info=MediaProbeInfo(
                width=720, height=1280, duration_sec=0.8, has_video=True, has_audio=True
            ),
            settings=settings,
        )
        fc = fg.filter_complex

        # 4:5 even split heights: 674 + 676 = 1350
        assert "crop=1080:674" in fc
        assert "crop=1080:676" in fc
        assert "trim=duration=11.000000,setpts=PTS-STARTPTS,fps=30" in fc
        assert "vstack=inputs=2:shortest=1[vframed]" in fc
        assert "-stream_loop" in fg.extra_input_args
        assert "[1:a]" not in fc  # background clip audio never referenced

        # Safe punch-in zoom via split + scale + crop + overlay (never zoompan)
        assert "zoompan" not in fc
        assert "scale=trunc(iw*1.07/2)*2:trunc(ih*1.07/2)*2" in fc
        assert "crop=1080:1350:(iw-1080)/2:(ih-1350)/2" in fc
        assert "overlay=0:0:enable='between(t,5.000000,5.850000)'" in fc

        # Profanity mute + 1000Hz sine bleep + normalize=0
        assert (
            "volume=0:enable='between(t,0.600000,1.000000)+between(t,7.000000,7.600000)':"
            "eval=frame"
        ) in fc
        assert "asetnsamples=n=1024:p=0" in fc
        assert "sine=frequency=1000:sample_rate=48000:duration=11.000000" in fc
        assert (
            "volume='if(between(t,0.600000,1.000000)+between(t,7.000000,7.600000),0.20,0)':"
            "eval=frame"
        ) in fc
        assert "amix=inputs=2:duration=first:normalize=0" in fc

        # Silent intro gets anullsrc 48kHz stereo, normalized & concatenated AFTER main chain
        assert "anullsrc=channel_layout=stereo:sample_rate=48000,atrim=duration=1.200000" in fc
        assert (
            "[vintro_norm][aintro_norm][vmain_norm][amain_norm]"
            "[voutro_norm][aoutro_norm]concat=n=3:v=1:a=1[vout][aout]"
        ) in fc
        assert fg.output_duration == pytest.approx(13.0)

        # retention_split without background fails loudly
        with pytest.raises(RenderError, match="retention_background"):
            build_single_pass_filtergraph(
                keep_intervals=keeps,
                layout_plan=LayoutPlan(mode="retention_split", layout_mode="retention_split"),
                settings=settings,
            )


class TestRenderClipMockedAndLive:
    """Test single-pass render_clip subprocess guarantees and live FFmpeg execution."""

    def test_render_clip_missing_source_fails_loudly(self, tmp_path: Path) -> None:
        req = RenderRequest(
            job_id="job-missing",
            source_path=str(tmp_path / "nonexistent.mp4"),
            clip=ClipCandidate(clip_id="clip-01", start=0.0, end=5.0),
            output_path=str(tmp_path / "out.mp4"),
        )
        with pytest.raises(FileNotFoundError):
            render_clip(req)

    def test_render_clip_single_subprocess_and_filter_complex_script_cleanup(
        self, tmp_path: Path
    ) -> None:
        src_mp4 = tmp_path / "source.mp4"
        src_mp4.write_bytes(b"dummy-source")
        out_mp4 = tmp_path / "out" / "short_01.mp4"
        work_dir = tmp_path / "work"

        words = [
            _word("First", 1.0, 1.4),
            _word("uh", 1.5, 1.8),
            _word("Second", 2.0, 2.5),
        ]
        clip = ClipCandidate(
            clip_id="clip-01",
            start=0.5,
            end=3.0,
            hook_banner="WATCH THIS HOOK",
            words=words,
        )
        plan = LayoutPlan(
            clip_id="clip-01",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            keyframes=[LayoutKeyframe(timestamp=1.2, center_x=0.4)],
        )
        req = RenderRequest(
            job_id="job-mock",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            layout_plan=plan,
            brand_kit=load_brand_preset("spotlight"),
            output_path=str(out_mp4),
            fps=30,
        )

        ffmpeg_calls: list[list[str]] = []
        captured_scripts: list[str] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            ffmpeg_calls.append(cmd)
            assert "-filter_complex_script" in cmd
            assert "-filter_complex" not in cmd
            script_idx = cmd.index("-filter_complex_script") + 1
            script_path = Path(cmd[script_idx])
            assert script_path.is_file()
            captured_scripts.append(script_path.read_text(encoding="utf-8"))
            out_file = Path(cmd[-1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"rendered-mp4-bytes")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        encoder = EncoderSelection(
            codec="libx264",
            is_hardware=False,
            output_args=["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-threads", "4"],
        )

        with (
            patch(
                "src.renderer.probe_media_streams",
                side_effect=[
                    MediaProbeInfo(
                        width=1280, height=720, duration_sec=5.0, has_video=True, has_audio=True
                    ),
                    MediaProbeInfo(
                        width=1080, height=1920, duration_sec=1.35, has_video=True, has_audio=True
                    ),
                ],
            ),
            patch("src.renderer.subprocess.run", side_effect=fake_run),
        ):
            res = render_clip(req, encoder=encoder, ffmpeg_bin="ffmpeg", work_dir=work_dir)

        assert len(ffmpeg_calls) == 1
        assert res.encoder_used == "libx264"
        assert res.output_path == str(out_mp4)
        assert res.captions_path == str(out_mp4.with_suffix(".ass"))
        assert Path(res.captions_path).is_file()
        assert res.file_size_bytes == len(b"rendered-mp4-bytes")
        assert res.duration_sec == pytest.approx(1.35)
        assert "sendcmd=f=" in captured_scripts[0]
        assert "ass=" in captured_scripts[0]
        # Temp render directories inside work_dir are cleaned up after render.
        assert list(work_dir.glob("shorts_render_*")) == []

    def test_live_ffmpeg_single_pass_render_in_spaced_directory(self, tmp_path: Path) -> None:
        spaced_root = tmp_path / "dir with spaces"
        src_mp4 = _generate_av_mp4(
            spaced_root / "input source.mp4",
            width=1280,
            height=720,
            fps=30,
            duration_sec=4.0,
            with_audio=True,
        )
        broll_mp4 = _generate_av_mp4(
            spaced_root / "broll 24fps.mp4",
            width=720,
            height=1280,
            fps=24,
            duration_sec=1.0,
            with_audio=False,
        )
        music_mp3 = _generate_mp3(spaced_root / "bg music.mp3", freq=220.0, duration_sec=1.0)

        # Words split into two kept runs by a >0.55s silence gap + filler word
        words = [
            _word("Watch", 0.30, 0.70),
            _word("this", 0.75, 1.10),
            _word("um", 1.25, 1.50),
            _word("magic", 2.40, 2.85),
            _word("now!", 2.90, 3.30),
        ]
        # Keep intervals: [0.20, 1.20] (1.0s) and [2.30, 3.40] (1.1s) -> 2.10s output
        clip = ClipCandidate(
            clip_id="live-01",
            start=0.0,
            end=4.0,
            hook_banner="LIVE SINGLE PASS",
            emphasis_words=["magic"],
            words=words,
        )
        plan = LayoutPlan(
            clip_id="live-01",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            layout_mode="single_crop",
            keyframes=[
                LayoutKeyframe(timestamp=0.40, center_x=0.25),
                LayoutKeyframe(timestamp=2.60, center_x=0.75),
            ],
        )
        broll_cue = BRollCue(
            start=0.70,
            end=2.70,  # overlaps both kept runs -> mapped to [0.50, 1.40] (0.90s)
            query="spark",
            asset_path=str(broll_mp4),
            opacity=0.85,
        )
        kit = load_brand_preset("spotlight").model_copy(
            update={
                "music_track": str(music_mp3),
                "watermark_text": "@ShortsLab",
            }
        )
        out_mp4 = spaced_root / "final short.mp4"
        work_dir = spaced_root / "tmp work"

        req = RenderRequest(
            job_id="job-live",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            layout_plan=plan,
            broll_cues=[broll_cue],
            brand_kit=kit,
            output_path=str(out_mp4),
            fps=30,
        )
        encoder = EncoderSelection(
            codec="libx264",
            is_hardware=False,
            output_args=[
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ],
        )

        res = render_clip(req, encoder=encoder, work_dir=work_dir)
        assert out_mp4.is_file() and res.file_size_bytes > 5000
        assert res.captions_path is not None and Path(res.captions_path).is_file()
        ass_content = Path(res.captions_path).read_text(encoding="utf-8")
        assert "UH" not in ass_content
        assert "MAGIC" in ass_content
        assert list(work_dir.glob("shorts_render_*")) == []

        w, h, dur, has_v, has_a = _ffprobe_info(out_mp4)
        assert (w, h) == (1080, 1920)
        assert has_v is True and has_a is True
        # Post-jump-cut duration (~2.1s), strictly shorter than raw 4.0s clip
        assert dur == pytest.approx(2.10, abs=0.25)

    def test_live_ffmpeg_video_without_audio_stream_renders_cleanly(self, tmp_path: Path) -> None:
        silent_mp4 = _generate_av_mp4(
            tmp_path / "silent_src.mp4",
            width=1280,
            height=720,
            fps=15,
            duration_sec=1.5,
            with_audio=False,
        )
        out_mp4 = tmp_path / "silent_out.mp4"
        req = RenderRequest(
            job_id="job-silent",
            source_path=str(silent_mp4),
            clip=ClipCandidate(clip_id="silent-1", start=0.0, end=1.5),
            brand_kit=BrandKit(captions_enabled=False, hook_banner_enabled=False),
            output_path=str(out_mp4),
            fps=15,
            burn_captions=False,
        )
        encoder = EncoderSelection(
            codec="libx264",
            is_hardware=False,
            output_args=["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"],
        )
        res = render_clip(req, encoder=encoder)
        assert res.captions_path is None
        w, h, dur, has_v, has_a = _ffprobe_info(out_mp4)
        assert (w, h) == (1080, 1920)
        assert has_v is True and has_a is True
        assert dur == pytest.approx(1.5, abs=0.25)

    def test_clip_fields_drive_render_when_request_keeps_defaults(self, tmp_path: Path) -> None:
        src_mp4 = tmp_path / "src.mp4"
        src_mp4.write_bytes(b"src")
        bg_dir = tmp_path / "backgrounds"
        bg_dir.mkdir()
        bg_mp4 = bg_dir / "loop.mp4"
        bg_mp4.write_bytes(b"bg")

        settings = AppSettings(paths={"backgrounds": bg_dir})
        words = [_word("Hello", 0.0, 0.5), _word("shit", 0.6, 1.0), _word("world", 1.1, 1.8)]
        clip = ClipCandidate(
            clip_id="c-clip-driven",
            start=0.0,
            end=2.0,
            aspect_ratio="1:1",
            retention_background="loop.mp4",
            punch_zoom_enabled=True,
            profanity_bleep_enabled=True,
            words=words,
        )
        req = RenderRequest(
            job_id="job-clip-driven",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            brand_kit=BrandKit(captions_enabled=True, hook_banner_enabled=False),
            output_path=str(tmp_path / "out.mp4"),
        )
        captured_scripts: list[str] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            script_path = Path(cmd[cmd.index("-filter_complex_script") + 1])
            captured_scripts.append(script_path.read_text(encoding="utf-8"))
            out_file = Path(cmd[-1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"mp4")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        encoder = EncoderSelection(
            codec="libx264",
            is_hardware=False,
            output_args=["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"],
        )
        with (
            patch(
                "src.renderer.probe_media_streams",
                side_effect=[
                    MediaProbeInfo(
                        width=1280, height=720, duration_sec=2.0, has_video=True, has_audio=True
                    ),
                    MediaProbeInfo(
                        width=1080, height=1080, duration_sec=2.0, has_video=True, has_audio=True
                    ),
                ],
            ),
            patch("src.renderer.subprocess.run", side_effect=fake_run),
        ):
            res = render_clip(req, settings=settings, encoder=encoder, ffmpeg_bin="ffmpeg")

        fc = captured_scripts[0]
        assert "crop=1080:540" in fc
        assert "vstack=inputs=2:shortest=1[vframed]" in fc
        assert "crop=1080:1080:(iw-1080)/2:(ih-1080)/2" in fc
        assert "sine=frequency=1000" in fc
        ass_text = Path(res.captions_path or "").read_text(encoding="utf-8")
        assert "PlayResX: 1080" in ass_text
        assert "PlayResY: 1080" in ass_text


class TestPipelineAnalyzeAndRenderSelected:
    """Verify audio-first analyze, lazy section download, timestamp shifting, and frozen safety."""

    def test_analyze_never_downloads_video_and_render_selected_downloads_lazily(
        self, tmp_path: Path
    ) -> None:
        settings = AppSettings(
            groq_api_key="test-groq-key",
            pixabay_api_key="test-pixabay-key",
            paths={
                "downloads": tmp_path / "downloads",
                "raw": tmp_path / "raw",
                "clips": tmp_path / "clips",
                "final": tmp_path / "final",
                "logs": tmp_path / "logs",
            },
            highlight=HighlightConfig(
                top_candidates=1, min_duration_sec=20.0, max_duration_sec=75.0
            ),
            broll=BRollConfig(cache_dir=tmp_path / "broll_cache"),
        )

        audio_mp3 = tmp_path / "ingest_16k.mp3"
        audio_mp3.write_bytes(b"mp3-audio-bytes")

        source_words = [
            _word("Hook", 30.0, 30.5),
            _word("um", 30.6, 30.9),
            _word("payload", 31.1, 31.8),
            _word("payoff", 54.0, 55.0),
        ]
        transcript = Transcript(
            source_id="vid123",
            language="en",
            duration_sec=120.0,
            segments=[
                TranscriptSegment(
                    id=0,
                    start=30.0,
                    end=55.0,
                    text="Hook um payload payoff",
                    words=source_words,
                )
            ],
            words=source_words,
            text="Hook um payload payoff",
        )
        c1 = ClipCandidate(
            clip_id="clip-01",
            start=30.0,
            end=55.0,
            hook_banner="BIG HOOK",
            virality_score=91.0,
            broll_cues=[BRollCue(start=35.0, end=38.0, query="server rack")],
            words=source_words,
        )
        c2 = ClipCandidate(
            clip_id="clip-02",
            start=70.0,
            end=95.0,
            hook_banner="SECOND HOOK",
            virality_score=72.0,
            words=[_word("Later", 70.0, 71.0)],
        )

        ingest_stub = SimpleNamespace(
            source_id="vid123",
            source_url="https://youtube.com/watch?v=vid123",
            source_path="",
            audio_path=audio_mp3,
            title="Test Podcast",
            duration_sec=120.0,
            heatmap_peaks=[],
            vocal_peaks=[],
        )

        with (
            patch("src.pipeline.fetch_audio_and_signals", return_value=ingest_stub) as mock_ingest,
            patch("src.pipeline.transcribe_audio", return_value=transcript) as mock_transcribe,
            patch("src.pipeline.curate_highlights", return_value=[c1, c2]) as mock_curate,
            patch("src.pipeline.download_clip_section") as mock_dl_during_analyze,
        ):
            analysis = analyze(
                "https://youtube.com/watch?v=vid123",
                custom_prompt="focus on hooks",
                settings=settings,
                job_id="job-yt",
                transcription_client=MagicMock(),
                llm_provider=MagicMock(),
            )

        assert mock_ingest.call_count == 1
        assert mock_transcribe.call_count == 1
        assert mock_curate.call_count == 1
        mock_dl_during_analyze.assert_not_called()
        assert analysis.source_path == ""
        assert analysis.candidates[0].start == 30.0

        # Unknown clip_id raises ValueError cleanly before downloading anything
        with pytest.raises(ValueError, match="Unknown clip_id"):
            render_selected(analysis, clip_ids=["clip-99"], settings=settings)

        # Mock Pixabay HTTP transport + section download + vision + render_clip
        def pixabay_handler(request: httpx.Request) -> httpx.Response:
            if "pixabay.com/api/videos" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "total": 1,
                        "totalHits": 1,
                        "hits": [
                            {
                                "id": 555,
                                "duration": 4,
                                "pageURL": "https://pixabay.com/videos/id-555/",
                                "videos": {
                                    "large": {
                                        "url": "https://cdn.pixabay.com/555.mp4",
                                        "width": 1080,
                                        "height": 1920,
                                        "size": 12345,
                                    }
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(200, content=b"fake-pixabay-mp4")

        downloaded_sections: list[tuple[str, float, float, Path, float]] = []

        def fake_download_section(
            url: str,
            start_sec: float,
            end_sec: float,
            out_path: Path,
            pad_sec: float = 3.0,
            settings: AppSettings | None = None,
        ) -> Path:
            downloaded_sections.append((url, start_sec, end_sec, out_path, pad_sec))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"section-video")
            return out_path

        vision_stub = VisionProbeResult(
            source_path="section.mp4",
            source_width=1920,
            source_height=1080,
            duration_sec=25.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=25.0)],
            frames=[FrameObservation(frame_index=0, timestamp=0.0, faces=[_make_face(0.4)])],
        )

        captured_requests: list[RenderRequest] = []

        def fake_render(
            req: RenderRequest,
            *,
            settings: AppSettings | None = None,
            encoder: EncoderSelection | None = None,
        ) -> RenderResult:
            captured_requests.append(req)
            return RenderResult(
                job_id=req.job_id,
                clip_id=req.clip.clip_id,
                output_path=req.output_path,
                duration_sec=24.0,
                encoder_used="libx264",
            )

        with (
            httpx.Client(transport=httpx.MockTransport(pixabay_handler)) as broll_http,
            patch("src.pipeline.download_clip_section", side_effect=fake_download_section),
            patch("src.pipeline.probe_video_vision", return_value=vision_stub),
            patch("src.pipeline.render_clip", side_effect=fake_render),
        ):
            results = render_selected(
                analysis,
                brand_kit="pillbox",
                settings=settings,
                broll_client=broll_http,
            )

        # Only top_k=1 candidate downloaded lazily with pad_sec=0.0
        assert len(downloaded_sections) == 1
        assert downloaded_sections[0][1] == 30.0
        assert downloaded_sections[0][2] == 55.0
        assert downloaded_sections[0][4] == 0.0
        assert len(results) == 1
        assert len(captured_requests) == 1

        req = captured_requests[0]
        # Shifted by -30.0s into downloaded section time
        assert req.clip.start == 0.0
        assert req.clip.end == 25.0
        assert req.words[0].start == pytest.approx(0.0)
        assert req.words[0].end == pytest.approx(0.5)
        assert req.broll_cues[0].start == pytest.approx(5.0)
        assert req.broll_cues[0].end == pytest.approx(8.0)
        assert req.broll_cues[0].asset_path == str(tmp_path / "broll_cache" / "555.mp4")
        assert req.brand_kit.name == "pillbox"

        # Original AnalyzeResult remained frozen and unshifted
        assert analysis.candidates[0].start == 30.0
        assert analysis.candidates[0].broll_cues[0].start == 35.0
        assert analysis.candidates[0].broll_cues[0].asset_path is None
        with pytest.raises(ValidationError):
            analysis.candidates[0].start = 0.0  # type: ignore[misc]

    def test_render_selected_local_source_uses_zero_offset_without_section_download(
        self, tmp_path: Path
    ) -> None:
        local_video = tmp_path / "local_source.mp4"
        local_video.write_bytes(b"local-mp4")
        settings = AppSettings(
            paths={"final": tmp_path / "final", "raw": tmp_path / "raw"},
            render=RenderConfig(fps=30),
            tracking=TrackingConfig(),
        )
        words = [_word("Hello", 10.0, 10.5), _word("world", 10.6, 11.2)]
        clip = ClipCandidate(clip_id="clip-local", start=10.0, end=12.0, words=words)
        analysis = AnalyzeResult(
            job_id="job-local",
            source_path=str(local_video),
            audio_path=str(tmp_path / "audio.mp3"),
            duration_sec=20.0,
            transcript=Transcript(words=words, duration_sec=20.0),
            candidates=[clip],
        )
        vision_stub = VisionProbeResult(
            source_path=str(local_video),
            source_width=1920,
            source_height=1080,
            duration_sec=20.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=20.0)],
            frames=[],
        )
        captured: list[RenderRequest] = []

        def fake_render(req: RenderRequest, **_: object) -> RenderResult:
            captured.append(req)
            return RenderResult(
                job_id=req.job_id,
                clip_id=req.clip.clip_id,
                output_path=req.output_path,
                duration_sec=2.0,
                encoder_used="libx264",
            )

        with (
            patch("src.pipeline.download_clip_section") as mock_dl,
            patch("src.pipeline.probe_video_vision", return_value=vision_stub),
            patch("src.pipeline.render_clip", side_effect=fake_render),
        ):
            render_selected(
                analysis, settings=settings, jump_cuts_enabled=False, burn_captions=False
            )

        mock_dl.assert_not_called()
        assert len(captured) == 1
        assert captured[0].clip.start == 10.0
        assert captured[0].clip.end == 12.0
        assert captured[0].keep_intervals == [KeepInterval(start=10.0, end=12.0)]
        assert captured[0].burn_captions is False
        assert isinstance(resolve_brand_kit(None, settings=settings), BrandKit)


class TestHeadlessCLIAndGuardrails:
    """Test argparse parsing & execution for all 5 subcommands and zero GUI/banned imports."""

    def test_zero_gui_imports_and_zero_banned_terms(self) -> None:
        target_files = [
            PROJECT_ROOT / "src" / "renderer.py",
            PROJECT_ROOT / "src" / "pipeline.py",
            PROJECT_ROOT / "cli.py",
        ]
        forbidden_modules = {"tkinter", "customtkinter", "streamlit", "cv2", "ui", "core"}
        for py_file in target_files:
            content = py_file.read_text(encoding="utf-8")
            lower = content.lower()
            for term in _BANNED_TERMS:
                assert term not in lower, f"Banned term {term!r} found in {py_file}"

            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden_modules, f"Forbidden import {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    assert top not in forbidden_modules, f"Forbidden import {node.module}"

    def test_cli_subcommand_argument_parsing_and_dispatch(self, tmp_path: Path) -> None:
        parser = cli.build_parser()

        # 1. analyze
        args_analyze = parser.parse_args(
            ["analyze", "--source", "vid.mp4", "--prompt", "best quotes", "--output", "out.json"]
        )
        assert args_analyze.command == "analyze"
        assert args_analyze.source == "vid.mp4"
        assert args_analyze.prompt == "best quotes"
        assert args_analyze.output == "out.json"

        # 2. render
        args_render = parser.parse_args(
            [
                "render",
                "--analyze-file",
                "a.json",
                "--clips",
                "clip-01,clip-02",
                "--top-k",
                "2",
                "--preset",
                "neon",
                "--music",
                "beat.mp3",
                "--no-jump-cuts",
                "--no-captions",
                "--output-dir",
                "finals",
            ]
        )
        assert args_render.command == "render"
        assert args_render.clips == ["clip-01,clip-02"]
        assert args_render.no_jump_cuts is True
        assert args_render.no_captions is True

        # 3. run
        args_run = parser.parse_args(
            ["run", "--source", "https://youtu.be/abc", "--preset", "spotlight", "--top-k", "3"]
        )
        assert args_run.command == "run"
        assert args_run.top_k == 3

        # 4. upload
        args_upload = parser.parse_args(
            [
                "upload",
                "--file",
                "short.mp4",
                "--title",
                "My Short",
                "--description",
                "Desc",
                "--tags",
                "ai,shorts",
                "--privacy",
                "unlisted",
                "--publish-at",
                "2026-12-10T12:00:00Z",
                "--meta",
                "meta.json",
            ]
        )
        assert args_upload.command == "upload"
        assert args_upload.privacy == "unlisted"
        assert args_upload.publish_at == "2026-12-10T12:00:00Z"

        # 5. serve
        args_serve = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "9090"])
        assert args_serve.command == "serve"
        assert args_serve.host == "0.0.0.0"
        assert args_serve.port == 9090

        # Dispatch tests
        analyze_out = tmp_path / "analyze.json"
        sample_analyze = AnalyzeResult(
            job_id="job-cli",
            source_path="",
            audio_path=str(tmp_path / "a.mp3"),
            transcript=Transcript(),
            candidates=[ClipCandidate(clip_id="clip-01", start=0.0, end=25.0, title="Clip 1")],
        )
        sample_render = RenderResult(
            job_id="job-cli",
            clip_id="clip-01",
            output_path=str(tmp_path / "clip-01.mp4"),
            duration_sec=24.0,
            encoder_used="libx264",
        )

        with patch("cli.analyze", return_value=sample_analyze) as m_analyze:
            assert cli.main(["analyze", "--source", "v.mp4", "--output", str(analyze_out)]) == 0
            m_analyze.assert_called_once()
        assert analyze_out.is_file()

        with patch("cli.render_selected", return_value=[sample_render]) as m_render:
            rc = cli.main(
                [
                    "render",
                    "--analyze-file",
                    str(analyze_out),
                    "--clips",
                    "clip-01",
                    "--preset",
                    "spotlight",
                    "--music",
                    "track.mp3",
                    "--no-jump-cuts",
                    "--no-captions",
                    "--output-dir",
                    str(tmp_path / "out"),
                ]
            )
            assert rc == 0
            kw = m_render.call_args.kwargs
            assert kw["clip_ids"] == ["clip-01"]
            assert kw["brand_kit"].music_track == "track.mp3"
            assert kw["jump_cuts_enabled"] is False
            assert kw["burn_captions"] is False

        with (
            patch("cli.analyze", return_value=sample_analyze) as m_run_a,
            patch("cli.render_selected", return_value=[sample_render]) as m_run_r,
        ):
            assert cli.main(["run", "--source", "v.mp4", "--top-k", "1"]) == 0
            m_run_a.assert_called_once()
            m_run_r.assert_called_once()

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps({"title": "Meta Title", "hashtags": ["#tech", "#ai"]}),
            encoding="utf-8",
        )
        mock_uploader = MagicMock()
        mock_uploader.upload.return_value = {"id": "yt_123"}
        with patch("cli.get_uploader", return_value=mock_uploader):
            assert (
                cli.main(
                    [
                        "upload",
                        "--file",
                        "short.mp4",
                        "--meta",
                        str(meta_file),
                        "--privacy",
                        "private",
                    ]
                )
                == 0
            )
            mock_uploader.upload.assert_called_once_with(
                "short.mp4",
                {
                    "title": "Meta Title",
                    "hashtags": ["#tech", "#ai"],
                    "tags": ["tech", "ai"],
                    "privacy_status": "private",
                },
            )

        with patch("cli.uvicorn.run") as m_uvicorn:
            assert cli.main(["serve", "--host", "127.0.0.1", "--port", "8123"]) == 0
            m_uvicorn.assert_called_once()
            served_app = m_uvicorn.call_args.args[0]
            assert m_uvicorn.call_args.kwargs == {"host": "127.0.0.1", "port": 8123}
            assert isinstance(served_app, FastAPI)
            endpoints = {
                getattr(route, "path", ""): getattr(route, "endpoint", None)
                for route in served_app.routes
            }
            assert "/health" in endpoints and callable(endpoints["/health"])
            assert endpoints["/health"]() == {"status": "ok"}
            assert "/presets" in endpoints and callable(endpoints["/presets"])
            assert "spotlight" in endpoints["/presets"]()["presets"]


class TestFilterThreadsAndMusicOverrides:
    """Verify hardware-encoder FFmpeg filter thread capping and pipeline music overrides."""

    def test_render_config_filter_threads_default_and_yaml(self) -> None:
        assert RenderConfig().filter_threads == 2
        loaded = load_settings()
        assert loaded.render.filter_threads == 2
        with pytest.raises(ValidationError):
            RenderConfig(filter_threads=0)

    def test_hardware_encoder_injects_filter_thread_caps_and_libx264_omits_them(
        self, tmp_path: Path
    ) -> None:
        src_mp4 = tmp_path / "src.mp4"
        src_mp4.write_bytes(b"src")
        words = [_word("Hello", 0.0, 0.5), _word("world", 0.5, 1.0)]
        req = RenderRequest(
            job_id="job-threads",
            source_path=str(src_mp4),
            clip=ClipCandidate(clip_id="c1", start=0.0, end=1.0, words=words),
            words=words,
            brand_kit=BrandKit(captions_enabled=False, hook_banner_enabled=False),
            output_path=str(tmp_path / "out.mp4"),
            burn_captions=False,
        )

        captured_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            captured_cmds.append(list(cmd))
            out_file = Path(cmd[-1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"mp4-bytes")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        hw_encoder = EncoderSelection(
            codec="h264_nvenc",
            is_hardware=True,
            output_args=["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        sw_encoder = EncoderSelection(
            codec="libx264",
            is_hardware=False,
            output_args=[
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-threads",
                "4",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ],
        )
        probe_seq = [
            MediaProbeInfo(
                width=1280, height=720, duration_sec=2.0, has_video=True, has_audio=True
            ),
            MediaProbeInfo(
                width=1080, height=1920, duration_sec=1.0, has_video=True, has_audio=True
            ),
            MediaProbeInfo(
                width=1280, height=720, duration_sec=2.0, has_video=True, has_audio=True
            ),
            MediaProbeInfo(
                width=1080, height=1920, duration_sec=1.0, has_video=True, has_audio=True
            ),
        ]
        custom_settings = AppSettings(render=RenderConfig(filter_threads=3))

        with (
            patch("src.renderer.probe_media_streams", side_effect=probe_seq),
            patch("src.renderer.subprocess.run", side_effect=fake_run),
        ):
            render_clip(req, settings=custom_settings, encoder=hw_encoder, ffmpeg_bin="ffmpeg")
            render_clip(req, settings=custom_settings, encoder=sw_encoder, ffmpeg_bin="ffmpeg")

        hw_cmd, sw_cmd = captured_cmds
        assert "-filter_threads" in hw_cmd
        assert hw_cmd[hw_cmd.index("-filter_threads") + 1] == "3"
        assert "-filter_complex_threads" in hw_cmd
        assert hw_cmd[hw_cmd.index("-filter_complex_threads") + 1] == "3"

        assert "-filter_threads" not in sw_cmd
        assert "-filter_complex_threads" not in sw_cmd

    def test_resolve_brand_kit_and_render_selected_music_override(self, tmp_path: Path) -> None:
        base = BrandKit(name="custom", music_track="old.mp3", music_volume=0.30)
        cleared = resolve_brand_kit(base, music_track=None, music_volume=0.12, override_music=True)
        assert cleared.music_track is None
        assert cleared.music_volume == pytest.approx(0.12)

        local_video = tmp_path / "local.mp4"
        local_video.write_bytes(b"mp4")
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        track = music_dir / "beat.mp3"
        track.write_bytes(b"mp3")
        settings = AppSettings(
            paths={"final": tmp_path / "final", "music": music_dir, "raw": tmp_path / "raw"},
            render=RenderConfig(fps=30),
            tracking=TrackingConfig(),
        )
        words = [_word("Go", 0.0, 0.5), _word("now", 0.5, 1.0)]
        analysis = AnalyzeResult(
            job_id="job-music-pipe",
            source_path=str(local_video),
            audio_path=str(tmp_path / "a.mp3"),
            duration_sec=2.0,
            transcript=Transcript(words=words, duration_sec=2.0),
            candidates=[ClipCandidate(clip_id="c1", start=0.0, end=1.0, words=words)],
        )
        vision_stub = VisionProbeResult(
            source_path=str(local_video),
            source_width=1920,
            source_height=1080,
            duration_sec=2.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=2.0)],
            frames=[],
        )
        captured: list[RenderRequest] = []

        def fake_render(req: RenderRequest, **_: object) -> RenderResult:
            captured.append(req)
            return RenderResult(
                job_id=req.job_id,
                clip_id=req.clip.clip_id,
                output_path=req.output_path,
                duration_sec=1.0,
                encoder_used="libx264",
            )

        with (
            patch("src.pipeline.probe_video_vision", return_value=vision_stub),
            patch("src.pipeline.render_clip", side_effect=fake_render),
        ):
            render_selected(
                analysis,
                brand_kit=base,
                settings=settings,
                music_track=str(track),
                music_volume=0.14,
            )
            render_selected(
                analysis,
                brand_kit=base,
                settings=settings,
                music_track=None,
                music_volume=0.10,
            )

        assert captured[0].brand_kit.music_track == str(track)
        assert captured[0].brand_kit.music_volume == pytest.approx(0.14)
        assert captured[1].brand_kit.music_track is None
        assert captured[1].brand_kit.music_volume == pytest.approx(0.10)


class TestPhase11RuntimeDefaultsAndCaches:
    """Verify fast mastering, faststart/hwaccel flags, PID hook, sync lock, and vision cache."""

    def test_fast_vs_broadcast_audio_mastering_chains(self) -> None:
        from src.config import AudioConfig

        keeps = [KeepInterval(start=0.0, end=3.0)]
        fg_fast = build_single_pass_filtergraph(
            keep_intervals=keeps,
            has_audio=True,
            settings=AppSettings(audio=AudioConfig(mastering_mode="fast")),
        )
        assert (
            "highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
            "alimiter=limit=0.95[avoice]"
        ) in fg_fast.filter_complex
        assert "afftdn" not in fg_fast.filter_complex
        assert "loudnorm" not in fg_fast.filter_complex

        fg_broadcast = build_single_pass_filtergraph(
            keep_intervals=keeps,
            has_audio=True,
            settings=AppSettings(audio=AudioConfig(mastering_mode="broadcast")),
        )
        assert "afftdn=nf=-25" in fg_broadcast.filter_complex
        assert "loudnorm=I=-14:TP=-1.5:LRA=11" in fg_broadcast.filter_complex

    def test_movflags_faststart_and_hwaccel_auto_on_real_file_input(
        self, tmp_path: Path
    ) -> None:
        from src.renderer import _is_real_file_input

        src = tmp_path / "real.mp4"
        src.write_bytes(b"fake-video-bytes")
        assert _is_real_file_input(src) is True
        assert _is_real_file_input("lavfi:testsrc=duration=1") is False
        assert _is_real_file_input("testsrc=size=320x240") is False
        assert _is_real_file_input("color=black:s=320x240") is False

        req = RenderRequest(
            job_id="job-faststart",
            source_path=str(src),
            clip=ClipCandidate(clip_id="c1", start=0.0, end=1.0),
            brand_kit=BrandKit(captions_enabled=False, hook_banner_enabled=False),
            output_path=str(tmp_path / "out.mp4"),
            burn_captions=False,
            collection="launch",
        )
        # Deliberately omit -movflags from encoder args to confirm render_clip appends it.
        encoder = EncoderSelection(
            codec="libx264",
            is_hardware=False,
            output_args=["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-threads", "4"],
        )
        captured_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            captured_cmds.append(list(cmd))
            Path(cmd[-1]).write_bytes(b"mp4")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        with (
            patch(
                "src.renderer.probe_media_streams",
                side_effect=[
                    MediaProbeInfo(
                        width=1280, height=720, duration_sec=2.0, has_video=True, has_audio=True
                    ),
                    MediaProbeInfo(
                        width=1080,
                        height=1920,
                        duration_sec=1.0,
                        has_video=True,
                        has_audio=True,
                        video_duration_sec=1.000,
                        audio_duration_sec=1.012,
                    ),
                ],
            ),
            patch("src.renderer.subprocess.run", side_effect=fake_run),
        ):
            res = render_clip(req, settings=AppSettings(), encoder=encoder, ffmpeg_bin="ffmpeg")

        cmd = captured_cmds[0]
        assert "-hwaccel" in cmd
        assert cmd[cmd.index("-hwaccel") + 1] == "auto"
        assert cmd.index("-hwaccel") < cmd.index("-i")
        assert "-movflags" in cmd
        assert cmd[cmd.index("-movflags") + 1] == "+faststart"
        assert res.collection == "launch"
        assert res.video_duration_sec == pytest.approx(1.0)
        assert res.audio_duration_sec == pytest.approx(1.012)
        assert res.av_duration_delta_sec == pytest.approx(0.012)

    def test_active_pid_registry_hook_and_scoped_cancel(self) -> None:
        from src.renderer import (
            cancel_active_processes,
            list_active_process_pids,
            register_active_process,
            unregister_active_process,
        )

        p_alpha = MagicMock()
        p_alpha.pid = 999001
        p_alpha.poll.return_value = None
        p_alpha.stdin = None
        p_alpha.stdout = MagicMock()
        p_alpha.stderr = MagicMock()

        p_beta = MagicMock()
        p_beta.pid = 999002
        p_beta.poll.return_value = None
        p_beta.stdin = None
        p_beta.stdout = MagicMock()
        p_beta.stderr = MagicMock()

        try:
            register_active_process(p_alpha, scope="alpha")
            register_active_process(p_beta, scope="beta")
            assert 999001 in list_active_process_pids("alpha")
            assert 999002 not in list_active_process_pids("alpha")

            killed_alpha = cancel_active_processes("alpha")
            assert killed_alpha == 1
            p_alpha.kill.assert_called_once()
            p_alpha.wait.assert_called_once()
            p_alpha.stdout.close.assert_called_once()
            p_alpha.stderr.close.assert_called_once()
            assert 999001 not in list_active_process_pids()
            assert 999002 in list_active_process_pids()

            killed_rest = cancel_active_processes(None)
            assert killed_rest == 1
            p_beta.kill.assert_called_once()
            assert list_active_process_pids() == []
        finally:
            unregister_active_process(999001)
            unregister_active_process(999002)

    def test_custom_audio_replace_forces_jump_cuts_disabled_in_pipeline(
        self, tmp_path: Path
    ) -> None:
        local_video = tmp_path / "src.mp4"
        local_video.write_bytes(b"mp4")
        vo = tmp_path / "vo.wav"
        vo.write_bytes(b"wav")

        settings = AppSettings(
            paths={"final": tmp_path / "final", "raw": tmp_path / "raw"},
            highlight=HighlightConfig(jump_cuts_enabled=True),
        )
        words = [_word("One", 0.0, 0.4), _word("Two", 2.0, 2.4)]
        clip = ClipCandidate(
            clip_id="c1",
            start=0.0,
            end=3.0,
            words=words,
            custom_audio_path=str(vo),
            custom_audio_mode="replace",
        )
        analysis = AnalyzeResult(
            job_id="job-sync-lock",
            source_path=str(local_video),
            audio_path=str(tmp_path / "a.mp3"),
            duration_sec=3.0,
            transcript=Transcript(words=words, duration_sec=3.0),
            candidates=[clip],
            collection="vo-pack",
        )
        vision_stub = VisionProbeResult(
            source_path=str(local_video),
            source_width=1920,
            source_height=1080,
            duration_sec=3.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=3.0)],
            frames=[],
        )
        captured: list[RenderRequest] = []

        def fake_render(req: RenderRequest, **_: object) -> RenderResult:
            captured.append(req)
            return RenderResult(
                job_id=req.job_id,
                clip_id=req.clip.clip_id,
                output_path=req.output_path,
                duration_sec=3.0,
                encoder_used="libx264",
                collection=req.collection,
                video_duration_sec=3.0,
                audio_duration_sec=3.0,
                av_duration_delta_sec=0.0,
            )

        with (
            patch("src.pipeline.probe_video_vision", return_value=vision_stub),
            patch("src.pipeline.render_clip", side_effect=fake_render),
        ):
            results = render_selected(
                analysis,
                settings=settings,
                jump_cuts_enabled=True,
                burn_captions=False,
            )

        assert len(captured) == 1
        assert captured[0].jump_cuts_enabled is False
        assert captured[0].keep_intervals == [KeepInterval(start=0.0, end=3.0)]
        assert captured[0].collection == "vo-pack"
        assert results[0].collection == "vo-pack"
        assert results[0].av_duration_delta_sec == pytest.approx(0.0)

    def test_vision_cache_hit_and_corrupt_json_invalidation(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        clips_dir = tmp_path / "clips"
        final_dir = tmp_path / "final"
        settings = AppSettings(
            paths={"raw": raw_dir, "clips": clips_dir, "final": final_dir},
        )
        url = "https://example.com/watch?v=cachetest"
        clip = ClipCandidate(clip_id="c1", start=10.0, end=15.0)
        analysis = AnalyzeResult(
            job_id="job-vcache",
            source_url=url,
            audio_path=str(tmp_path / "a.mp3"),
            duration_sec=30.0,
            transcript=Transcript(duration_sec=30.0),
            candidates=[clip],
        )
        vision_stub = VisionProbeResult(
            source_path="section.mp4",
            source_width=1920,
            source_height=1080,
            duration_sec=5.0,
            pipe_width=320,
            pipe_height=180,
            sample_fps=2.5,
            shots=[ShotInterval(shot_index=0, start=0.0, end=5.0)],
            frames=[],
        )

        def fake_download(
            _url: str, _s: float, _e: float, out_path: Path, **_: object
        ) -> Path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"section-mp4-data")
            return out_path

        def fake_render(req: RenderRequest, **_: object) -> RenderResult:
            return RenderResult(
                job_id=req.job_id,
                clip_id=req.clip.clip_id,
                output_path=req.output_path,
                duration_sec=5.0,
                encoder_used="libx264",
            )

        with (
            patch("src.pipeline.download_clip_section", side_effect=fake_download) as mock_dl,
            patch("src.pipeline.probe_video_vision", return_value=vision_stub) as mock_probe,
            patch("src.pipeline.render_clip", side_effect=fake_render),
        ):
            # 1st run: downloads section & probes vision, persists cache under raw/vision_cache
            render_selected(analysis, settings=settings, burn_captions=False)
            assert mock_dl.call_count == 1
            assert mock_probe.call_count == 1
            cache_files = list((raw_dir / "vision_cache").glob("*.json"))
            assert len(cache_files) == 1

            # 2nd run: cache hit skips BOTH download and MediaPipe probe
            render_selected(analysis, settings=settings, burn_captions=False)
            assert mock_dl.call_count == 1
            assert mock_probe.call_count == 1

            # Corrupt JSON invalidates cache gracefully and triggers re-probe
            cache_files[0].write_text("{not-valid-json", encoding="utf-8")
            render_selected(analysis, settings=settings, burn_captions=False)
            assert mock_dl.call_count == 1
            assert mock_probe.call_count == 2
            rebuilt = json.loads(cache_files[0].read_text(encoding="utf-8"))
            assert rebuilt["schema_version"] == 1

            # Schema mismatch also invalidates gracefully and re-probes
            rebuilt["schema_version"] = 999
            cache_files[0].write_text(json.dumps(rebuilt), encoding="utf-8")
            render_selected(analysis, settings=settings, burn_captions=False)
            assert mock_probe.call_count == 3

    def test_analyze_skips_groq_whisper_for_non_speech_and_threads_modes(
        self, tmp_path: Path
    ) -> None:
        audio_file = tmp_path / "audio.mp3"
        audio_file.write_bytes(b"mp3")
        proxy_file = tmp_path / "proxy.mp4"
        proxy_file.write_bytes(b"mp4")
        fake_ingest = SimpleNamespace(
            source_id="vid-silent",
            source_url="https://example.com/v",
            source_path="",
            audio_path=audio_file,
            title="Silent Demo",
            duration_sec=12.0,
            analysis_start_sec=0.0,
            analysis_end_sec=None,
            analyzed_duration_sec=12.0,
            heatmap_peaks=[],
            vocal_peaks=[],
            has_audio=True,
            source_audio_kind="voiceless",
        )
        visual_cand = ClipCandidate(
            clip_id="vis-1",
            start=1.0,
            end=6.0,
            curation_mode="visual_motion",
        )
        settings = AppSettings(
            groq_api_key="",
            paths={"downloads": tmp_path / "downloads", "raw": tmp_path / "raw"},
        )

        with (
            patch("src.pipeline.fetch_audio_and_signals", return_value=fake_ingest),
            patch("src.pipeline.transcribe_audio") as mock_transcribe,
            patch("src.pipeline.fetch_visual_analysis_proxy", return_value=proxy_file),
            patch(
                "src.multimodal_vision.curate_visual_shorts",
                return_value=([visual_cand], "visual_motion"),
            ),
        ):
            res = analyze(
                "https://example.com/v",
                settings=settings,
                vision_curation_mode="offline_motion",
                collection="silent-reels",
            )

        mock_transcribe.assert_not_called()
        assert res.source_audio_kind == "voiceless"
        assert res.vision_curation_mode == "offline_motion"
        assert res.resolved_curation_mode == "offline_motion"
        assert res.collection == "silent-reels"
        assert res.candidates[0].resolved_curation_mode == "offline_motion"
