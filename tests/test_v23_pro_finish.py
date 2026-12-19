"""Unit and live FFmpeg tests for Phase 10 (v2.3) Pro Finish, SFX Synth, and Hook Variants."""

from __future__ import annotations

import ast
import json
import subprocess
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from src.ass_builder import load_brand_preset
from src.config import AppSettings
from src.contracts import (
    BrandKit,
    BRollCue,
    ClipCandidate,
    KeepInterval,
    LayoutKeyframe,
    LayoutPlan,
    RenderRequest,
    ViralityBreakdown,
    WordToken,
)
from src.ffmpeg_utils import resolve_ffmpeg_binary, resolve_ffprobe_binary
from src.hook_variants import (
    HOOK_STYLES,
    HookVariantBatch,
    HookVariantError,
    HookVariantItem,
    generate_hook_variants,
)
from src.hw_encoder import EncoderSelection
from src.llm import LLMConfigError, LLMProviderError, build_strict_json_schema
from src.reframer import (
    build_screenshare_pip_metadata,
    build_split_screen_metadata,
    detect_active_speakers_in_shot,
)
from src.renderer import (
    MediaProbeInfo,
    build_single_pass_filtergraph,
    compute_micro_sfx_events,
    render_clip,
    resolve_export_dimensions_and_fps,
    resolve_keep_intervals,
    tighten_keep_intervals_for_loop,
)
from src.sfx_synth import (
    SFX_CHANNELS,
    SFX_MAX_PEAK,
    SFX_NAMES,
    SFX_SAMPLE_RATE,
    SFX_SAMPLE_WIDTH,
    ensure_sfx_pack,
)
from src.timeline import TimelineMapper
from src.vision_probe import DetectedFace, FrameObservation, ShotInterval

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _word(text: str, start: float, end: float) -> WordToken:
    return WordToken(word=text, start=start, end=end, probability=0.95)


def _ffprobe_streams(path: Path) -> dict[str, Any]:
    ffprobe = resolve_ffprobe_binary()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,"
            "sample_rate,channels,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=True,
    )
    return json.loads(proc.stdout)


def _parse_fps(rate_str: str) -> float:
    num_s, den_s = rate_str.strip().split("/")
    return float(num_s) / float(den_s)


def _parse_style_map(ass_text: str, style_name: str) -> dict[str, str]:
    columns: list[str] = []
    for line in ass_text.splitlines():
        if line.startswith("Format:") and "MarginV" in line:
            columns = [part.strip() for part in line.removeprefix("Format:").split(",")]
        elif line.startswith(f"Style: {style_name},"):
            values = [part.strip() for part in line.removeprefix("Style:").split(",")]
            assert len(values) == len(columns)
            return dict(zip(columns, values, strict=True))
    raise AssertionError(f"Style {style_name!r} not found in ASS text")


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
                "128k",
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


def _measure_mean_volume_db(media_path: Path, start_sec: float, end_sec: float) -> float:
    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(media_path),
            "-af",
            f"atrim=start={start_sec:.3f}:end={end_sec:.3f},asetpts=PTS-STARTPTS,volumedetect",
            "-f",
            "null",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=True,
    )
    for line in proc.stderr.splitlines():
        if "mean_volume:" in line:
            val = line.split("mean_volume:", 1)[1].strip().split()[0]
            return float(val)
    raise AssertionError(f"Missing mean_volume in ffmpeg stderr: {proc.stderr}")


def _extract_pcm_mono(media_path: Path) -> np.ndarray:
    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(media_path),
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=20,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64) / 32767.0


class TestProceduralMicroSfxSynth:
    """Verify pure-NumPy studio micro-SFX synthesis, WAV specs, and on-demand regeneration."""

    def test_pre_generated_sfx_pack_and_on_demand_regeneration(self, tmp_path: Path) -> None:
        # 1. Verify zero scipy import in src/sfx_synth.py
        synth_src = (PROJECT_ROOT / "src" / "sfx_synth.py").read_text(encoding="utf-8")
        tree = ast.parse(synth_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "scipy"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "scipy"

        # 2. Verify pre-generated assets/sfx/*.wav on disk AND custom tmp_dir generation
        repo_pack = ensure_sfx_pack()
        custom_pack = ensure_sfx_pack(tmp_path / "sfx_custom")

        for pack in (repo_pack, custom_pack):
            assert set(pack.keys()) == set(SFX_NAMES)
            for name, wav_path in pack.items():
                assert wav_path.is_file(), f"Missing SFX file for {name}: {wav_path}"
                with wave.open(str(wav_path), "rb") as wf:
                    assert wf.getnchannels() == SFX_CHANNELS
                    assert wf.getsampwidth() == SFX_SAMPLE_WIDTH
                    assert wf.getframerate() == SFX_SAMPLE_RATE
                    n_frames = wf.getnframes()
                    dur_ms = (n_frames / SFX_SAMPLE_RATE) * 1000.0
                    assert 180.0 <= dur_ms <= 350.0
                    raw = (
                        np.frombuffer(wf.readframes(n_frames), dtype="<i2").astype(np.float64)
                        / 32767.0
                    )
                    assert np.all(np.isfinite(raw))
                    peak = float(np.max(np.abs(raw)))
                    assert 0.1 <= peak <= SFX_MAX_PEAK <= 0.90
                    # Smooth edge fades -> start/end amplitudes sit near zero
                    stereo = raw.reshape(-1, 2)
                    assert np.max(np.abs(stereo[:8])) < 0.05
                    assert np.max(np.abs(stereo[-8:])) < 0.05

        # 3. Delete one WAV & corrupt another; ensure_sfx_pack regenerates cleanly
        whoosh_path = custom_pack["whoosh"]
        pop_path = custom_pack["pop"]
        tick_before = custom_pack["tick_zoom"].read_bytes()
        whoosh_path.unlink()
        pop_path.write_bytes(b"tiny")

        repaired = ensure_sfx_pack(tmp_path / "sfx_custom")
        assert repaired["whoosh"].is_file() and repaired["whoosh"].stat().st_size > 44
        assert repaired["pop"].is_file() and repaired["pop"].stat().st_size > 44
        assert repaired["tick_zoom"].read_bytes() == tick_before


class TestV23RendererFiltergraphSpecs:
    """Unit tests for micro-SFX scheduling, color polish, progress bar, loop trim, and 4K/60fps."""

    def test_micro_sfx_scheduling_and_zero_trigger_bypass(self, tmp_path: Path) -> None:
        broll_mp4 = tmp_path / "broll.mp4"
        broll_mp4.write_bytes(b"fake-broll")
        keeps = [KeepInterval(start=0.0, end=2.0), KeepInterval(start=3.0, end=7.0)]
        mapper = TimelineMapper(keeps)
        words = [
            _word("Watch", 0.2, 0.5),
            _word("this", 0.6, 0.9),
            _word("secret", 4.0, 4.4),  # mapped to 3.0s -> punch zoom at [3.0, 3.85]
            _word("trick", 4.6, 5.2),
        ]
        cues = [
            BRollCue(start=3.5, end=5.0, query="tech", asset_path=str(broll_mp4)),
            BRollCue(start=2.2, end=2.8, query="cut", asset_path=str(broll_mp4)),
            BRollCue(start=4.0, end=5.0, query="missing", asset_path=str(tmp_path / "nope.mp4")),
        ]
        kit = BrandKit(hook_banner_enabled=True)

        sfx_events = compute_micro_sfx_events(
            output_duration=mapper.output_duration,
            mapper=mapper,
            hook_banner_enabled=True,
            hook_banner_text="BIG HOOK",
            broll_cues=cues,
            punch_zoom_intervals=[(3.0, 3.85)],
        )
        assert sfx_events == [
            ("pop", pytest.approx(0.05)),
            ("whoosh", pytest.approx(2.5)),
            ("tick_zoom", pytest.approx(3.0)),
        ]

        fg = build_single_pass_filtergraph(
            keep_intervals=keeps,
            timeline_mapper=mapper,
            broll_cues=cues,
            brand_kit=kit,
            punch_zoom_enabled=True,
            micro_sfx_enabled=True,
            hook_banner_text="BIG HOOK",
            words=words,
            emphasis_words=["secret"],
            sfx_dir=tmp_path / "sfx",
        )
        fc = fg.filter_complex
        assert "adelay=50|50,volume=-16dB[asfx_0]" in fc
        assert "adelay=2500|2500,volume=-16dB[asfx_1]" in fc
        assert "adelay=3000|3000,volume=-16dB[asfx_2]" in fc
        assert "[aout_base][asfx_0][asfx_1][asfx_2]amix=inputs=4:duration=first:normalize=0" in fc
        assert "pop.wav" in " ".join(fg.extra_input_args)
        assert "whoosh.wav" in " ".join(fg.extra_input_args)
        assert "tick_zoom.wav" in " ".join(fg.extra_input_args)

        # Zero triggers with micro_sfx_enabled=True gracefully omits SFX inputs & amix
        fg_zero = build_single_pass_filtergraph(
            keep_intervals=[KeepInterval(start=0.0, end=2.0)],
            brand_kit=BrandKit(hook_banner_enabled=False),
            punch_zoom_enabled=False,
            micro_sfx_enabled=True,
            hook_banner_text="",
            broll_cues=[],
            sfx_dir=tmp_path / "sfx_unused",
        )
        assert fg_zero.sfx_events == []
        assert fg_zero.extra_input_args == []
        assert "adelay=" not in fg_zero.filter_complex
        assert "amix=" not in fg_zero.filter_complex
        assert "[avoice]anull[aout]" in fg_zero.filter_complex

    def test_color_polish_progress_bar_and_seamless_loop_synchronization(
        self, tmp_path: Path
    ) -> None:
        ass_path = tmp_path / "captions.ass"
        ass_path.write_text("[Script Info]\n", encoding="utf-8")
        broll_mp4 = tmp_path / "broll.mp4"
        broll_mp4.write_bytes(b"fake")

        words = [
            _word("Start", 0.2, 0.7),
            _word("finish", 0.8, 1.4),
            _word("um", 1.8, 2.0),
        ]
        # Raw keep interval leaves 1.6s trailing silence after "finish" (1.4s)
        req = RenderRequest(
            job_id="job-loop",
            source_path=str(tmp_path / "src.mp4"),
            clip=ClipCandidate(
                clip_id="c-loop",
                start=0.0,
                end=3.0,
                words=words,
                seamless_loop_enabled=True,
                color_polish_enabled=True,
                progress_bar_enabled=True,
            ),
            words=words,
            keep_intervals=[KeepInterval(start=0.0, end=3.0)],
            output_path=str(tmp_path / "out.mp4"),
        )
        resolved = resolve_keep_intervals(req, source_duration=3.0)
        assert len(resolved) == 1
        assert resolved[0].end == pytest.approx(1.46, abs=1e-6)
        assert resolved[0].end - words[1].end <= 0.06 + 1e-6

        # If tail is already <= 0.06s, tighten_keep_intervals_for_loop leaves it unchanged
        already_tight = [KeepInterval(start=0.0, end=1.44)]
        assert tighten_keep_intervals_for_loop(already_tight, words) == already_tight

        fg = build_single_pass_filtergraph(
            keep_intervals=resolved,
            broll_cues=[BRollCue(start=0.5, end=1.2, query="desk", asset_path=str(broll_mp4))],
            captions_path=ass_path,
            color_polish_enabled=True,
            progress_bar_enabled=True,
            seamless_loop_enabled=True,
            words=words,
        )
        fc = fg.filter_complex
        polish_idx = fc.index(
            "eq=contrast=1.05:saturation=1.10:brightness=0.01,unsharp=3:3:0.35:3:3:0.0"
        )
        broll_idx = fc.index("overlay=0:0:enable=")
        ass_idx = fc.index("ass=")
        bar_idx = fc.index("color=c=0xf59e0b:s=1080x4")
        assert polish_idx < broll_idx < ass_idx < bar_idx
        assert "overlay=x='-w+w*min(t/1.460000,1)':y=0:eof_action=repeat[vout]" in fc
        assert "afade=t=in:st=0:d=0.025000,afade=t=out:st=1.435000:d=0.025000[aout]" in fc

    @pytest.mark.parametrize(
        ("quality", "aspect", "expected_dims", "expected_fps"),
        [
            ("1080p30", "9:16", (1080, 1920), 30),
            ("1080p30", "1:1", (1080, 1080), 30),
            ("1080p30", "4:5", (1080, 1350), 30),
            ("1080p60", "9:16", (1080, 1920), 60),
            ("1080p60", "1:1", (1080, 1080), 60),
            ("1080p60", "4:5", (1080, 1350), 60),
            ("4k30", "9:16", (2160, 3840), 30),
            ("4k30", "1:1", (2160, 2160), 30),
            ("4k30", "4:5", (2160, 2700), 30),
        ],
    )
    def test_export_quality_dimension_and_fps_matrix(
        self,
        quality: Any,
        aspect: Any,
        expected_dims: tuple[int, int],
        expected_fps: int,
    ) -> None:
        w, h, fps = resolve_export_dimensions_and_fps(quality, aspect_ratio=aspect)
        assert (w, h) == expected_dims
        assert fps == expected_fps

    def test_4k30_scales_sendcmd_split_pip_retention_and_ass_proportionally(
        self, tmp_path: Path
    ) -> None:
        src_mp4 = tmp_path / "src_4k.mp4"
        src_mp4.write_bytes(b"src")
        bg_dir = tmp_path / "backgrounds"
        bg_dir.mkdir()
        (bg_dir / "bg.mp4").write_bytes(b"bg")
        settings = AppSettings(paths={"backgrounds": bg_dir})

        words = [_word("Hello", 0.1, 0.5), _word("world", 0.6, 1.2)]
        plan = LayoutPlan(
            clip_id="c-4k",
            source_width=1920,
            source_height=1080,
            target_width=1080,
            target_height=1920,
            layout_mode="single_crop",
            keyframes=[
                LayoutKeyframe(timestamp=0.0, center_x=0.0, crop_x=0),
                LayoutKeyframe(timestamp=0.6, center_x=1.0, crop_x=2334),
            ],
        )
        req = RenderRequest(
            job_id="job-4k",
            source_path=str(src_mp4),
            clip=ClipCandidate(
                clip_id="c-4k",
                start=0.0,
                end=1.4,
                hook_banner="FOUR K SCALE",
                words=words,
            ),
            words=words,
            layout_plan=plan,
            brand_kit=BrandKit(watermark_text="@Zelara"),
            output_path=str(tmp_path / "out_4k.mp4"),
            export_quality="4k30",
            progress_bar_enabled=True,
        )

        captured_scripts: list[str] = []
        captured_sendcmds: list[str] = []

        def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            script_path = Path(cmd[cmd.index("-filter_complex_script") + 1])
            captured_scripts.append(script_path.read_text(encoding="utf-8"))
            sc_path = script_path.parent / "crop_cmds.txt"
            if sc_path.is_file():
                captured_sendcmds.append(sc_path.read_text(encoding="utf-8"))
            out_file = Path(cmd[-1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"4k-mp4")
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
                        width=1920, height=1080, duration_sec=2.0, has_video=True, has_audio=True
                    ),
                    MediaProbeInfo(
                        width=2160, height=3840, duration_sec=1.4, has_video=True, has_audio=True
                    ),
                ],
            ),
            patch("src.renderer.subprocess.run", side_effect=fake_run),
        ):
            res = render_clip(req, settings=settings, encoder=encoder, ffmpeg_bin="ffmpeg")

        fc = captured_scripts[0]
        assert "scale=-2:3840:flags=lanczos" in fc
        assert "crop@cam=w=2160:h=3840:x=0:y=0[vframed]" in fc
        assert "[vframed]scale=2160:3840:flags=lanczos,setsar=1[vbase]" in fc
        assert "fontsize=72:fontcolor=white@0.750:x=w-tw-80:y=80" in fc
        assert "color=c=0xf59e0b:s=2160x8" in fc

        # sendcmd crop_x was re-computed for 4K scaled_width=6826, crop_width=2160 -> max x = 4666
        sc_lines = captured_sendcmds[0].strip().splitlines()
        assert sc_lines == [
            "0.000 [enter] crop@cam x 0;",
            "0.600 [enter] crop@cam x 4666;",
        ]

        # ASS styles scaled 2x for 2160x3840 PlayRes
        ass_text = Path(res.captions_path or "").read_text(encoding="utf-8")
        assert "PlayResX: 2160" in ass_text
        assert "PlayResY: 3840" in ass_text
        wordpop = _parse_style_map(ass_text, "WordPop")
        hook = _parse_style_map(ass_text, "HookBanner")
        assert wordpop["Fontsize"] == "148"
        assert wordpop["Outline"] == "10"
        assert wordpop["Shadow"] == "4"
        assert wordpop["MarginV"] == "840"
        assert wordpop["MarginL"] == "120"
        assert hook["Fontsize"] == "128"
        assert hook["MarginV"] == "440"

        # Also verify split, PiP, and retention_split scale cleanly at 4K 4:5 (2160x2700)
        shot = ShotInterval(shot_index=0, start=0.0, end=2.0)
        face_a = DetectedFace(
            face_index=0,
            x_min=0.1,
            y_min=0.3,
            width=0.15,
            height=0.25,
            center_x=0.175,
            center_y=0.425,
            area=0.0375,
            confidence=0.95,
        )
        face_b = DetectedFace(
            face_index=1,
            x_min=0.7,
            y_min=0.3,
            width=0.15,
            height=0.25,
            center_x=0.775,
            center_y=0.425,
            area=0.0375,
            confidence=0.95,
        )
        split_meta = build_split_screen_metadata(
            detect_active_speakers_in_shot(
                shot,
                [FrameObservation(frame_index=0, timestamp=0.0, faces=[face_a, face_b])],
            ),
            source_width=1920,
            source_height=1080,
            target_width=1080,
            target_height=1350,
        )
        fg_split_4k = build_single_pass_filtergraph(
            keep_intervals=[KeepInterval(start=0.0, end=1.5)],
            aspect_ratio="4:5",
            export_quality="4k30",
            layout_plan=LayoutPlan(
                clip_id="split4k",
                source_width=1920,
                source_height=1080,
                target_width=1080,
                target_height=1350,
                aspect_ratio="4:5",
                layout_mode="split_vertical_2speaker",
                split_metadata=split_meta,
            ),
        )
        assert "scale=2160:1350:force_original_aspect_ratio=increase" in fg_split_4k.filter_complex
        assert "[vframed]scale=2160:2700:flags=lanczos,setsar=1[vout]" in fg_split_4k.filter_complex

        pip_face = DetectedFace(
            face_index=0,
            x_min=0.8,
            y_min=0.75,
            width=0.12,
            height=0.18,
            center_x=0.86,
            center_y=0.84,
            area=0.0216,
            confidence=0.95,
        )
        pip_meta = build_screenshare_pip_metadata(
            detect_active_speakers_in_shot(
                shot, [FrameObservation(frame_index=0, timestamp=0.0, faces=[pip_face])]
            ),
            source_width=1920,
            source_height=1080,
            target_width=1080,
            target_height=1920,
        )
        fg_pip_4k = build_single_pass_filtergraph(
            keep_intervals=[KeepInterval(start=0.0, end=1.5)],
            aspect_ratio="9:16",
            export_quality="4k30",
            layout_plan=LayoutPlan(
                clip_id="pip4k",
                source_width=1920,
                source_height=1080,
                target_width=1080,
                target_height=1920,
                aspect_ratio="9:16",
                layout_mode="screenshare_pip",
                pip_metadata=pip_meta,
            ),
        )
        assert "scale=648:864:flags=lanczos[vpip]" in fg_pip_4k.filter_complex
        assert "[vframed]scale=2160:3840:flags=lanczos,setsar=1[vout]" in fg_pip_4k.filter_complex

        fg_ret_4k = build_single_pass_filtergraph(
            keep_intervals=[KeepInterval(start=0.0, end=1.5)],
            aspect_ratio="4:5",
            export_quality="4k30",
            layout_plan=LayoutPlan(
                clip_id="ret4k",
                source_width=1920,
                source_height=1080,
                target_width=1080,
                target_height=1350,
                aspect_ratio="4:5",
                mode="retention_split",
                layout_mode="retention_split",
                retention_background="bg.mp4",
            ),
            settings=settings,
        )
        assert "crop=2160:1350" in fg_ret_4k.filter_complex
        assert "[vframed]scale=2160:2700:flags=lanczos,setsar=1[vout]" in fg_ret_4k.filter_complex


class TestV23LiveFFmpegProFinish:
    """Live single-pass FFmpeg tests verifying 60fps, micro-SFX mix, bar animation, fades, 4K."""

    def test_live_ffmpeg_1080p60_micro_sfx_polish_progress_bar_and_seamless_loop(
        self, tmp_path: Path
    ) -> None:
        src_mp4 = _generate_av_mp4(
            tmp_path / "src_30fps.mp4",
            width=1280,
            height=720,
            fps=30,
            duration_sec=3.5,
            with_audio=True,
        )
        broll_mp4 = _generate_av_mp4(
            tmp_path / "broll_24fps.mp4",
            width=720,
            height=1280,
            fps=24,
            duration_sec=1.0,
            with_audio=False,
        )

        # Words end at 2.20s inside [0.0, 3.2] -> seamless_loop tightens end to 2.26s!
        words = [
            _word("Watch", 0.25, 0.70),
            _word("this", 0.75, 1.15),
            _word("focus", 1.25, 1.75),
            _word("now!", 1.80, 2.20),
        ]
        clip = ClipCandidate(
            clip_id="v23-pro-60",
            start=0.0,
            end=3.2,
            hook_banner="PRO FINISH TEST",
            emphasis_words=["focus"],
            words=words,
        )
        broll = BRollCue(start=0.80, end=1.60, query="studio", asset_path=str(broll_mp4))
        kit = load_brand_preset("spotlight")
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

        base_out = tmp_path / "out_baseline.mp4"
        pro_out = tmp_path / "out_pro60.mp4"

        req_baseline = RenderRequest(
            job_id="job-v23-base",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            keep_intervals=[KeepInterval(start=0.0, end=2.26)],
            broll_cues=[broll],
            brand_kit=kit,
            output_path=str(base_out),
            punch_zoom_enabled=True,
            micro_sfx_enabled=False,
        )
        req_pro = RenderRequest(
            job_id="job-v23-pro",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            keep_intervals=[KeepInterval(start=0.0, end=3.2)],
            broll_cues=[broll],
            brand_kit=kit,
            output_path=str(pro_out),
            punch_zoom_enabled=True,
            micro_sfx_enabled=True,
            color_polish_enabled=True,
            progress_bar_enabled=True,
            seamless_loop_enabled=True,
            export_quality="1080p60",
        )

        res_base = render_clip(req_baseline, encoder=encoder, work_dir=tmp_path / "w_base")
        res_pro = render_clip(req_pro, encoder=encoder, work_dir=tmp_path / "w_pro")
        assert base_out.is_file() and res_base.file_size_bytes > 5000
        assert pro_out.is_file() and res_pro.file_size_bytes > 5000

        probe = _ffprobe_streams(pro_out)
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1 and len(a_streams) == 1
        assert int(v_streams[0]["width"]) == 1080
        assert int(v_streams[0]["height"]) == 1920
        assert v_streams[0]["codec_name"] == "h264"
        assert _parse_fps(v_streams[0]["r_frame_rate"]) == pytest.approx(60.0, abs=0.1)
        assert _parse_fps(v_streams[0]["avg_frame_rate"]) == pytest.approx(60.0, abs=0.5)
        assert int(a_streams[0]["sample_rate"]) == 48000

        v_dur = float(v_streams[0]["duration"])
        a_dur = float(a_streams[0]["duration"])
        fmt_dur = float(probe["format"]["duration"])
        assert abs(v_dur - a_dur) < 0.050
        # Tightened loop cut trailing 0.94s silence -> ~2.26s instead of 3.20s
        assert fmt_dur == pytest.approx(2.26, abs=0.18)

        # Verify ZERO -6dB voice drop when mixing micro-SFX via amix normalize=0
        db_base = _measure_mean_volume_db(base_out, 0.30, 1.90)
        db_pro = _measure_mean_volume_db(pro_out, 0.30, 1.90)
        assert db_base > -24.0
        assert abs(db_pro - db_base) < 1.5, f"Unexpected volume drop: base={db_base}, pro={db_pro}"

        # Verify 25ms audio fade-in & fade-out attenuate boundary energy vs body
        pcm = _extract_pcm_mono(pro_out)
        rms_start = float(np.sqrt(np.mean(pcm[: int(0.010 * 48000)] ** 2)))
        rms_mid = float(np.sqrt(np.mean(pcm[int(0.5 * 48000) : int(1.0 * 48000)] ** 2)))
        rms_end = float(np.sqrt(np.mean(pcm[-int(0.012 * 48000) :] ** 2)))
        assert rms_start < rms_mid * 0.45
        assert rms_end < rms_mid * 0.45

        # Verify progress bar visibly animates across time in rendered top row (row y=1)
        ffmpeg = resolve_ffmpeg_binary()
        bar_probe = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(pro_out),
                "-vf",
                "crop=1080:4:0:0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=20,
            check=True,
        )
        rows = np.frombuffer(bar_probe.stdout, dtype=np.uint8).reshape(-1, 4, 1080, 3)
        assert len(rows) >= 120
        # Sample amber bar pixels (R > 200, 125 < G < 190, B < 50) along row 1 vs untouched row 6
        def _amber_cols(frame_idx: int) -> int:
            r = rows[frame_idx, 1, :, 0].astype(np.int16)
            g = rows[frame_idx, 1, :, 1].astype(np.int16)
            b = rows[frame_idx, 1, :, 2].astype(np.int16)
            return int(np.sum((r > 200) & (g > 125) & (g < 190) & (b < 50)))

        early_cols = _amber_cols(15)   # ~0.25s -> ~119px
        mid_cols = _amber_cols(65)     # ~1.08s -> ~518px
        late_cols = _amber_cols(115)   # ~1.92s -> ~915px
        assert 80 <= early_cols < mid_cols < late_cols <= 1080
        assert early_cols < 220
        assert 400 <= mid_cols <= 620
        assert late_cols >= 800

        # Zero triggers with micro_sfx_enabled=True renders cleanly on real FFmpeg
        zero_out = tmp_path / "out_zero_sfx.mp4"
        req_zero = RenderRequest(
            job_id="job-v23-zero",
            source_path=str(src_mp4),
            clip=ClipCandidate(clip_id="z1", start=0.0, end=1.0, hook_banner=""),
            keep_intervals=[KeepInterval(start=0.0, end=1.0)],
            brand_kit=BrandKit(captions_enabled=False, hook_banner_enabled=False),
            output_path=str(zero_out),
            burn_captions=False,
            micro_sfx_enabled=True,
            punch_zoom_enabled=False,
        )
        render_clip(req_zero, encoder=encoder)
        assert zero_out.is_file() and zero_out.stat().st_size > 2000

    def test_live_ffmpeg_4k30_smoke_with_proportional_ass(self, tmp_path: Path) -> None:
        src_mp4 = _generate_av_mp4(
            tmp_path / "src_4k_smoke.mp4",
            width=1280,
            height=720,
            fps=30,
            duration_sec=1.0,
            with_audio=True,
        )
        out_mp4 = tmp_path / "out_4k30.mp4"
        words = [_word("Four", 0.1, 0.45), _word("K", 0.5, 0.9)]
        req = RenderRequest(
            job_id="job-4k-live",
            source_path=str(src_mp4),
            clip=ClipCandidate(
                clip_id="c-4k-live",
                start=0.0,
                end=1.0,
                hook_banner="ULTRA HD TEST",
                words=words,
            ),
            words=words,
            keep_intervals=[KeepInterval(start=0.0, end=1.0)],
            brand_kit=BrandKit(),
            output_path=str(out_mp4),
            export_quality="4k30",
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
                "28",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
            ],
        )
        res = render_clip(req, encoder=encoder)
        assert out_mp4.is_file() and res.file_size_bytes > 5000

        probe = _ffprobe_streams(out_mp4)
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert int(v_streams[0]["width"]) == 2160
        assert int(v_streams[0]["height"]) == 3840
        assert _parse_fps(v_streams[0]["r_frame_rate"]) == pytest.approx(30.0, abs=0.1)
        assert abs(float(v_streams[0]["duration"]) - float(a_streams[0]["duration"])) < 0.050

        ass_text = Path(res.captions_path or "").read_text(encoding="utf-8")
        assert "PlayResX: 2160" in ass_text
        assert "PlayResY: 3840" in ass_text
        assert _parse_style_map(ass_text, "WordPop")["Fontsize"] == "148"
        assert _parse_style_map(ass_text, "WordPop")["MarginV"] == "840"


class TestHookVariantsGenerator:
    """Tests for 3x A/B Hook & Title variant generator with strict Groq json_schema."""

    def test_generate_hook_variants_via_groq_strict_json_schema(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
        captured_calls: list[dict[str, Any]] = []

        class _FakeCompletions:
            @staticmethod
            def create(**kwargs: Any) -> dict[str, Any]:
                captured_calls.append(kwargs)
                payload = {
                    "variants": [
                        {
                            "style": "Outcome-First",
                            "hook_banner": "DOUBLE YOUR VIEWS TODAY",
                            "title": "How I Doubled Shorts Retention in 7 Days",
                        },
                        {
                            "style": "Contrarian",
                            "hook_banner": "STOP EDITING LIKE THIS",
                            "title": "Why Your Shorts Hooks Lose Viewers Fast",
                        },
                        {
                            "style": "Curiosity Gap",
                            "hook_banner": "THE HIDDEN RETENTION TRICK",
                            "title": "The One Frame Change Every Creator Missed",
                        },
                    ]
                }
                return {
                    "choices": [{"message": {"content": json.dumps(payload)}}],
                    "usage": {"total_tokens": 180},
                }

        fake_client = type(
            "_FakeClient",
            (),
            {"chat": type("_Chat", (), {"completions": _FakeCompletions()})()},
        )()

        import groq

        monkeypatch.setattr(groq, "Groq", lambda **_: fake_client)

        clip = ClipCandidate(
            clip_id="c-hook",
            start=10.0,
            end=42.0,
            title="Creator Retention Tips",
            hook_banner="OLD HOOK",
            transcript_text="Most creators lose half their viewers in the first two seconds.",
            breakdown=ViralityBreakdown(
                hook=22,
                flow=21,
                emotion=20,
                shareability=22,
                composite=85.0,
                rationale="Strong hook",
            ),
        )
        variants = generate_hook_variants(clip, settings=AppSettings(groq_api_key="test-groq-key"))

        assert len(captured_calls) == 1
        call = captured_calls[0]
        assert call["model"] == "openai/gpt-oss-120b"
        assert call["reasoning_effort"] == "low"
        assert call["response_format"]["type"] == "json_schema"
        assert call["response_format"]["json_schema"]["strict"] is True
        schema = call["response_format"]["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["properties"]["variants"]["items"]["additionalProperties"] is False

        assert len(variants) == 3
        assert [v["style"] for v in variants] == list(HOOK_STYLES)
        for item in variants:
            assert set(item.keys()) == {"style", "hook_banner", "title"}
            assert item["hook_banner"]
            assert item["title"]

    def test_generate_hook_variants_validation_and_zero_fallback_errors(self) -> None:
        # Strict schema helper sanity check
        strict = build_strict_json_schema(HookVariantBatch)
        assert strict["additionalProperties"] is False
        assert strict["required"] == ["variants"]

        # Missing Groq API key fails loudly without fallback
        clip = ClipCandidate(
            clip_id="c1",
            start=0.0,
            end=20.0,
            transcript_text="Always open with conflict before explaining context.",
        )
        with pytest.raises(LLMConfigError):
            generate_hook_variants(clip, settings=AppSettings(groq_api_key=""))

        # Empty clip context raises HookVariantError
        empty_clip = ClipCandidate(clip_id="empty", start=0.0, end=10.0)
        with pytest.raises(HookVariantError, match="no transcript"):
            generate_hook_variants(empty_clip)

        class _StaticProvider:
            provider_name = "groq"
            model_name = "openai/gpt-oss-120b"

            def __init__(self, result: Any) -> None:
                self._result = result

            def generate_structured(self, **_: Any) -> Any:
                if isinstance(self._result, BaseException):
                    raise self._result
                return self._result

        # Provider error propagates loudly
        with pytest.raises(LLMProviderError, match="429"):
            generate_hook_variants(clip, provider=_StaticProvider(LLMProviderError("429")))

        # Wrong count (<3)
        with pytest.raises(HookVariantError, match="Expected exactly 3"):
            generate_hook_variants(
                clip,
                provider=_StaticProvider(
                    HookVariantBatch(
                        variants=[
                            HookVariantItem(style="Contrarian", hook_banner="A B C", title="T1"),
                            HookVariantItem(style="Curiosity Gap", hook_banner="D E F", title="T2"),
                        ]
                    )
                ),
            )

        # Duplicate styles
        with pytest.raises(HookVariantError, match="Duplicate"):
            generate_hook_variants(
                clip,
                provider=_StaticProvider(
                    HookVariantBatch(
                        variants=[
                            HookVariantItem(style="Contrarian", hook_banner="A B C", title="T1"),
                            HookVariantItem(style="Contrarian", hook_banner="D E F", title="T2"),
                            HookVariantItem(style="Outcome-First", hook_banner="G H I", title="T3"),
                        ]
                    )
                ),
            )

        # Empty hook_banner or title
        with pytest.raises(HookVariantError, match="Empty hook_banner"):
            generate_hook_variants(
                clip,
                provider=_StaticProvider(
                    HookVariantBatch(
                        variants=[
                            HookVariantItem(style="Contrarian", hook_banner="   ", title="T1"),
                            HookVariantItem(style="Curiosity Gap", hook_banner="D E F", title="T2"),
                            HookVariantItem(style="Outcome-First", hook_banner="G H I", title="T3"),
                        ]
                    )
                ),
            )

        with pytest.raises(HookVariantError, match="Empty title"):
            generate_hook_variants(
                clip,
                provider=_StaticProvider(
                    HookVariantBatch(
                        variants=[
                            HookVariantItem(style="Contrarian", hook_banner="A B C", title="T1"),
                            HookVariantItem(style="Curiosity Gap", hook_banner="D E F", title=" "),
                            HookVariantItem(style="Outcome-First", hook_banner="G H I", title="T3"),
                        ]
                    )
                ),
            )

        # None output
        with pytest.raises(HookVariantError, match="returned None"):
            generate_hook_variants(clip, provider=_StaticProvider(None))
