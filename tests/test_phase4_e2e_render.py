"""Phase 4 independent end-to-end verification tests for single-pass FFmpeg rendering.

Covers:
  1. Real 12s synthetic video+audio clip rendered end-to-end inside directories with
     spaces via ``render_clip``:
     - Single FFmpeg render subprocess using ``-filter_complex_script`` and
       ``escape_ffmpeg_filter_path`` for ``sendcmd``, ``ass``, and ``fontsdir``.
     - Dynamic ``sendcmd`` framing, Pixabay mock B-roll overlay, ``spotlight`` preset,
       background music ducking, jump-cuts (>0.55s silence + filler words), and
       ``WordPop`` + ``HookBanner`` ``.ass`` captions.
     - ``ffprobe`` verification: exact ``1080x1920``, H.264 video + AAC audio, both
       streams present, A/V duration delta ``< 0.050s`` (``< 50ms``), and shortened
       post-jump-cut duration matching ``TimelineMapper.output_duration``.
     - ``.ass`` verification: ``PlayResX: 1080``, ``PlayResY: 1920``, ``MarginV=420``
       (``WordPop``), ``HookBanner`` (``0:00:00.00`` -> ``0:00:02.50``), per-word
       ``\\t(0,80,\\fscx115\\fscy115)\\t(80,150,\\fscx100\\fscy100)``, filler exclusion,
       and all ``Dialogue:`` timestamps within ``[0.0, final_duration + 0.05]``.
  2. Real 12s end-to-end ``pipeline.analyze`` + ``pipeline.render_selected`` (with
     mocked Groq transcription/LLM and Pixabay HTTP) verifying audio-first ingest
     creates no video clips and ``render_selected`` produces playable ``1080x1920``
     H.264/AAC MP4.
  3. Static architecture guardrail checks across ``src/`` and ``cli.py``, plus
     ``os.devnull`` check in ``src/hw_encoder.py``.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

import src.renderer as renderer_module
from src.ass_builder import load_brand_preset, resolve_font_config
from src.config import AppSettings, BRollConfig, HighlightConfig, load_settings
from src.contracts import (
    BrandKit,
    BRollCue,
    ClipCandidate,
    KeepInterval,
    LayoutKeyframe,
    LayoutPlan,
    RenderRequest,
    WordToken,
)
from src.curator import LLMBRollCue, LLMClipArc, LLMHighlightBatch
from src.ffmpeg_utils import (
    escape_ffmpeg_filter_path,
    resolve_ffmpeg_binary,
    resolve_ffprobe_binary,
)
from src.hw_encoder import HARDWARE_ENCODER_ORDER, SOFTWARE_ENCODER, probe_h264_encoder
from src.pipeline import analyze, render_selected
from src.renderer import render_clip, resolve_keep_intervals
from src.timeline import TimelineMapper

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
    "webvtt",
    "streamlit",
    "customtkinter",
    "cv2",
    "videowriter",
    "llama-3.3-70b",
    "gemini-2.5-flash",
)
_BANNED_IMPORT_ROOTS = frozenset(
    {
        "faster_whisper",
        "ctranslate2",
        "torch",
        "ollama",
        "youtube_transcript_api",
        "webvtt",
        "streamlit",
        "customtkinter",
        "cv2",
        "tkinter",
        "whisper",
    }
)
_SCALE_POP_TAG = r"\t(0,80,\fscx115\fscy115)\t(80,150,\fscx100\fscy100)"


def _parse_ass_timestamp(ts: str) -> float:
    parts = ts.strip().split(":")
    assert len(parts) == 3, f"Invalid ASS timestamp: {ts!r}"
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return hours * 3600.0 + minutes * 60.0 + seconds


def _parse_style_map(ass_text: str, style_name: str) -> dict[str, str]:
    columns: list[str] = []
    for line in ass_text.splitlines():
        if line.startswith("Format:") and "MarginV" in line:
            columns = [part.strip() for part in line.removeprefix("Format:").split(",")]
        elif line.startswith(f"Style: {style_name},"):
            values = [part.strip() for part in line.removeprefix("Style:").split(",")]
            assert len(values) == len(columns), f"Malformed ASS style line: {line}"
            return dict(zip(columns, values, strict=True))
    raise AssertionError(f"Style {style_name!r} not found in ASS script")


def _ffprobe_streams(media_path: Path) -> dict[str, Any]:
    ffprobe = resolve_ffprobe_binary()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,width,height,sample_rate,channels,bit_rate,duration"
            ":format=duration,size",
            "-of",
            "json",
            str(media_path),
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


def _generate_12s_synthetic_av(out_path: Path) -> Path:
    """Create a real 12.0s 1280x720 H.264/AAC MP4 with speech-tone bursts and dead air."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()
    # Audio layout summing to 12.00s:
    # [0.00-0.30] silence (0.30s)
    # [0.30-3.00] 440Hz tone (2.70s)
    # [3.00-4.35] silence (1.35s > 0.55s; contains filler 'um' at 3.55-3.85)
    # [4.35-6.00] 523Hz tone (1.65s)
    # [6.00-6.40] silence (0.40s; contains filler 'uh' at 6.05-6.35)
    # [6.40-8.30] 659Hz tone (1.90s)
    # [8.30-9.35] silence (1.05s > 0.55s)
    # [9.35-11.55] 784Hz tone (2.20s)
    # [11.55-12.00] silence (0.45s)
    audio_fc = (
        "anullsrc=r=44100:cl=stereo:d=0.30[s0];"
        "sine=f=440:r=44100:d=2.70,aformat=channel_layouts=stereo[t1];"
        "anullsrc=r=44100:cl=stereo:d=1.35[s1];"
        "sine=f=523:r=44100:d=1.65,aformat=channel_layouts=stereo[t2];"
        "anullsrc=r=44100:cl=stereo:d=0.40[s2];"
        "sine=f=659:r=44100:d=1.90,aformat=channel_layouts=stereo[t3];"
        "anullsrc=r=44100:cl=stereo:d=1.05[s3];"
        "sine=f=784:r=44100:d=2.20,aformat=channel_layouts=stereo[t4];"
        "anullsrc=r=44100:cl=stereo:d=0.45[s4];"
        "[s0][t1][s1][t2][s2][t3][s3][t4][s4]concat=n=9:v=0:a=1[out0]"
    )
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
        "testsrc2=s=1280x720:rate=30:duration=12.0",
        "-f",
        "lavfi",
        "-i",
        audio_fc,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-t",
        "12.0",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Synthetic 12s clip generation failed: {proc.stderr}"
    return out_path


def _generate_mock_broll(out_path: Path, *, duration_sec: float = 2.5) -> Path:
    """Create a real synthetic portrait B-roll MP4 file."""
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
            f"testsrc2=s=720x1280:rate=24:duration={duration_sec}",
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
    assert proc.returncode == 0, f"Mock B-roll generation failed: {proc.stderr}"
    return out_path


def _generate_mock_music(out_path: Path, *, duration_sec: float = 3.0) -> Path:
    """Create a real synthetic MP3 music track."""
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
            f"sine=frequency=220:sample_rate=44100:duration={duration_sec}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(out_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Mock music generation failed: {proc.stderr}"
    return out_path


def _build_12s_word_tokens() -> list[WordToken]:
    return [
        WordToken(word="Stop", start=0.35, end=0.70),
        WordToken(word="scrolling", start=0.75, end=1.25),
        WordToken(word="right", start=1.30, end=1.65),
        WordToken(word="now.", start=1.70, end=2.15),
        WordToken(word="This", start=2.20, end=2.50),
        WordToken(word="matters", start=2.55, end=2.95),
        WordToken(word="um", start=3.55, end=3.85),
        WordToken(word="Here", start=4.40, end=4.85),
        WordToken(word="is", start=4.90, end=5.20),
        WordToken(word="the", start=5.25, end=5.50),
        WordToken(word="one", start=5.55, end=5.95),
        WordToken(word="uh", start=6.05, end=6.35),
        WordToken(word="secret", start=6.45, end=7.05),
        WordToken(word="every", start=7.10, end=7.60),
        WordToken(word="creator", start=7.65, end=8.25),
        WordToken(word="uses", start=9.40, end=9.90),
        WordToken(word="every", start=9.95, end=10.45),
        WordToken(word="single", start=10.50, end=11.00),
        WordToken(word="day!", start=11.05, end=11.50),
    ]


class TestPhase4EndToEndSinglePassRender:
    """Live single-pass FFmpeg + ASS + sendcmd + B-roll + music E2E verification."""

    def test_single_pass_render_clip_in_spaced_directory(self, tmp_path: Path) -> None:
        spaced_root = tmp_path / "phase 4 spaced dir"
        src_mp4 = _generate_12s_synthetic_av(spaced_root / "source videos" / "clip 12s.mp4")
        broll_mp4 = _generate_mock_broll(spaced_root / "broll assets" / "mock broll.mp4")
        music_mp3 = _generate_mock_music(spaced_root / "music tracks" / "bg music.mp3")
        work_dir = spaced_root / "render temp work"
        out_mp4 = spaced_root / "final outputs" / "short output.mp4"

        words = _build_12s_word_tokens()
        clip = ClipCandidate(
            clip_id="phase4-e2e-01",
            start=0.0,
            end=12.0,
            hook_banner="STOP SCROLLING NOW",
            emphasis_words=["secret", "creator"],
            words=words,
        )
        layout_plan = LayoutPlan(
            clip_id="phase4-e2e-01",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            layout_mode="single_crop",
            keyframes=[
                LayoutKeyframe(timestamp=0.50, center_x=0.25),
                LayoutKeyframe(timestamp=3.65, center_x=0.90),  # inside cut gap
                LayoutKeyframe(timestamp=4.80, center_x=0.75),
                LayoutKeyframe(timestamp=7.00, center_x=0.30),
                LayoutKeyframe(timestamp=10.20, center_x=0.65),
            ],
        )
        broll_cue = BRollCue(
            start=4.50,
            end=7.80,
            query="creator studio",
            asset_path=str(broll_mp4),
            opacity=0.85,
        )
        brand_kit = load_brand_preset("spotlight").model_copy(
            update={"music_track": str(music_mp3)}
        )
        request = RenderRequest(
            job_id="job-phase4",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            layout_plan=layout_plan,
            broll_cues=[broll_cue],
            brand_kit=brand_kit,
            output_path=str(out_mp4),
            fps=30,
        )

        settings = load_settings()
        expected_keeps = resolve_keep_intervals(request, source_duration=12.0, settings=settings)
        mapper = TimelineMapper(expected_keeps)
        assert mapper.output_duration < 12.0
        font_cfg = resolve_font_config(brand_kit)

        encoder = probe_h264_encoder(render_config=settings.render, settings=settings)

        real_subprocess_run = subprocess.run
        ffmpeg_calls: list[list[str]] = []
        ffprobe_calls: list[list[str]] = []
        captured_filter_scripts: list[str] = []
        captured_sendcmd_paths: list[Path] = []
        captured_sendcmd_texts: list[str] = []

        def spy_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
            exe_name = Path(cmd[0]).stem.lower()
            if "ffmpeg" in exe_name:
                ffmpeg_calls.append(list(cmd))
                if "-filter_complex_script" in cmd:
                    script_idx = cmd.index("-filter_complex_script") + 1
                    script_path = Path(cmd[script_idx])
                    script_text = script_path.read_text(encoding="utf-8")
                    captured_filter_scripts.append(script_text)
                    sendcmd_file = script_path.parent / "crop_cmds.txt"
                    if sendcmd_file.is_file():
                        captured_sendcmd_paths.append(sendcmd_file)
                        captured_sendcmd_texts.append(sendcmd_file.read_text(encoding="utf-8"))
            elif "ffprobe" in exe_name:
                ffprobe_calls.append(list(cmd))
            return real_subprocess_run(cmd, *args, **kwargs)

        with patch.object(renderer_module.subprocess, "run", side_effect=spy_run):
            result = render_clip(
                request,
                settings=settings,
                encoder=encoder,
                work_dir=work_dir,
            )

        # 1. Single-pass FFmpeg invocation guarantees
        assert len(ffmpeg_calls) == 1, f"Expected exactly 1 ffmpeg call, got {len(ffmpeg_calls)}"
        assert len(ffprobe_calls) >= 1
        ffmpeg_cmd = ffmpeg_calls[0]
        assert "-filter_complex_script" in ffmpeg_cmd
        assert "-filter_complex" not in ffmpeg_cmd
        assert len(captured_filter_scripts) == 1
        fc_text = captured_filter_scripts[0]

        assert len(captured_sendcmd_paths) == 1
        assert f"sendcmd=f={escape_ffmpeg_filter_path(captured_sendcmd_paths[0])}" in fc_text
        # Dropped cut keyframe (0.90) must not leak; post-jump-cut timestamps must stay in bounds
        assert captured_sendcmd_texts[0].strip()
        for sc_line in captured_sendcmd_texts[0].splitlines():
            ts_str = sc_line.split()[0]
            assert 0.0 <= float(ts_str) <= mapper.output_duration + 1e-6

        assert result.captions_path is not None
        ass_path = Path(result.captions_path)
        assert ass_path.is_file()
        expected_ass_opt = f"ass={escape_ffmpeg_filter_path(ass_path)}"
        if font_cfg.font_dir is not None and Path(font_cfg.font_dir).is_dir():
            expected_ass_opt += f":fontsdir={escape_ffmpeg_filter_path(font_cfg.font_dir)}"
        assert expected_ass_opt in fc_text

        # Temp working dir cleaned up cleanly
        assert list(work_dir.glob("shorts_render_*")) == []

        # 2. Output MP4 exists, non-empty, and matches ffprobe vertical H.264/AAC invariants
        assert out_mp4.is_file()
        assert out_mp4.stat().st_size > 0
        assert result.file_size_bytes == out_mp4.stat().st_size

        probe = _ffprobe_streams(out_mp4)
        streams = probe.get("streams", [])
        video_streams = [s for s in streams if s.get("codec_type") == "video"]
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
        assert len(video_streams) == 1
        assert len(audio_streams) == 1

        v_stream = video_streams[0]
        a_stream = audio_streams[0]
        assert int(v_stream["width"]) == 1080
        assert int(v_stream["height"]) == 1920
        assert v_stream["codec_name"] == "h264"
        assert a_stream["codec_name"] == "aac"
        assert int(a_stream["sample_rate"]) == 48000
        assert "overlay=0:0:enable=" in fc_text
        assert "sidechaincompress=" in fc_text

        v_dur = float(v_stream["duration"])
        a_dur = float(a_stream["duration"])
        fmt_dur = float(probe["format"]["duration"])
        assert abs(v_dur - a_dur) < 0.050, (
            f"A/V duration delta {abs(v_dur - a_dur):.6f}s exceeds 50ms "
            f"(video={v_dur:.6f}s, audio={a_dur:.6f}s)"
        )
        assert fmt_dur < 12.0
        assert abs(fmt_dur - mapper.output_duration) < 0.25

        # 3. Inspect generated .ass captions + hook banner
        ass_text = ass_path.read_text(encoding="utf-8")
        assert "PlayResX: 1080" in ass_text
        assert "PlayResY: 1920" in ass_text

        wordpop_style = _parse_style_map(ass_text, "WordPop")
        assert wordpop_style["MarginV"] == "420"

        hook_style = _parse_style_map(ass_text, "HookBanner")
        assert hook_style["MarginV"] == "220"

        hook_lines = [line for line in ass_text.splitlines() if ",HookBanner," in line]
        assert len(hook_lines) == 1
        assert hook_lines[0].startswith("Dialogue: 1,0:00:00.00,0:00:02.50,HookBanner,")

        word_lines = [line for line in ass_text.splitlines() if ",WordPop," in line]
        assert len(word_lines) > 0
        for line in word_lines:
            assert _SCALE_POP_TAG in line
            # Filler words must be excluded from rendered captions
            plain = re.sub(r"\{[^}]*\}", "", line.split(",,", 1)[1]).upper().split()
            assert "UM" not in plain
            assert "UH" not in plain

        joined_words = "\n".join(word_lines)
        assert "SECRET" in joined_words
        assert "CREATOR" in joined_words
        assert r"{\c&H0000FFFF&}SECRET{\r}" in joined_words
        assert r"{\c&H0000FFFF&}CREATOR{\r}" in joined_words

        dialogue_lines = [line for line in ass_text.splitlines() if line.startswith("Dialogue:")]
        assert dialogue_lines
        for line in dialogue_lines:
            fields = line.split(",", 9)
            start_sec = _parse_ass_timestamp(fields[1])
            end_sec = _parse_ass_timestamp(fields[2])
            assert 0.0 <= start_sec <= end_sec <= fmt_dur + 0.05


class TestPhase4PipelineAnalyzeAndRenderSelected:
    """E2E audio-first pipeline.analyze + lazy pipeline.render_selected on 12s synthetic video."""

    def test_analyze_audio_first_and_render_selected_e2e(self, tmp_path: Path) -> None:
        spaced_root = tmp_path / "phase 4 pipeline dir"
        src_mp4 = _generate_12s_synthetic_av(spaced_root / "inputs" / "talk clip 12s.mp4")
        broll_mp4 = _generate_mock_broll(spaced_root / "mock pixabay" / "studio broll.mp4")
        broll_bytes = broll_mp4.read_bytes()

        words = _build_12s_word_tokens()
        transcript_text = " ".join(w.word for w in words)

        class _FakeGroqTranscriptionClient:
            class audio:
                class transcriptions:
                    @staticmethod
                    def create(**kwargs: Any) -> dict[str, Any]:
                        assert kwargs["model"] == "whisper-large-v3-turbo"
                        assert kwargs["response_format"] == "verbose_json"
                        assert kwargs["timestamp_granularities"] == ["word", "segment"]
                        return {
                            "language": "en",
                            "duration": 12.0,
                            "text": transcript_text,
                            "words": [
                                {"word": w.word, "start": w.start, "end": w.end} for w in words
                            ],
                            "segments": [
                                {
                                    "id": 0,
                                    "start": words[0].start,
                                    "end": words[-1].end,
                                    "text": transcript_text,
                                }
                            ],
                        }

        class _FakeLLMProvider:
            def generate_structured(self, **kwargs: Any) -> LLMHighlightBatch:
                assert kwargs["response_model"] is LLMHighlightBatch
                return LLMHighlightBatch(
                    clips=[
                        LLMClipArc(
                            start_word_idx=0,
                            end_word_idx=len(words) - 1,
                            virality_score=93,
                            hook=24,
                            flow=23,
                            emotion=22,
                            shareability=24,
                            rationale="Tight hook, secret reveal, and actionable payoff.",
                            hook_banner="STOP SCROLLING NOW",
                            emphasis_words=["secret", "creator"],
                            broll_cues=[
                                LLMBRollCue(
                                    start_word_idx=7,
                                    end_word_idx=13,
                                    query="creator studio",
                                )
                            ],
                            title="The Secret Every Creator Uses",
                            description="Daily creator workflow tip #Shorts",
                            hashtags=["#creator", "#shorts", "#tips"],
                        )
                    ]
                )

        analyze_work_dir = spaced_root / "analyze work"
        clips_dir = spaced_root / "clips dir"
        final_dir = spaced_root / "final dir"
        settings = AppSettings(
            pixabay_api_key="test-pixabay-key",
            paths={
                "downloads": spaced_root / "downloads",
                "raw": spaced_root / "raw",
                "clips": clips_dir,
                "final": final_dir,
                "logs": spaced_root / "logs",
            },
            highlight=HighlightConfig(
                min_duration_sec=5.0,
                max_duration_sec=30.0,
                top_candidates=1,
            ),
            broll=BRollConfig(cache_dir=spaced_root / "broll cache"),
        )

        with patch("src.pipeline.download_clip_section") as mock_section_dl:
            analysis = analyze(
                str(src_mp4),
                settings=settings,
                job_id="job-e2e",
                work_dir=analyze_work_dir,
                transcription_client=_FakeGroqTranscriptionClient(),
                llm_provider=_FakeLLMProvider(),
            )
        mock_section_dl.assert_not_called()

        # Audio-first verification: only 16kHz mono MP3 extracted, zero video clips created
        audio_path = Path(analysis.audio_path)
        assert audio_path.is_file()
        audio_probe = _ffprobe_streams(audio_path)
        a_streams = [s for s in audio_probe["streams"] if s["codec_type"] == "audio"]
        v_streams = [s for s in audio_probe["streams"] if s["codec_type"] == "video"]
        assert len(a_streams) == 1
        assert len(v_streams) == 0
        assert a_streams[0]["codec_name"] == "mp3"
        assert int(a_streams[0]["sample_rate"]) == 16000
        assert int(a_streams[0]["channels"]) == 1

        video_exts = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
        for directory in (analyze_work_dir, clips_dir, final_dir):
            if directory.exists():
                found_videos = [
                    p
                    for p in directory.rglob("*")
                    if p.is_file() and p.suffix.lower() in video_exts
                ]
                assert found_videos == [], (
                    f"Unexpected video files created during analyze: {found_videos}"
                )

        assert len(analysis.vocal_peaks) >= 1
        assert len(analysis.candidates) == 1

        def pixabay_handler(request: httpx.Request) -> httpx.Response:
            if "pixabay.com/api/videos" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "total": 1,
                        "totalHits": 1,
                        "hits": [
                            {
                                "id": 888,
                                "duration": 3,
                                "pageURL": "https://pixabay.com/videos/id-888/",
                                "videos": {
                                    "medium": {
                                        "url": "https://cdn.pixabay.com/888.mp4",
                                        "width": 720,
                                        "height": 1280,
                                        "size": len(broll_bytes),
                                    }
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(200, content=broll_bytes)

        encoder = probe_h264_encoder(render_config=settings.render, settings=settings)
        with httpx.Client(transport=httpx.MockTransport(pixabay_handler)) as broll_http:
            render_results = render_selected(
                analysis,
                brand_kit="spotlight",
                settings=settings,
                output_dir=final_dir,
                broll_client=broll_http,
                encoder=encoder,
            )

        assert len(render_results) == 1
        res = render_results[0]
        out_path = Path(res.output_path)
        assert out_path.is_file() and out_path.stat().st_size > 0

        probe = _ffprobe_streams(out_path)
        video_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        audio_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(video_streams) == 1 and len(audio_streams) == 1
        assert int(video_streams[0]["width"]) == 1080
        assert int(video_streams[0]["height"]) == 1920
        assert video_streams[0]["codec_name"] == "h264"
        assert audio_streams[0]["codec_name"] == "aac"
        assert int(audio_streams[0]["sample_rate"]) == 48000

        v_dur = float(video_streams[0]["duration"])
        a_dur = float(audio_streams[0]["duration"])
        fmt_dur = float(probe["format"]["duration"])
        assert abs(v_dur - a_dur) < 0.050, (
            f"A/V duration delta {abs(v_dur - a_dur):.6f}s exceeds 50ms "
            f"(video={v_dur:.6f}s, audio={a_dur:.6f}s)"
        )
        assert fmt_dur < 12.0

        assert res.captions_path is not None
        ass_text = Path(res.captions_path).read_text(encoding="utf-8")
        assert _parse_style_map(ass_text, "WordPop")["MarginV"] == "420"
        for line in ass_text.splitlines():
            if ",WordPop," in line:
                plain = re.sub(r"\{[^}]*\}", "", line.split(",,", 1)[1]).upper().split()
                assert "UM" not in plain
                assert "UH" not in plain
            if line.startswith("Dialogue:"):
                fields = line.split(",", 9)
                start_sec = _parse_ass_timestamp(fields[1])
                end_sec = _parse_ass_timestamp(fields[2])
                assert 0.0 <= start_sec <= end_sec <= fmt_dur + 0.05


class TestArchitectureGuardrailStaticChecks:
    """Verify zero banned imports/terms across src/ and cli.py and os.devnull usage."""

    def test_no_banned_imports_or_terms_across_src_and_cli(self) -> None:
        python_files = sorted(
            [*((PROJECT_ROOT / "src").rglob("*.py")), PROJECT_ROOT / "cli.py"]
        )
        assert len(python_files) >= 10

        for py_file in python_files:
            content = py_file.read_text(encoding="utf-8")
            lowered = content.lower()
            for term in _BANNED_TERMS:
                assert term not in lowered, f"Banned term {term!r} found in {py_file}"

            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0].lower()
                        assert root_mod not in _BANNED_IMPORT_ROOTS, (
                            f"Banned import {alias.name!r} in {py_file}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    root_mod = (node.module or "").split(".")[0].lower()
                    assert root_mod not in _BANNED_IMPORT_ROOTS, (
                        f"Banned import {node.module!r} in {py_file}"
                    )

    def test_hw_encoder_uses_os_devnull_and_priority_order(self) -> None:
        hw_text = (PROJECT_ROOT / "src" / "hw_encoder.py").read_text(encoding="utf-8")
        assert "os.devnull" in hw_text
        assert "/dev/null" not in hw_text
        assert HARDWARE_ENCODER_ORDER == (
            "h264_nvenc",
            "h264_qsv",
            "h264_amf",
            "h264_videotoolbox",
        )
        assert SOFTWARE_ENCODER == "libx264"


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
    match = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", proc.stderr)
    assert match is not None, f"volumedetect output missing mean_volume: {proc.stderr}"
    return float(match.group(1))


class TestV22CreatorSuperSuiteE2E:
    """Real FFmpeg E2E tests for multi-aspect, Devanagari, retention_split, punch-zoom, bleep."""

    def test_retention_split_4_5_short_loop_hindi_punch_zoom_and_intro_outro(
        self, tmp_path: Path
    ) -> None:
        ffmpeg = resolve_ffmpeg_binary()
        bg_dir = tmp_path / "backgrounds"
        bg_dir.mkdir()

        src_mp4 = tmp_path / "main_src.mp4"
        bg_mp4 = bg_dir / "gameplay.mp4"
        intro_mp4 = tmp_path / "intro_silent.mp4"
        outro_mp4 = tmp_path / "outro_mono.mp4"
        out_mp4 = tmp_path / "out_4_5.mp4"

        # Main 3.2s 1280x720 30fps A/V source
        subprocess.run(
            [
                ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=s=1280x720:rate=30:duration=3.2",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3.2",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "96k", str(src_mp4),
            ],
            stdin=subprocess.DEVNULL, check=True, timeout=30,
        )
        # Shorter 0.7s @ 24fps background clip WITH audio (must loop cleanly and strip audio)
        subprocess.run(
            [
                ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=s=720x1280:rate=24:duration=0.7",
                "-f", "lavfi", "-i", "sine=frequency=180:sample_rate=44100:duration=0.7",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "64k", str(bg_mp4),
            ],
            stdin=subprocess.DEVNULL, check=True, timeout=30,
        )
        # Silent 1.0s 1920x1080 24fps intro (no audio stream)
        subprocess.run(
            [
                ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=1920x1080:rate=24:duration=1.0",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                str(intro_mp4),
            ],
            stdin=subprocess.DEVNULL, check=True, timeout=30,
        )
        # 0.8s 640x480 60fps 22050Hz mono outro
        subprocess.run(
            [
                ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=navy:s=640x480:rate=60:duration=0.8",
                "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=22050:duration=0.8",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "64k", str(outro_mp4),
            ],
            stdin=subprocess.DEVNULL, check=True, timeout=30,
        )

        words = [
            WordToken(word="यह", start=0.2, end=0.6),
            WordToken(word="वीडियो", start=0.65, end=1.2),
            WordToken(word="कमाल", start=1.25, end=1.8),
            WordToken(word="है।", start=1.85, end=2.3),
        ]
        clip = ClipCandidate(
            clip_id="v22-ret-4-5",
            start=0.0,
            end=2.5,
            hook_banner="WATCH NOW",
            emphasis_words=["कमाल"],
            words=words,
            aspect_ratio="4:5",
            retention_background="gameplay.mp4",
            punch_zoom_enabled=True,
        )
        plan = LayoutPlan(
            clip_id="v22-ret-4-5",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1350,
            aspect_ratio="4:5",
            mode="retention_split",
            layout_mode="retention_split",
            retention_background="gameplay.mp4",
            keyframes=[
                LayoutKeyframe(timestamp=0.2, center_x=0.30, mode="retention_split"),
                LayoutKeyframe(timestamp=1.5, center_x=0.70, mode="retention_split"),
            ],
        )
        kit = load_brand_preset("spotlight").model_copy(
            update={"intro_clip": str(intro_mp4), "outro_clip": str(outro_mp4)}
        )
        settings = AppSettings(paths={"backgrounds": bg_dir})
        encoder = probe_h264_encoder(render_config=settings.render, settings=settings)

        req = RenderRequest(
            job_id="job-v22-ret",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            keep_intervals=[KeepInterval(start=0.0, end=2.5)],
            layout_plan=plan,
            brand_kit=kit,
            output_path=str(out_mp4),
            fps=30,
            aspect_ratio="4:5",
            retention_background="gameplay.mp4",
            punch_zoom_enabled=True,
        )

        res = render_clip(req, settings=settings, encoder=encoder, work_dir=tmp_path / "work")
        assert out_mp4.is_file() and res.file_size_bytes > 5000

        probe = _ffprobe_streams(out_mp4)
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1 and len(a_streams) == 1
        assert int(v_streams[0]["width"]) == 1080
        assert int(v_streams[0]["height"]) == 1350
        assert v_streams[0]["codec_name"] == "h264"
        assert a_streams[0]["codec_name"] == "aac"
        assert int(a_streams[0]["sample_rate"]) == 48000
        assert int(a_streams[0]["channels"]) == 2

        v_dur = float(v_streams[0]["duration"])
        a_dur = float(a_streams[0]["duration"])
        fmt_dur = float(probe["format"]["duration"])
        assert abs(v_dur - a_dur) < 0.050
        # 1.0s intro + 2.5s main + 0.8s outro = 4.3s
        assert abs(fmt_dur - 4.3) < 0.30

        # ASS stayed anchored to main clip duration (2.5s), 4:5 safe zone, Devanagari font
        assert res.captions_path is not None
        ass_text = Path(res.captions_path).read_text(encoding="utf-8")
        assert "PlayResX: 1080" in ass_text
        assert "PlayResY: 1350" in ass_text
        wordpop_style = _parse_style_map(ass_text, "WordPop")
        hook_style = _parse_style_map(ass_text, "HookBanner")
        assert wordpop_style["MarginV"] == "180"
        assert hook_style["MarginV"] == "110"
        assert wordpop_style["Fontname"] != "Montserrat-Black"
        for line in ass_text.splitlines():
            if line.startswith("Dialogue:"):
                fields = line.split(",", 9)
                start_sec = _parse_ass_timestamp(fields[1])
                end_sec = _parse_ass_timestamp(fields[2])
                assert 0.0 <= start_sec <= end_sec <= 2.55

    def test_aspect_1_1_and_profanity_bleep_audio_levels_e2e(self, tmp_path: Path) -> None:
        ffmpeg = resolve_ffmpeg_binary()
        src_mp4 = tmp_path / "profanity_src.mp4"
        out_mp4 = tmp_path / "out_1_1_bleep.mp4"

        subprocess.run(
            [
                ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=s=1280x720:rate=30:duration=3.5",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3.5",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", str(src_mp4),
            ],
            stdin=subprocess.DEVNULL, check=True, timeout=30,
        )

        words = [
            WordToken(word="Classic", start=0.2, end=0.9),
            WordToken(word="fuck!", start=1.1, end=1.8),
            WordToken(word="class", start=2.1, end=3.0),
        ]
        clip = ClipCandidate(
            clip_id="v22-1-1-bleep",
            start=0.0,
            end=3.2,
            hook_banner="CLEAN AUDIO TEST",
            words=words,
            aspect_ratio="1:1",
            profanity_bleep_enabled=True,
            punch_zoom_enabled=True,
        )
        settings = load_settings()
        encoder = probe_h264_encoder(render_config=settings.render, settings=settings)
        req = RenderRequest(
            job_id="job-v22-bleep",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            keep_intervals=[KeepInterval(start=0.0, end=3.2)],
            brand_kit=BrandKit(),
            output_path=str(out_mp4),
            fps=30,
            aspect_ratio="1:1",
            profanity_bleep_enabled=True,
            punch_zoom_enabled=True,
        )

        res = render_clip(req, settings=settings, encoder=encoder)
        probe = _ffprobe_streams(out_mp4)
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert int(v_streams[0]["width"]) == 1080
        assert int(v_streams[0]["height"]) == 1080
        v_dur = float(v_streams[0]["duration"])
        a_dur = float(a_streams[0]["duration"])
        assert abs(v_dur - a_dur) < 0.050

        ass_text = Path(res.captions_path or "").read_text(encoding="utf-8")
        assert "PlayResX: 1080" in ass_text
        assert "PlayResY: 1080" in ass_text
        assert _parse_style_map(ass_text, "WordPop")["MarginV"] == "120"

        # Benign words ("Classic", "class") keep full loudness; profanity ("fuck!") is bleeped
        db_classic = _measure_mean_volume_db(out_mp4, 0.30, 0.80)
        db_bleep = _measure_mean_volume_db(out_mp4, 1.25, 1.65)
        db_class = _measure_mean_volume_db(out_mp4, 2.25, 2.85)
        assert db_classic > -26.0
        assert db_class > -26.0
        assert -46.0 < db_bleep < db_classic - 6.0


def test_post_render_quality_gate_flags_black_silent_output_and_reports_av_durations(
    tmp_path: Path,
) -> None:
    """Real FFmpeg render of a black + silent clip triggers black/silence warnings and durations."""
    ffmpeg = resolve_ffmpeg_binary()
    src_mp4 = tmp_path / "black_silent.mp4"
    out_mp4 = tmp_path / "rendered_black_silent.mp4"
    subprocess.run(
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
            "color=c=black:s=640x360:r=30:d=2.2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t",
            "2.2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(src_mp4),
        ],
        check=True,
        timeout=30,
    )

    settings = load_settings()
    encoder = probe_h264_encoder(render_config=settings.render, settings=settings)
    req = RenderRequest(
        job_id="job-qgate",
        source_path=str(src_mp4),
        clip=ClipCandidate(clip_id="bs1", start=0.0, end=2.0),
        keep_intervals=[KeepInterval(start=0.0, end=2.0)],
        brand_kit=BrandKit(captions_enabled=False, hook_banner_enabled=False),
        output_path=str(out_mp4),
        fps=30,
        burn_captions=False,
        collection="qa-check",
    )

    res = render_clip(req, settings=settings, encoder=encoder)
    assert res.collection == "qa-check"
    assert res.video_duration_sec is not None and res.video_duration_sec > 1.5
    assert res.audio_duration_sec is not None and res.audio_duration_sec > 1.5
    assert res.av_duration_delta_sec is not None
    assert res.av_duration_delta_sec == round(res.audio_duration_sec - res.video_duration_sec, 6)
    joined_warnings = " | ".join(res.quality_warnings).lower()
    assert "black" in joined_warnings, f"Expected black frame warning, got {res.quality_warnings}"
    assert "silent" in joined_warnings, f"Expected silence warning, got {res.quality_warnings}"
