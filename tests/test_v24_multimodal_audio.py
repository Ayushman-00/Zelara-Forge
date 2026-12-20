"""Comprehensive tests for Phase 11 (v2.4) multimodal visual curation & attached audio render."""

from __future__ import annotations

import ast
import base64
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from PIL import Image

from src.config import AppSettings, HighlightConfig, MultimodalConfig, PathsConfig
from src.contracts import (
    BrandKit,
    ClipCandidate,
    KeepInterval,
    LayoutKeyframe,
    LayoutPlan,
    RenderRequest,
    Transcript,
    WordToken,
)
from src.ffmpeg_utils import resolve_ffmpeg_binary, resolve_ffprobe_binary
from src.hw_encoder import EncoderSelection
from src.multimodal_vision import (
    MultimodalClipBatch,
    MultimodalClipItem,
    MultimodalVisionError,
    curate_visual_shorts,
)
from src.pipeline import analyze, render_selected
from src.renderer import (
    build_single_pass_filtergraph,
    render_clip,
    resolve_keep_intervals,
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
    "webvtt",
    "streamlit",
    "customtkinter",
    "cv2",
    "videowriter",
    "llama-3.3-70b",
    "gemini-" + "2.5-flash",
)


def _ffprobe_streams(path: Path) -> dict[str, Any]:
    ffprobe = resolve_ffprobe_binary()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels,duration"
            ":format=duration",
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


def _measure_mean_volume_db(
    media_path: Path, start_sec: float = 0.0, end_sec: float = 2.0
) -> float:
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
    assert match is not None, f"volumedetect missing mean_volume: {proc.stderr}"
    return float(match.group(1))


def _extract_pcm_mono(media_path: Path, *, sample_rate: int = 48000) -> np.ndarray:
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
            str(sample_rate),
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


def _generate_multishot_voiceless_mp4(
    out_path: Path,
    *,
    static_sec: float = 6.0,
    action_sec: float = 6.0,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
) -> Path:
    """Create a real voiceless (`-an`) MP4 with a static first shot and high-motion second shot."""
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
            f"color=c=navy:s={width}x{height}:rate={fps}:duration={static_sec}",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s={width}x{height}:rate={fps}:duration={action_sec}",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-an",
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
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


def _generate_av_mp4(
    out_path: Path,
    *,
    duration_sec: float = 4.0,
    freq: float = 440.0,
    with_audio: bool = True,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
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
                f"sine=frequency={freq}:sample_rate=44100:duration={duration_sec}",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
            ]
        )
    else:
        cmd.append("-an")
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out_path)])
    proc = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


def _generate_audio_file(
    out_path: Path,
    *,
    duration_sec: float = 3.2,
    freq: float = 440.0,
    sample_rate: int = 16000,
    channels: int = 1,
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
        f"sine=frequency={freq}:sample_rate={sample_rate}:duration={duration_sec}",
        "-ac",
        str(channels),
    ]
    if out_path.suffix.lower() == ".mp3":
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "64k"])
    cmd.append(str(out_path))
    proc = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


def _sw_encoder() -> EncoderSelection:
    return EncoderSelection(
        codec="libx264",
        is_hardware=False,
        output_args=[
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "24",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ],
    )


class _RecordingMultimodalClient:
    def __init__(self, response: Any | Exception) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class TestMultimodalVisionCuration:
    """Verify 320px visual probing, Gemini vision, loud error, and offline motion mode."""

    def test_zero_top_level_google_import_and_zero_banned_terms(self) -> None:
        for rel in ("src/multimodal_vision.py", "src/renderer.py"):
            content = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            lowered = content.lower()
            for term in _BANNED_TERMS:
                assert term not in lowered, f"Banned term {term!r} found in {rel}"

            tree = ast.parse(content, filename=rel)
            if rel == "src/multimodal_vision.py":
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            assert not alias.name.startswith("google")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        assert not node.module.startswith("google")

    def test_curate_visual_shorts_mocked_gemini_on_voiceless_mp4(self, tmp_path: Path) -> None:
        mp4 = _generate_multishot_voiceless_mp4(tmp_path / "voiceless_demo.mp4")
        batch = MultimodalClipBatch(
            clips=[
                MultimodalClipItem(
                    start_sec=5.5,
                    end_sec=14.0,  # intentionally exceeds 12.0s -> clamped to 12.0
                    virality_score=91,
                    hook=24,
                    flow=22,
                    emotion=21,
                    shareability=24,
                    rationale="Sharp transition into colorful dynamic pattern.",
                    hook_banner="WAIT FOR THE SHIFT",
                    title="Color Shift Reveal",
                    description="Watch the frame transform.",
                    hashtags=["#visual", "shorts"],
                    broll_queries=["neon grid", "abstract motion"],
                ),
                MultimodalClipItem(
                    start_sec=0.5,  # < eff_start (1.5) when trimmed -> clamped to 1.5
                    end_sec=4.8,
                    virality_score=74,
                    hook=18,
                    flow=19,
                    emotion=18,
                    shareability=19,
                    rationale="Calm intro.",
                    hook_banner="CALM INTRO",
                    title="Opening Scene",
                    description="Steady opening.",
                    hashtags=["#intro"],
                    broll_queries=[],
                ),
            ]
        )
        client = _RecordingMultimodalClient(SimpleNamespace(parsed=batch, text=""))
        imported_tr = Transcript(
            source_id="vo",
            duration_sec=8.0,
            words=[
                WordToken(word="Look", start=0.2, end=0.5),
                WordToken(word="at", start=0.6, end=0.8),
                WordToken(word="this", start=0.9, end=1.3),
                WordToken(word="shift", start=1.4, end=1.9),
            ],
        )
        settings = AppSettings(
            _env_file=None,
            multimodal=MultimodalConfig(max_keyframes=10, frame_width=320),
        )

        # Pass duration_sec=0.0 to exercise ffprobe duration auto-probing
        candidates, mode = curate_visual_shorts(
            mp4,
            0.0,
            analyze_start_sec=1.5,
            analyze_end_sec=11.5,
            custom_prompt="focus on transitions",
            max_clips=2,
            imported_transcript=imported_tr,
            settings=settings,
            multimodal_client=client,
        )

        assert mode == "multimodal_vision"
        assert len(candidates) == 2
        assert candidates[0].clip_id == "clip-01"
        assert candidates[0].curation_mode == "multimodal_vision"
        assert 5.3 <= candidates[0].start <= 6.1
        assert candidates[0].end == pytest.approx(11.5)
        assert candidates[0].hashtags == ["#visual", "#shorts"]
        assert len(candidates[0].broll_cues) == 2
        assert all(
            candidates[0].start <= c.start < c.end <= candidates[0].end
            for c in candidates[0].broll_cues
        )
        assert candidates[1].start == pytest.approx(1.5)
        assert 4.7 <= candidates[1].end <= 6.3

        assert len(client.calls) == 1
        call = client.calls[0]
        assert call["model"] == "gemini-3.5-flash-lite"
        contents = call["contents"]
        text_joined = "\n".join(p["text"] for p in contents if isinstance(p, dict) and "text" in p)
        assert "focus on transitions" in text_joined
        assert "Shot boundaries" in text_joined
        assert "0.2s:Look" in text_joined
        assert candidates[0].resolved_curation_mode == "gemini_vision"
        assert "vision_ai" in candidates[0].signals_used
        assert candidates[0].signal_evidence is not None and "@" in candidates[0].signal_evidence
        image_parts = [
            p["inline_data"]
            for p in contents
            if isinstance(p, dict) and isinstance(p.get("inline_data"), dict)
        ]
        assert 1 <= len(image_parts) <= settings.multimodal.max_requests_per_video
        assert all(part["mime_type"] == "image/jpeg" for part in image_parts)
        first_img = Image.open(io.BytesIO(base64.b64decode(image_parts[0]["data"])))
        # 4x4 peak-anchored contact sheet with 320px cells -> 1280px wide.
        assert first_img.width == 320 * 4
        assert first_img.height == 180 * 4

    def test_curate_visual_shorts_httpx_rest_when_google_genai_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mp4 = _generate_multishot_voiceless_mp4(
            tmp_path / "rest.mp4", static_sec=3.0, action_sec=5.0
        )
        monkeypatch.setitem(sys.modules, "google", None)  # type: ignore[arg-type]
        monkeypatch.setitem(sys.modules, "google.genai", None)  # type: ignore[arg-type]
        monkeypatch.setitem(sys.modules, "google.genai.types", None)  # type: ignore[arg-type]

        posted: list[dict[str, Any]] = []
        rest_payload = {
            "clips": [
                {
                    "start_sec": 2.5,
                    "end_sec": 7.5,
                    "virality_score": 88,
                    "hook": 22,
                    "flow": 22,
                    "emotion": 21,
                    "shareability": 23,
                    "rationale": "Strong visual shift.",
                    "hook_banner": "WATCH THE CHANGE",
                    "title": "Visual Change",
                    "description": "Short clip",
                    "hashtags": ["#shorts"],
                    "broll_queries": ["camera zoom"],
                }
            ]
        }

        def fake_post(
            url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float
        ) -> Any:
            posted.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {
                    "candidates": [
                        {"content": {"parts": [{"text": json_dumps}]}}
                    ]
                },
            )

        json_dumps = json.dumps(rest_payload)
        settings = AppSettings(
            _env_file=None,
            gemini_api_key="AIzaTestRestKey",
            multimodal=MultimodalConfig(
                vision_model="gemini-3.5-flash-lite", max_keyframes=6, frame_width=320
            ),
        )
        with patch("src.multimodal_vision.httpx.post", side_effect=fake_post):
            candidates, mode = curate_visual_shorts(mp4, 8.0, settings=settings)

        assert mode == "multimodal_vision"
        assert len(candidates) == 1
        assert candidates[0].resolved_curation_mode == "gemini_vision"
        assert 2.4 <= candidates[0].start <= 3.3
        assert 7.4 <= candidates[0].end <= 7.8
        assert len(posted) == 1
        assert (
            posted[0]["url"]
            == "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-3.5-flash-lite:generateContent"
        )
        assert posted[0]["headers"]["x-goog-api-key"] == "AIzaTestRestKey"
        body = posted[0]["json"]
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        assert body["generationConfig"]["responseJsonSchema"]["additionalProperties"] is False
        inline_parts = [
            p["inlineData"]
            for p in body["contents"][0]["parts"]
            if "inlineData" in p
        ]
        assert 1 <= len(inline_parts) <= settings.multimodal.max_requests_per_video
        assert inline_parts[0]["mimeType"] == "image/jpeg"

    def test_curate_visual_shorts_fails_loudly_on_gemini_errors_zero_fallback(
        self, tmp_path: Path
    ) -> None:
        mp4 = _generate_multishot_voiceless_mp4(
            tmp_path / "err.mp4", static_sec=2.5, action_sec=2.5
        )
        settings = AppSettings(_env_file=None, gemini_api_key="test-key")

        # 0. Disallowed model fails loudly
        with pytest.raises(ValueError):
            MultimodalConfig(model="gemini-" + "2.5-flash")

        # 1. API failure -> MultimodalVisionError (NO silent fallback to visual_motion)
        err_client = _RecordingMultimodalClient(RuntimeError("429 quota exhausted"))
        with pytest.raises(MultimodalVisionError, match="429 quota exhausted"):
            curate_visual_shorts(mp4, 5.0, settings=settings, multimodal_client=err_client)

        # 2. Malformed JSON -> MultimodalVisionError
        bad_client = _RecordingMultimodalClient(SimpleNamespace(parsed=None, text="{bad-json"))
        with pytest.raises(MultimodalVisionError, match="schema validation"):
            curate_visual_shorts(mp4, 5.0, settings=settings, multimodal_client=bad_client)

        # 3. HTTP error in REST mode -> MultimodalVisionError
        def failing_post(*args: Any, **kwargs: Any) -> Any:
            raise httpx.ConnectError("network unreachable")

        with (
            patch("src.multimodal_vision.httpx.post", side_effect=failing_post),
            pytest.raises(MultimodalVisionError, match="network unreachable"),
        ):
            curate_visual_shorts(mp4, 5.0, settings=settings)

    def test_curate_visual_shorts_offline_motion_fallback_and_trimmed_window(
        self, tmp_path: Path
    ) -> None:
        mp4 = _generate_multishot_voiceless_mp4(
            tmp_path / "motion_offline.mp4",
            static_sec=6.0,
            action_sec=6.0,
        )
        # No GEMINI_API_KEY and no multimodal_client -> pure FFmpeg 320px motion/shot curation
        settings = AppSettings(
            _env_file=None,
            gemini_api_key="",
            highlight=HighlightConfig(min_duration_sec=20.0, max_duration_sec=75.0),
        )
        candidates, mode = curate_visual_shorts(mp4, 12.0, settings=settings, max_clips=1)
        assert mode == "visual_motion"
        assert len(candidates) == 1
        cand = candidates[0]
        assert cand.curation_mode == "visual_motion"
        # Adapted eff_min_dur for 12s clip = min(20, max(3, 12*0.45)) = 5.4s
        assert 5.4 - 1e-3 <= cand.duration <= 12.0 + 1e-3
        # High-motion second half [6.0, 12.0] beats completely static first half [0.0, 6.0]
        assert cand.end > 6.5

        # Trimmed window [4.0, 11.0] preserves original source-clip timestamps
        trimmed_cands, trimmed_mode = curate_visual_shorts(
            mp4,
            12.0,
            analyze_start_sec=4.0,
            analyze_end_sec=11.0,
            settings=settings,
            max_clips=2,
        )
        assert trimmed_mode == "visual_motion"
        assert len(trimmed_cands) >= 1
        for item in trimmed_cands:
            assert item.start >= 4.0
            assert item.end <= 11.0

    def test_pipeline_analyze_on_voiceless_mp4_e2e(self, tmp_path: Path) -> None:
        mp4 = _generate_multishot_voiceless_mp4(
            tmp_path / "silent_source.mp4",
            static_sec=5.0,
            action_sec=5.0,
        )
        settings = AppSettings(
            _env_file=None,
            gemini_api_key="",
            paths=PathsConfig(
                downloads=tmp_path / "dl",
                final=tmp_path / "final",
                raw=tmp_path / "raw",
            ),
        )
        # 1. Pure offline voiceless analyze (real FFmpeg silent MP3 + 320px motion curation)
        res_offline = analyze(
            str(mp4),
            settings=settings,
            job_id="job-voiceless-offline",
            work_dir=tmp_path / "w_offline",
        )
        assert res_offline.has_voice is False
        assert res_offline.curation_mode == "visual_motion"
        assert Path(res_offline.audio_path).is_file()
        assert res_offline.transcript.words == []
        assert len(res_offline.candidates) >= 1
        assert all(c.curation_mode == "visual_motion" for c in res_offline.candidates)

        # 2. Voiceless analyze with Gemini client + real imported audio file
        vo_wav = _generate_audio_file(tmp_path / "voiceover.wav", duration_sec=4.0, freq=523.25)

        class _FakeGroqClient:
            def __init__(self) -> None:
                self.audio = self
                self.transcriptions = self

            def create(self, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    language="en",
                    duration=4.0,
                    text="Look at this visual demo",
                    words=[
                        {"word": "Look", "start": 0.2, "end": 0.7},
                        {"word": "at", "start": 0.8, "end": 1.1},
                        {"word": "this", "start": 1.2, "end": 1.7},
                        {"word": "visual", "start": 1.8, "end": 2.6},
                        {"word": "demo", "start": 2.7, "end": 3.5},
                    ],
                    segments=[],
                )

        mm_batch = MultimodalClipBatch(
            clips=[
                MultimodalClipItem(
                    start_sec=4.0,
                    end_sec=9.5,
                    virality_score=90,
                    hook=23,
                    flow=22,
                    emotion=22,
                    shareability=23,
                    rationale="Matches narration transition.",
                    hook_banner="WATCH THIS DEMO",
                    title="Product Demo",
                    description="Live visual demo",
                    hashtags=["#demo", "#shorts"],
                    broll_queries=[],
                )
            ]
        )
        mm_client = _RecordingMultimodalClient(SimpleNamespace(parsed=mm_batch, text=""))

        res_mm = analyze(
            str(mp4),
            settings=settings,
            job_id="job-voiceless-mm",
            work_dir=tmp_path / "w_mm",
            transcription_client=_FakeGroqClient(),
            imported_audio_path=vo_wav,
            custom_audio_mode="replace",
            custom_audio_volume=1.15,
            multimodal_client=mm_client,
        )
        assert res_mm.has_voice is False
        assert res_mm.curation_mode == "multimodal_vision"
        assert res_mm.imported_audio_path == str(vo_wav.resolve())
        assert len(res_mm.candidates) == 1
        cand = res_mm.candidates[0]
        assert cand.custom_audio_path == str(vo_wav.resolve())
        assert cand.custom_audio_mode == "replace"
        assert cand.custom_audio_volume == pytest.approx(1.15)
        assert cand.words[0].start == pytest.approx(cand.start + 0.2)
        assert cand.words[-1].end == pytest.approx(cand.start + 3.5)


class TestRendererCustomAudioAttachment:
    """Verify filtergraph construction, sync invariants, and live FFmpeg custom audio render."""

    def test_missing_custom_audio_fails_loudly_and_sync_invariant_holds(
        self, tmp_path: Path
    ) -> None:
        missing_wav = tmp_path / "does_not_exist.wav"
        src_mp4 = tmp_path / "src.mp4"
        src_mp4.write_bytes(b"mp4")

        with pytest.raises(FileNotFoundError, match="Custom audio file not found"):
            build_single_pass_filtergraph(
                keep_intervals=[KeepInterval(start=0.0, end=4.0)],
                custom_audio_path=missing_wav,
            )

        bad_req = RenderRequest(
            job_id="job-bad-ca",
            source_path=str(src_mp4),
            clip=ClipCandidate(clip_id="c1", start=0.0, end=4.0),
            custom_audio_path=str(missing_wav),
            output_path=str(tmp_path / "out.mp4"),
        )
        with pytest.raises(FileNotFoundError, match="Custom audio file not found"):
            render_clip(bad_req)

        # Timeline sync invariant: silence gaps + chopped keep_intervals + seamless_loop
        # must collapse to continuous [clip.start, clip.end] when custom_audio_path is set.
        vo_wav = tmp_path / "vo.wav"
        vo_wav.write_bytes(b"wav-placeholder")
        words_with_gap = [
            WordToken(word="Hello", start=10.2, end=10.7),
            WordToken(word="world", start=14.0, end=14.6),
        ]
        clip = ClipCandidate(
            clip_id="c-sync",
            start=10.0,
            end=18.0,
            words=words_with_gap,
            keep_intervals=[
                KeepInterval(start=10.0, end=11.0),
                KeepInterval(start=13.8, end=15.0),
            ],
            custom_audio_path=str(vo_wav),
            custom_audio_mode="mix",
            custom_audio_volume=1.25,
            seamless_loop_enabled=True,
        )
        req_sync = RenderRequest(
            job_id="job-sync",
            source_path=str(src_mp4),
            clip=clip,
            words=words_with_gap,
            keep_intervals=[KeepInterval(start=10.0, end=11.0)],
            jump_cuts_enabled=True,
            seamless_loop_enabled=True,
        )
        kept = resolve_keep_intervals(req_sync, source_duration=25.0)
        assert kept == [KeepInterval(start=10.0, end=18.0)]

        # Filtergraph inspection: mix mode with has_audio=True uses 0.35 + amix
        music_mp3 = tmp_path / "music.mp3"
        music_mp3.write_bytes(b"mp3")
        fg_mix = build_single_pass_filtergraph(
            keep_intervals=kept,
            has_audio=True,
            words=words_with_gap,
            profanity_bleep_enabled=False,
            music_path=music_mp3,
            music_volume=0.2,
            micro_sfx_enabled=True,
            hook_banner_text="HOOK",
            seamless_loop_enabled=True,
            custom_audio_path=vo_wav,
            custom_audio_mode="mix",
            custom_audio_volume=1.25,
        )
        assert fg_mix.custom_audio_path == str(vo_wav.resolve())
        assert "-i" in fg_mix.extra_input_args
        assert str(vo_wav.resolve()) in fg_mix.extra_input_args
        assert "apad=whole_dur=8.000000,atrim=0:8.000000" in fg_mix.filter_complex
        assert "volume=1.250[acustom]" in fg_mix.filter_complex
        assert "volume=0.35[acut_mix]" in fg_mix.filter_complex
        assert "[acut_mix][acustom]amix=inputs=2:duration=first:normalize=0[avoice]" in (
            fg_mix.filter_complex
        )
        assert "sidechaincompress" in fg_mix.filter_complex
        assert "afade=t=in" in fg_mix.filter_complex

        # Replace mode with has_audio=True omits [0:a] / [acut] so no unconnected pads occur
        fg_replace = build_single_pass_filtergraph(
            keep_intervals=kept,
            has_audio=True,
            custom_audio_path=vo_wav,
            custom_audio_mode="replace",
            custom_audio_volume=0.9,
        )
        assert "[0:a]" not in fg_replace.filter_complex
        assert "[acut]" not in fg_replace.filter_complex
        assert "[acustom]anull[avoice]" in fg_replace.filter_complex
        assert "volume=0.900[acustom]" in fg_replace.filter_complex

    def test_live_ffmpeg_render_silent_mp4_with_attached_audio_replace_and_ass(
        self, tmp_path: Path
    ) -> None:
        spaced_dir = tmp_path / "spaced render dir"
        silent_mp4 = _generate_av_mp4(
            spaced_dir / "silent video.mp4",
            duration_sec=4.0,
            with_audio=False,
        )
        # Shorter 3.0s 16kHz mono speech-tone WAV (tests apad + resample + mastering + volume)
        vo_wav = _generate_audio_file(
            spaced_dir / "narration voice.wav",
            duration_sec=3.0,
            freq=440.0,
            sample_rate=16000,
            channels=1,
        )
        music_mp3 = _generate_audio_file(
            spaced_dir / "bg track.mp3",
            duration_sec=2.0,
            freq=180.0,
            sample_rate=44100,
            channels=2,
        )
        words = [
            WordToken(word="First", start=0.2, end=0.7),
            # Large 1.3s gap between words must NOT chop video when custom_audio_path is set
            WordToken(word="Second", start=2.0, end=2.8),
        ]
        clip = ClipCandidate(
            clip_id="voiceless-replace",
            start=0.0,
            end=4.0,
            hook_banner="ATTACHED AUDIO",
            emphasis_words=["Second"],
            words=words,
            custom_audio_path=str(vo_wav),
            custom_audio_mode="replace",
            custom_audio_volume=1.1,
        )
        plan = LayoutPlan(
            clip_id="voiceless-replace",
            source_width=1280,
            source_height=720,
            target_width=1080,
            target_height=1920,
            keyframes=[LayoutKeyframe(timestamp=0.5, center_x=0.5)],
        )
        out_mp4 = spaced_dir / "rendered replace.mp4"
        req = RenderRequest(
            job_id="job-ca-replace",
            source_path=str(silent_mp4),
            clip=clip,
            words=words,
            layout_plan=plan,
            brand_kit=BrandKit(music_track=str(music_mp3), music_volume=0.18),
            output_path=str(out_mp4),
            fps=24,
            jump_cuts_enabled=True,
        )
        res = render_clip(req, encoder=_sw_encoder(), work_dir=spaced_dir / "work")
        assert out_mp4.is_file() and res.file_size_bytes > 5000
        assert res.captions_path is not None
        ass_text = Path(res.captions_path).read_text(encoding="utf-8")
        assert "FIRST" in ass_text and "SECOND" in ass_text
        assert "ATTACHED AUDIO" in ass_text

        probe = _ffprobe_streams(out_mp4)
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1 and len(a_streams) == 1
        assert int(v_streams[0]["width"]) == 1080
        assert int(v_streams[0]["height"]) == 1920
        assert a_streams[0]["codec_name"] == "aac"
        assert int(a_streams[0]["sample_rate"]) == 48000
        assert int(a_streams[0]["channels"]) == 2
        v_dur = float(v_streams[0]["duration"])
        a_dur = float(a_streams[0]["duration"])
        assert abs(v_dur - a_dur) < 0.050
        # Full 4.0s duration preserved (no jump-cut chopping)
        assert float(probe["format"]["duration"]) == pytest.approx(4.0, abs=0.20)

        mean_db = _measure_mean_volume_db(out_mp4, 0.1, 2.8)
        assert mean_db > -31.0

    def test_live_ffmpeg_render_audible_mp4_with_attached_audio_mix_mode(
        self, tmp_path: Path
    ) -> None:
        # Source video carries 440Hz tone; attached WAV carries 880Hz tone
        src_mp4 = _generate_av_mp4(
            tmp_path / "src_440.mp4",
            duration_sec=3.5,
            freq=440.0,
            with_audio=True,
        )
        vo_wav = _generate_audio_file(
            tmp_path / "vo_880.wav",
            duration_sec=3.5,
            freq=880.0,
            sample_rate=44100,
            channels=2,
        )
        out_mp4 = tmp_path / "out_mix.mp4"
        clip = ClipCandidate(
            clip_id="mix-01",
            start=0.0,
            end=3.5,
            words=[
                WordToken(word="Mix", start=0.2, end=0.9),
                WordToken(word="Test", start=1.5, end=2.2),
            ],
            custom_audio_path=str(vo_wav),
            custom_audio_mode="mix",
            custom_audio_volume=1.0,
        )
        req = RenderRequest(
            job_id="job-ca-mix",
            source_path=str(src_mp4),
            clip=clip,
            brand_kit=BrandKit(captions_enabled=True, hook_banner_enabled=False),
            output_path=str(out_mp4),
            fps=24,
        )
        render_clip(req, encoder=_sw_encoder(), work_dir=tmp_path / "work")
        probe = _ffprobe_streams(out_mp4)
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1 and len(a_streams) == 1
        assert a_streams[0]["codec_name"] == "aac"
        assert abs(float(v_streams[0]["duration"]) - float(a_streams[0]["duration"])) < 0.050

        # Verify both 440Hz (attenuated source) and 880Hz (attached audio) coexist in the mix
        pcm = _extract_pcm_mono(out_mp4, sample_rate=48000)
        window = pcm[24000:72000]  # 1.0s steady window
        spectrum = np.abs(np.fft.rfft(window))
        freqs = np.fft.rfftfreq(len(window), d=1.0 / 48000.0)
        mag_440 = float(spectrum[(freqs >= 430.0) & (freqs <= 450.0)].max())
        mag_880 = float(spectrum[(freqs >= 870.0) & (freqs <= 890.0)].max())
        mag_noise = float(spectrum[(freqs >= 1200.0) & (freqs <= 1400.0)].max())
        assert mag_440 > mag_noise * 5.0
        assert mag_880 > mag_noise * 5.0
        assert mag_880 > mag_440 * 1.3

    def test_live_pipeline_analyze_and_render_selected_voiceless_imported_audio_e2e(
        self, tmp_path: Path
    ) -> None:
        silent_mp4 = _generate_multishot_voiceless_mp4(
            tmp_path / "e2e_silent.mp4",
            static_sec=3.0,
            action_sec=3.0,
            width=1280,
            height=720,
            fps=24,
        )
        vo_wav = _generate_audio_file(
            tmp_path / "e2e_vo.wav",
            duration_sec=3.5,
            freq=523.25,
            sample_rate=16000,
            channels=1,
        )

        class _FakeGroqClient:
            def __init__(self) -> None:
                self.audio = self
                self.transcriptions = self

            def create(self, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    language="en",
                    duration=3.5,
                    text="Voiceless clip with fresh audio",
                    words=[
                        {"word": "Voiceless", "start": 0.2, "end": 0.8},
                        {"word": "clip", "start": 0.9, "end": 1.3},
                        {"word": "with", "start": 1.9, "end": 2.2},
                        {"word": "fresh", "start": 2.3, "end": 2.7},
                        {"word": "audio", "start": 2.8, "end": 3.3},
                    ],
                    segments=[],
                )

        settings = AppSettings(
            _env_file=None,
            gemini_api_key="",
            paths=PathsConfig(
                downloads=tmp_path / "dl",
                final=tmp_path / "final",
                raw=tmp_path / "raw",
            ),
            highlight=HighlightConfig(top_candidates=1),
        )
        analysis = analyze(
            str(silent_mp4),
            settings=settings,
            job_id="job-e2e-v24",
            work_dir=tmp_path / "dl_work",
            transcription_client=_FakeGroqClient(),
            imported_audio_path=vo_wav,
            custom_audio_mode="replace",
            custom_audio_volume=1.0,
        )
        assert analysis.has_voice is False
        assert analysis.curation_mode == "visual_motion"
        assert len(analysis.candidates) >= 1

        results = render_selected(
            analysis,
            settings=settings,
            output_dir=tmp_path / "final_out",
            encoder=_sw_encoder(),
        )
        assert len(results) == 1
        res = results[0]
        out_mp4 = Path(res.output_path)
        assert out_mp4.is_file() and res.file_size_bytes > 5000
        assert res.captions_path is not None
        ass_text = Path(res.captions_path).read_text(encoding="utf-8")
        assert "VOICELESS" in ass_text
        assert "AUDIO" in ass_text

        probe = _ffprobe_streams(out_mp4)
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1 and len(a_streams) == 1
        assert int(v_streams[0]["width"]) == 1080
        assert int(v_streams[0]["height"]) == 1920
        assert a_streams[0]["codec_name"] == "aac"
        assert abs(float(v_streams[0]["duration"]) - float(a_streams[0]["duration"])) < 0.050
        assert _measure_mean_volume_db(out_mp4, 0.2, 2.5) > -28.0


class TestPhase11AudioClassificationCachingAndFusion:
    """Verify 4 kHz audio classification, section cache, timeline fusion, RPM & modes."""

    def test_classify_source_audio_silent_aac_steady_tone_and_modulated(
        self, tmp_path: Path
    ) -> None:
        from src.ingest import classify_source_audio, extract_rms_buckets

        ffmpeg = resolve_ffmpeg_binary()

        # 1. Silent AAC track inside MP4 (has_audio_stream=True, yet RMS == 0) -> voiceless.
        silent_aac = tmp_path / "silent_aac.mp4"
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=160x90:r=10:d=2",
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=2",
                "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", "-shortest", str(silent_aac),
            ],
            check=True,
        )
        assert classify_source_audio(silent_aac, has_audio_stream=True) == "voiceless"
        buckets_sil = extract_rms_buckets(silent_aac, bucket_sec=0.5)
        assert len(buckets_sil) >= 3 and max(buckets_sil) < 0.001

        # 2. Steady constant sine tone -> non_speech_audio.
        tone_wav = _generate_audio_file(tmp_path / "tone.wav", duration_sec=3.0, freq=440.0)
        assert classify_source_audio(tone_wav, has_audio_stream=True) == "non_speech_audio"

        # 3. Modulated bursts with pauses (speech-like dynamics) -> speech.
        speech_like = tmp_path / "speech_like.wav"
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-f", "lavfi", "-i", "sine=f=300:r=16000:d=3",
                "-af", "volume='if(lt(mod(t,0.6),0.3),1,0)':eval=frame",
                str(speech_like),
            ],
            check=True,
        )
        assert classify_source_audio(speech_like, has_audio_stream=True) == "speech"
        buckets_sp = extract_rms_buckets(speech_like, bucket_sec=0.5)
        assert len(buckets_sp) >= 5 and max(buckets_sp) > 0.05

        # 4. Explicit has_audio_stream=False returns voiceless immediately.
        assert classify_source_audio(tmp_path / "nonexistent.mp4", has_audio_stream=False) == (
            "voiceless"
        )

    def test_section_cache_key_and_download_clip_section_hit(self, tmp_path: Path) -> None:
        from src.ingest import compute_section_cache_key, download_clip_section

        k1 = compute_section_cache_key("https://example.com/v?a=1", 10.001, 25.499)
        k2 = compute_section_cache_key("https://example.com/v?a=1", 10.004, 25.502)
        k3 = compute_section_cache_key("https://example.com/v?a=1", 10.02, 25.50)
        assert k1 == k2
        assert k1 != k3

        src_mp4 = _generate_av_mp4(tmp_path / "src.mp4", duration_sec=6.0, with_audio=True)
        settings = AppSettings(
            _env_file=None,
            paths=PathsConfig(raw=tmp_path / "raw"),
        )
        out_a = tmp_path / "out_a.mp4"
        out_b = tmp_path / "out_b.mp4"

        calls = {"count": 0}
        real_run = subprocess.run

        def _counting_run(cmd: list[str], **kwargs: Any) -> Any:
            calls["count"] += 1
            return real_run(cmd, **kwargs)

        with patch("src.ingest.subprocess.run", side_effect=_counting_run):
            download_clip_section(str(src_mp4), 1.0, 3.0, out_a, pad_sec=0.5, settings=settings)
            assert calls["count"] == 1
            # Second call with same rounded bounds hits raw/section_cache/ without FFmpeg!
            download_clip_section(str(src_mp4), 1.001, 2.999, out_b, pad_sec=0.5, settings=settings)
            assert calls["count"] == 1

        cache_dir = tmp_path / "raw" / "section_cache"
        assert cache_dir.is_dir() and any(cache_dir.glob("*.mp4"))
        assert out_a.is_file() and out_b.is_file()

    def test_fuse_timeline_signals_and_explicit_vision_modes_and_rpm_backoff(
        self, tmp_path: Path
    ) -> None:
        from src.contracts import HeatmapPeak, VocalPeak
        from src.multimodal_vision import (
            GeminiRPMLimiter,
            MotionSample,
            fuse_timeline_signals,
            summarize_window_signals,
        )
        from src.vision_probe import DetectedFace, FrameObservation

        # 1. Config RPM defaults.
        assert MultimodalConfig().vision_model == "gemini-3.5-flash-lite"
        assert MultimodalConfig().effective_rpm_limit() == 12
        assert MultimodalConfig(vision_model="gemini-3.8-flash").effective_rpm_limit() == 4
        assert MultimodalConfig(vision_model="gemini-custom").effective_rpm_limit() == 10

        # 2. Multi-signal fusion onto 0.5s buckets.
        timeline = fuse_timeline_signals(
            0.0,
            10.0,
            motion_samples=[MotionSample(timestamp_sec=4.2, motion_energy=0.18)],
            shot_cuts=[4.0, 4.3],
            vocal_peaks=[VocalPeak(start=4.0, end=4.8, energy=0.95)],
            heatmap_peaks=[HeatmapPeak(start=3.5, end=5.0, intensity=0.88)],
            face_observations=[
                FrameObservation(
                    frame_index=0,
                    timestamp=4.0,
                    faces=[
                        DetectedFace(
                            x_min=0.2, y_min=0.2, width=0.2, height=0.2,
                            center_x=0.3, center_y=0.3, area=0.04, jaw_open=0.05,
                        )
                    ],
                ),
                FrameObservation(
                    frame_index=1,
                    timestamp=4.4,
                    faces=[
                        DetectedFace(
                            x_min=0.2, y_min=0.2, width=0.2, height=0.2,
                            center_x=0.3, center_y=0.3, area=0.04, jaw_open=0.85,
                        )
                    ],
                ),
            ],
        )
        assert timeline.num_buckets == 20
        assert set(timeline.active_signals) == {
            "motion_burst", "shot_density", "vocal_peak", "heatmap", "face_expression"
        }
        sigs, evidence = summarize_window_signals(timeline, 3.0, 6.0)
        assert "motion_burst" in sigs and "vocal_peak" in sigs
        assert "@" in evidence

        # 3. RPM limiter pacing.
        clock = [0.0]
        sleeps: list[float] = []

        def _now() -> float:
            return clock[0]

        def _sleep(sec: float) -> None:
            sleeps.append(sec)
            clock[0] += sec

        limiter = GeminiRPMLimiter(12, time_fn=_now, sleep_fn=_sleep)
        assert limiter.acquire() == 0.0
        assert limiter.acquire() == pytest.approx(5.0)
        assert sleeps == [pytest.approx(5.0)]

        # 4. Explicit vision_curation_mode: offline_motion ignores GEMINI_API_KEY.
        mp4 = _generate_multishot_voiceless_mp4(
            tmp_path / "modes.mp4", static_sec=3.0, action_sec=3.0
        )
        settings_with_key = AppSettings(_env_file=None, gemini_api_key="AIzaShouldNotBeUsed")
        cands_off, mode_off = curate_visual_shorts(
            mp4, 6.0, settings=settings_with_key, vision_curation_mode="offline_motion"
        )
        assert mode_off == "visual_motion"
        assert cands_off and all(c.resolved_curation_mode == "offline_motion" for c in cands_off)

        # 5. Explicit gemini_vision fails loudly when key missing.
        settings_no_key = AppSettings(_env_file=None, gemini_api_key="")
        with pytest.raises(MultimodalVisionError, match="GEMINI_API_KEY is required"):
            curate_visual_shorts(
                mp4, 6.0, settings=settings_no_key, vision_curation_mode="gemini_vision"
            )

        # 6. Retry-After bounded backoff on HTTP 429 then loud failure (zero silent fallback).
        monkey_sleeps: list[float] = []
        attempts = {"n": 0}

        def _always_429(*args: Any, **kwargs: Any) -> Any:
            attempts["n"] += 1
            return SimpleNamespace(
                status_code=429,
                headers={"Retry-After": "1"},
                text="rate limited",
                raise_for_status=lambda: (_ for _ in ()).throw(
                    httpx.HTTPStatusError(
                        "429",
                        request=httpx.Request("POST", "https://example.com"),
                        response=httpx.Response(429, text="rate limited"),
                    )
                ),
            )

        with (
            patch("src.multimodal_vision.httpx.post", side_effect=_always_429),
            patch("src.multimodal_vision.time.sleep", side_effect=monkey_sleeps.append),
            pytest.raises(MultimodalVisionError, match="HTTP 429"),
        ):
            curate_visual_shorts(
                mp4,
                6.0,
                settings=AppSettings(
                    _env_file=None,
                    gemini_api_key="AIzaKey",
                    multimodal=MultimodalConfig(max_requests_per_video=1),
                ),
                vision_curation_mode="gemini_vision",
                rpm_limiter=GeminiRPMLimiter(12, time_fn=lambda: 0.0, sleep_fn=lambda _: None),
            )
        assert attempts["n"] == 3  # 1 initial + 2 bounded retries
        assert monkey_sleeps == [1.0, 1.0]

