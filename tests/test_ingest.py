"""Tests for audio-first ingestion, vocal/heatmap signals, and section download."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.contracts import HeatmapPeak, VocalPeak
from src.ingest import (
    IngestError,
    IngestResult,
    download_clip_section,
    extract_vocal_peaks,
    fetch_audio_and_signals,
    fetch_visual_analysis_proxy,
    parse_heatmap_peaks,
    probe_has_audio_stream,
)


def _ffprobe_json(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _make_synthetic_video(out_path: Path, duration: float = 4.0, title: str = "Test Video") -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=320x240:rate=30",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-ac",
            "2",
            "-c:v",
            "libx264",
            "-g",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-metadata",
            f"title={title}",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return out_path


def _make_dynamic_audio_wav(out_path: Path) -> Path:
    """Create 6s WAV: 0-2s quiet (~-48dB), 2-4s loud (~-6dB), 4-6s silence."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=2,volume=0.03",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=16000:duration=2,volume=5.0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=2",
            "-filter_complex",
            "[0:a][1:a][2:a]concat=n=3:v=0:a=1[out]",
            "-map",
            "[out]",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return out_path


def test_local_video_ingest_transcodes_16k_mono_32k_mp3(tmp_path: Path) -> None:
    video_path = _make_synthetic_video(tmp_path / "sample_talk.mp4", duration=4.0, title="My Talk")
    work_dir = tmp_path / "work"

    result = fetch_audio_and_signals(str(video_path), work_dir)

    assert isinstance(result, IngestResult)
    assert result.source_url == ""
    assert result.source_path == str(video_path.resolve())
    assert result.title == "My Talk"
    assert result.duration_sec == pytest.approx(4.0, abs=0.3)
    assert result.heatmap_peaks == []
    assert result.audio_path.is_file()
    assert result.audio_path.parent == work_dir

    # Result is immutable and round-trips through JSON cleanly.
    with pytest.raises(ValidationError):
        result.title = "changed"  # type: ignore[misc]
    assert IngestResult.model_validate_json(result.model_dump_json()) == result

    probe = _ffprobe_json(result.audio_path)
    streams = probe["streams"]
    assert len(streams) == 1
    audio_stream = streams[0]
    assert audio_stream["codec_name"] == "mp3"
    assert int(audio_stream["sample_rate"]) == 16000
    assert int(audio_stream["channels"]) == 1
    bit_rate = int(audio_stream.get("bit_rate") or probe["format"]["bit_rate"])
    assert 24000 <= bit_rate <= 40000


def test_local_ingest_inside_same_work_dir_does_not_overwrite_source(tmp_path: Path) -> None:
    audio_src = tmp_path / "voice_16k.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=500:sample_rate=16000:duration=2",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            "32k",
            str(audio_src),
        ],
        capture_output=True,
        check=True,
    )
    result = fetch_audio_and_signals(str(audio_src), tmp_path)
    assert result.audio_path.is_file()
    assert result.audio_path.resolve() != audio_src.resolve()


def test_vocal_peaks_detect_loud_segment_over_quiet_and_silence(tmp_path: Path) -> None:
    wav_path = _make_dynamic_audio_wav(tmp_path / "dynamic.wav")
    result = fetch_audio_and_signals(str(wav_path), tmp_path / "work")

    assert len(result.vocal_peaks) >= 1
    assert all(isinstance(peak, VocalPeak) for peak in result.vocal_peaks)
    for peak in result.vocal_peaks:
        assert 0.0 <= peak.start <= peak.end <= result.duration_sec
        assert 0.0 <= peak.energy <= 1.0
        assert peak.rms_db is not None

    loudest = max(result.vocal_peaks, key=lambda p: p.energy)
    assert loudest.energy == pytest.approx(1.0)
    assert loudest.rms_db is not None and loudest.rms_db > -15.0
    # Loud tone is at [2.0, 4.0]; peak must overlap that source-clip window.
    assert loudest.start >= 1.5
    assert loudest.end <= 4.5


def test_vocal_peaks_silent_audio_returns_empty(tmp_path: Path) -> None:
    silent_wav = tmp_path / "silent.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=2",
            str(silent_wav),
        ],
        capture_output=True,
        check=True,
    )
    assert extract_vocal_peaks(silent_wav) == []


def test_local_download_clip_section_stream_copy_trim(tmp_path: Path) -> None:
    video_path = _make_synthetic_video(tmp_path / "source.mp4", duration=10.0)
    out_clip = tmp_path / "clips" / "section.mp4"

    returned = download_clip_section(
        str(video_path),
        start_sec=4.0,
        end_sec=7.0,
        out_path=out_clip,
        pad_sec=1.0,
    )

    assert returned == out_clip
    assert out_clip.is_file()
    probe = _ffprobe_json(out_clip)
    duration = float(probe["format"]["duration"])
    assert 4.4 <= duration <= 5.6
    codec_types = {s["codec_type"] for s in probe["streams"]}
    assert codec_types == {"video", "audio"}


def test_youtube_ingest_mocked_ytdlp_with_real_ffmpeg_transcode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_wav = _make_dynamic_audio_wav(tmp_path / "fixture_remote.wav")
    sample_bytes = sample_wav.read_bytes()
    recorded_ytdlp_cmds: list[list[str]] = []
    real_run = subprocess.run

    meta_payload = {
        "id": "yt_abc123",
        "title": "Podcast Highlight Ep 1",
        "duration": 6.0,
        "heatmap": [
            {"start_time": 0.0, "end_time": 2.0, "value": 0.15},
            {"start_time": 2.0, "end_time": 4.0, "value": 0.96},
            {"start_time": 4.0, "end_time": 6.0, "value": 0.25},
        ],
    }

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if Path(cmd[0]).stem == "yt-dlp":
            recorded_ytdlp_cmds.append(list(cmd))
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps(meta_payload),
                    stderr="",
                )
            out_idx = cmd.index("-o") + 1
            raw_out = Path(cmd[out_idx].replace("%(ext)s", "wav"))
            raw_out.parent.mkdir(parents=True, exist_ok=True)
            raw_out.write_bytes(sample_bytes)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)

    url = "https://www.youtube.com/watch?v=yt_abc123"
    work_dir = tmp_path / "yt_work"
    result = fetch_audio_and_signals(url, work_dir)

    assert len(recorded_ytdlp_cmds) == 2
    meta_cmd, dl_cmd = recorded_ytdlp_cmds
    assert "--dump-json" in meta_cmd
    assert "--no-download" in meta_cmd
    assert "--no-playlist" in meta_cmd
    assert url in meta_cmd

    assert "--no-playlist" in dl_cmd
    assert dl_cmd[dl_cmd.index("-f") + 1] == "ba[abr<=64]/worstaudio"
    assert url in dl_cmd

    assert result.source_id == "yt_abc123"
    assert result.source_url == url
    assert result.source_path == ""
    assert result.title == "Podcast Highlight Ep 1"
    assert result.duration_sec == 6.0
    assert result.audio_path == work_dir / "yt_abc123.mp3"
    assert result.audio_path.is_file()
    # Temporary raw audio must be cleaned up.
    assert list(work_dir.glob("yt_abc123_raw.*")) == []

    assert result.heatmap_peaks == [
        HeatmapPeak(start=0.0, end=2.0, intensity=0.15),
        HeatmapPeak(start=2.0, end=4.0, intensity=0.96),
        HeatmapPeak(start=4.0, end=6.0, intensity=0.25),
    ]
    assert len(result.vocal_peaks) >= 1
    loudest = max(result.vocal_peaks, key=lambda p: p.energy)
    assert 1.5 <= loudest.start <= 2.5

    probe = _ffprobe_json(result.audio_path)
    assert int(probe["streams"][0]["sample_rate"]) == 16000
    assert int(probe["streams"][0]["channels"]) == 1


@pytest.mark.parametrize("raw_heatmap", [None, []])
def test_youtube_ingest_handles_missing_or_empty_heatmap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_heatmap: Any,
) -> None:
    wav_path = tmp_path / "tone.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1.5",
            str(wav_path),
        ],
        capture_output=True,
        check=True,
    )
    wav_bytes = wav_path.read_bytes()
    real_run = subprocess.run

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if Path(cmd[0]).stem == "yt-dlp":
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "id": "no_heat",
                            "title": "No Heatmap",
                            "duration": 1.5,
                            "heatmap": raw_heatmap,
                        }
                    ),
                    stderr="",
                )
            raw_out = Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "wav"))
            raw_out.write_bytes(wav_bytes)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = fetch_audio_and_signals("https://youtu.be/no_heat", tmp_path / "out")
    assert result.heatmap_peaks == []
    assert result.audio_path.is_file()


def test_parse_heatmap_peaks_clamps_sorts_and_skips_invalid() -> None:
    raw = [
        {"start_time": 12.0, "end_time": 16.0, "value": 1.25},
        {"start_time": -1.0, "end_time": 4.0, "value": -0.2},
        {"start_time": 8.0, "end_time": 5.0, "value": 0.5},  # invalid end < start
        {"start_time": 18.0, "end_time": 22.0, "value": 0.4},  # beyond duration
        {"start_time": 6.0, "end_time": 10.0, "value": None},  # missing value
        "malformed",
    ]
    peaks = parse_heatmap_peaks(raw, duration_sec=15.0)
    assert peaks == [
        HeatmapPeak(start=0.0, end=4.0, intensity=0.0),
        HeatmapPeak(start=12.0, end=15.0, intensity=1.0),
    ]


def test_youtube_download_clip_section_dash_args_and_padding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        recorded_cmds.append(list(cmd))
        out_file = Path(cmd[cmd.index("-o") + 1])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"fake-mp4-data")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    url = "https://www.youtube.com/watch?v=clip123"
    out_path = tmp_path / "sections" / "clip1.mp4"
    returned = download_clip_section(url, start_sec=10.0, end_sec=25.5, out_path=out_path)
    assert returned == out_path
    assert out_path.is_file()

    cmd = recorded_cmds[0]
    assert Path(cmd[0]).stem == "yt-dlp"
    assert "--no-playlist" in cmd
    assert cmd[cmd.index("-f") + 1] == "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]"
    assert cmd[cmd.index("--download-sections") + 1] == "*7.000-28.500"
    assert cmd[cmd.index("--merge-output-format") + 1] == "mp4"
    assert cmd[cmd.index("-o") + 1] == str(out_path)
    assert cmd[-1] == url

    # Padded start clamps at 0.0 when start_sec < pad_sec.
    out_path_2 = tmp_path / "sections" / "clip2.mp4"
    download_clip_section(url, start_sec=1.2, end_sec=4.0, out_path=out_path_2, pad_sec=3.0)
    cmd2 = recorded_cmds[1]
    assert cmd2[cmd2.index("--download-sections") + 1] == "*0.000-7.000"


def test_validation_and_loud_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError):
        fetch_audio_and_signals("   ", tmp_path)

    with pytest.raises(FileNotFoundError):
        fetch_audio_and_signals(str(tmp_path / "missing.mp4"), tmp_path)

    with pytest.raises(FileNotFoundError):
        download_clip_section(str(tmp_path / "missing.mp4"), 0.0, 5.0, tmp_path / "out.mp4")

    with pytest.raises(ValueError):
        download_clip_section("https://youtu.be/x", -0.1, 5.0, tmp_path / "out.mp4")
    with pytest.raises(ValueError):
        download_clip_section("https://youtu.be/x", 5.0, 5.0, tmp_path / "out.mp4")
    with pytest.raises(ValueError):
        download_clip_section("https://youtu.be/x", 1.0, 5.0, tmp_path / "out.mp4", pad_sec=-1.0)
    with pytest.raises(ValueError):
        download_clip_section("https://youtu.be/x", float("nan"), 5.0, tmp_path / "out.mp4")

    # Fail loudly on yt-dlp subprocess error.
    def fail_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        raise subprocess.CalledProcessError(1, cmd, stderr="network error")

    monkeypatch.setattr(subprocess, "run", fail_run)
    with pytest.raises(IngestError, match="network error"):
        fetch_audio_and_signals("https://youtu.be/fail", tmp_path)

    with pytest.raises(IngestError, match="network error"):
        download_clip_section("https://youtu.be/fail", 0.0, 5.0, tmp_path / "out.mp4")

    # Fail loudly when yt-dlp exits 0 without producing output file.
    def empty_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", empty_run)
    with pytest.raises(IngestError, match="Expected non-empty"):
        download_clip_section("https://youtu.be/empty", 0.0, 5.0, tmp_path / "out.mp4")


def test_youtube_missing_duration_probes_mp3_and_respects_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config import AppSettings, IngestConfig

    wav_path = tmp_path / "short.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=0.25,volume=4.0",
            str(wav_path),
        ],
        capture_output=True,
        check=True,
    )
    wav_bytes = wav_path.read_bytes()
    real_run = subprocess.run

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if Path(cmd[0]).stem == "yt-dlp":
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps({"id": "no_dur", "title": "Short Clip", "duration": None}),
                    stderr="",
                )
            raw_out = Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "wav"))
            raw_out.write_bytes(wav_bytes)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    custom_settings = AppSettings(ingest=IngestConfig(audio_bitrate="32k"))
    result = fetch_audio_and_signals(
        "https://www.youtube.com/watch?v=no_dur",
        tmp_path / "work",
        settings=custom_settings,
    )

    assert result.duration_sec > 0.15
    assert len(result.vocal_peaks) == 1
    assert result.vocal_peaks[0].energy == pytest.approx(1.0)
    assert result.vocal_peaks[0].end <= result.duration_sec


def test_local_video_without_audio_stream_synthesizes_silent_mp3(tmp_path: Path) -> None:
    silent_video = tmp_path / "video_only.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=160x120:rate=10",
            "-an",
            "-c:v",
            "libx264",
            str(silent_video),
        ],
        capture_output=True,
        check=True,
    )
    assert probe_has_audio_stream(silent_video) is False

    result = fetch_audio_and_signals(str(silent_video), tmp_path / "work")
    assert result.has_audio is False
    assert result.vocal_peaks == []
    assert result.duration_sec == pytest.approx(3.0, abs=0.3)
    assert result.audio_path.is_file()

    probe = _ffprobe_json(result.audio_path)
    streams = probe["streams"]
    assert len(streams) == 1
    assert streams[0]["codec_name"] == "mp3"
    assert int(streams[0]["sample_rate"]) == 16000
    assert int(streams[0]["channels"]) == 1
    assert float(probe["format"]["duration"]) >= 1.0

    # Trimmed silent video bounds synthesized MP3 to analyzed duration (clamped >= 1.0s).
    trimmed_res = fetch_audio_and_signals(
        str(silent_video),
        tmp_path / "work_trim",
        analyze_start_sec=1.0,
        analyze_end_sec=1.4,
    )
    assert trimmed_res.has_audio is False
    assert trimmed_res.analyzed_duration_sec == pytest.approx(0.4, abs=0.1)
    trim_probe = _ffprobe_json(trimmed_res.audio_path)
    assert float(trim_probe["format"]["duration"]) >= 1.0

    # Corrupted unreadable media still fails loudly with IngestError.
    corrupt_video = tmp_path / "corrupt.mp4"
    corrupt_video.write_bytes(b"not-a-valid-mp4")
    with pytest.raises(IngestError):
        fetch_audio_and_signals(str(corrupt_video), tmp_path / "work_corrupt")


def test_youtube_cookies_file_and_browser_wired_to_all_ytdlp_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config import AppSettings, IngestConfig

    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    wav_path = tmp_path / "tone.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1.0",
            str(wav_path),
        ],
        capture_output=True,
        check=True,
    )
    wav_bytes = wav_path.read_bytes()
    recorded_cmds: list[list[str]] = []
    real_run = subprocess.run

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if Path(cmd[0]).stem == "yt-dlp":
            recorded_cmds.append(list(cmd))
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps(
                        {"id": "cookie_vid", "title": "Cookie Video", "duration": 1.0}
                    ),
                    stderr="",
                )
            raw_out = Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "wav"))
            raw_out.parent.mkdir(parents=True, exist_ok=True)
            raw_out.write_bytes(wav_bytes)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)

    from src.config import PathsConfig

    settings = AppSettings(
        paths=PathsConfig(raw=tmp_path / "raw"),
        ingest=IngestConfig(
            cookies_file=str(cookie_file),
            cookies_from_browser="chrome",
        ),
    )
    url = "https://www.youtube.com/watch?v=cookie_vid"
    fetch_audio_and_signals(url, tmp_path / "work", settings=settings)

    section_out = tmp_path / "sections" / "clip.mp4"
    download_clip_section(
        url,
        start_sec=0.0,
        end_sec=1.0,
        out_path=section_out,
        pad_sec=0.0,
        settings=settings,
    )

    assert len(recorded_cmds) == 3
    for cmd in recorded_cmds:
        assert cmd[-1] == url
        assert cmd[cmd.index("--cookies") + 1] == str(cookie_file)
        assert cmd[cmd.index("--cookies-from-browser") + 1] == "chrome"


def test_ingest_cookie_config_normalization_and_omission_when_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config import AppSettings, IngestConfig, PathsConfig, load_settings

    cfg = IngestConfig(cookies_file="   ", cookies_from_browser="")
    assert cfg.cookies_file is None
    assert cfg.cookies_from_browser is None

    yaml_path = tmp_path / "custom.yaml"
    yaml_path.write_text(
        f"paths:\n  raw: {(tmp_path / 'raw').as_posix()}\n"
        "ingest:\n  cookies_from_browser: firefox\n",
        encoding="utf-8",
    )
    loaded = load_settings(config_path=yaml_path)
    assert loaded.ingest.cookies_file is None
    assert loaded.ingest.cookies_from_browser == "firefox"

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        recorded_cmds.append(list(cmd))
        out_file = Path(cmd[cmd.index("-o") + 1])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"mp4-bytes")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    download_clip_section(
        "https://www.youtube.com/watch?v=nocookie",
        start_sec=1.0,
        end_sec=3.0,
        out_path=tmp_path / "out.mp4",
        settings=AppSettings(paths=PathsConfig(raw=tmp_path / "raw"), ingest=cfg),
    )
    assert len(recorded_cmds) == 1
    assert "--cookies" not in recorded_cmds[0]
    assert "--cookies-from-browser" not in recorded_cmds[0]

    download_clip_section(
        "https://www.youtube.com/watch?v=browseronly",
        start_sec=1.0,
        end_sec=3.0,
        out_path=tmp_path / "out2.mp4",
        settings=loaded,
    )
    assert len(recorded_cmds) == 2
    assert "--cookies" not in recorded_cmds[1]
    assert recorded_cmds[1][recorded_cmds[1].index("--cookies-from-browser") + 1] == "firefox"


def test_local_timeframe_trimmer_extracts_slice_and_offsets_vocal_peaks(tmp_path: Path) -> None:
    # 6s WAV: 0-2s quiet, 2-4s loud, 4-6s silence.
    wav_path = _make_dynamic_audio_wav(tmp_path / "dynamic_trim.wav")
    work_dir = tmp_path / "trim_work"

    result = fetch_audio_and_signals(
        str(wav_path),
        work_dir,
        analyze_start_sec=1.5,
        analyze_end_sec=4.5,
    )

    assert result.duration_sec == pytest.approx(6.0, abs=0.1)
    assert result.analysis_start_sec == pytest.approx(1.5)
    assert result.analysis_end_sec == pytest.approx(4.5)
    assert result.analyzed_duration_sec == pytest.approx(3.0, abs=0.1)

    probe = _ffprobe_json(result.audio_path)
    extracted_dur = float(probe["format"]["duration"])
    assert 2.7 <= extracted_dur <= 3.3

    assert len(result.vocal_peaks) >= 1
    loudest = max(result.vocal_peaks, key=lambda p: p.energy)
    assert 1.8 <= loudest.start <= 2.4
    assert 3.6 <= loudest.end <= 4.3
    for peak in result.vocal_peaks:
        assert 1.5 <= peak.start <= peak.end <= 4.5


def test_youtube_timeframe_trimmer_uses_download_sections_and_preserves_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_wav = _make_dynamic_audio_wav(tmp_path / "yt_trimmed.wav")
    # Slice [2.0, 4.5] to mimic yt-dlp --download-sections *2.000-4.500
    trimmed_wav = tmp_path / "yt_trimmed_slice.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            "2.0",
            "-to",
            "4.5",
            "-i",
            str(sample_wav),
            str(trimmed_wav),
        ],
        capture_output=True,
        check=True,
    )
    trimmed_bytes = trimmed_wav.read_bytes()
    recorded_ytdlp_cmds: list[list[str]] = []
    real_run = subprocess.run

    meta_payload = {
        "id": "yt_trim_1",
        "title": "Long Podcast",
        "duration": 6.0,
        "heatmap": [
            {"start_time": 0.0, "end_time": 1.5, "value": 0.90},
            {"start_time": 2.2, "end_time": 3.8, "value": 0.96},
            {"start_time": 4.2, "end_time": 5.5, "value": 0.70},
        ],
    }

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if Path(cmd[0]).stem == "yt-dlp":
            recorded_ytdlp_cmds.append(list(cmd))
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps(meta_payload),
                    stderr="",
                )
            raw_out = Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "wav"))
            raw_out.parent.mkdir(parents=True, exist_ok=True)
            raw_out.write_bytes(trimmed_bytes)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = fetch_audio_and_signals(
        "https://www.youtube.com/watch?v=yt_trim_1",
        tmp_path / "yt_trim_work",
        analyze_start_sec=2.0,
        analyze_end_sec=4.5,
    )

    assert len(recorded_ytdlp_cmds) == 2
    dl_cmd = recorded_ytdlp_cmds[1]
    assert "--download-sections" in dl_cmd
    assert dl_cmd[dl_cmd.index("--download-sections") + 1] == "*2.000-4.500"

    assert result.duration_sec == 6.0
    assert result.analysis_start_sec == 2.0
    assert result.analysis_end_sec == 4.5
    assert result.analyzed_duration_sec == 2.5

    # Heatmap outside [2.0, 4.5] excluded; overlapping retained in original source time
    assert result.heatmap_peaks == [
        HeatmapPeak(start=2.2, end=3.8, intensity=0.96),
        HeatmapPeak(start=4.2, end=5.5, intensity=0.70),
    ]
    assert len(result.vocal_peaks) >= 1
    assert all(2.0 <= p.start <= p.end <= 4.5 for p in result.vocal_peaks)


def test_timeframe_trimmer_validation_errors(tmp_path: Path) -> None:
    vid = _make_synthetic_video(tmp_path / "short.mp4", duration=4.0)

    with pytest.raises(ValueError, match="analyze_start_sec"):
        fetch_audio_and_signals(str(vid), tmp_path / "w1", analyze_start_sec=-0.5)
    with pytest.raises(ValueError, match="analyze_end_sec"):
        fetch_audio_and_signals(str(vid), tmp_path / "w2", analyze_end_sec=0.0)
    with pytest.raises(ValueError, match="analyze_end_sec"):
        fetch_audio_and_signals(
            str(vid), tmp_path / "w3", analyze_start_sec=3.0, analyze_end_sec=3.0
        )
    with pytest.raises(ValueError, match="analyze_end_sec"):
        fetch_audio_and_signals(
            str(vid), tmp_path / "w4", analyze_start_sec=3.5, analyze_end_sec=2.0
        )
    with pytest.raises(ValueError, match="duration_sec"):
        fetch_audio_and_signals(str(vid), tmp_path / "w5", analyze_start_sec=10.0)
    with pytest.raises(ValueError):
        fetch_audio_and_signals(
            str(vid), tmp_path / "w6", analyze_start_sec=True  # type: ignore[arg-type]
        )


def test_probe_has_audio_stream_and_remote_voiceless_ingest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(FileNotFoundError):
        probe_has_audio_stream(tmp_path / "missing.mp4")

    voiced_video = _make_synthetic_video(tmp_path / "voiced.mp4", duration=1.5)
    assert probe_has_audio_stream(voiced_video) is True

    real_run = subprocess.run

    # 1. Remote metadata explicitly reporting acodec="none" across formats skips audio download.
    recorded_cmds_1: list[list[str]] = []

    def fake_run_meta_no_audio(
        cmd: list[str], *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
        if Path(cmd[0]).stem == "yt-dlp":
            recorded_cmds_1.append(list(cmd))
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "id": "silent_yt",
                            "title": "Silent Screen Demo",
                            "duration": 2.5,
                            "formats": [
                                {"format_id": "137", "vcodec": "avc1", "acodec": "none"},
                            ],
                        }
                    ),
                    stderr="",
                )
            raise AssertionError(
                "Should not invoke yt-dlp audio download when formats have no audio"
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run_meta_no_audio)
    res_meta = fetch_audio_and_signals(
        "https://youtube.com/watch?v=silent_yt", tmp_path / "yt_silent"
    )
    assert len(recorded_cmds_1) == 1
    assert res_meta.has_audio is False
    assert res_meta.vocal_peaks == []
    assert res_meta.duration_sec == 2.5
    assert res_meta.audio_path.is_file()
    probe = _ffprobe_json(res_meta.audio_path)
    assert probe["streams"][0]["codec_name"] == "mp3"
    assert int(probe["streams"][0]["sample_rate"]) == 16000
    assert int(probe["streams"][0]["channels"]) == 1

    # 2. Remote yt-dlp reporting no audio-only format falls back gracefully to silent MP3.
    def fake_run_no_audio_fmt(
        cmd: list[str], *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
        if Path(cmd[0]).stem == "yt-dlp":
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=json.dumps({"id": "no_fmt", "title": "Muted Reel", "duration": 2.0}),
                    stderr="",
                )
            raise subprocess.CalledProcessError(
                1, cmd, stderr="ERROR: [generic] Requested format is not available."
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run_no_audio_fmt)
    res_fmt = fetch_audio_and_signals("https://example.com/muted.mp4", tmp_path / "yt_no_fmt")
    assert res_fmt.has_audio is False
    assert res_fmt.vocal_peaks == []
    assert res_fmt.audio_path.is_file()


def test_fetch_visual_analysis_proxy_local_and_remote_low_res(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_vid = _make_synthetic_video(tmp_path / "local_silent.mp4", duration=2.0)

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("yt-dlp must not be called for local visual proxy")

    monkeypatch.setattr(subprocess, "run", fail_if_called)
    proxy_local = fetch_visual_analysis_proxy(str(local_vid), tmp_path / "work")
    assert proxy_local == local_vid.resolve()

    recorded_cmds: list[list[str]] = []

    def fake_ytdlp_proxy(
        cmd: list[str], *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
        recorded_cmds.append(list(cmd))
        out_tmpl = cmd[cmd.index("-o") + 1]
        out_file = Path(out_tmpl.replace("%(ext)s", "mp4"))
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"low-res-360p-bytes")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ytdlp_proxy)
    url = "https://www.youtube.com/watch?v=visual360"
    proxy_remote = fetch_visual_analysis_proxy(
        url,
        tmp_path / "proxy_work",
        start_sec=12.0,
        end_sec=45.0,
    )
    assert proxy_remote.is_file()
    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert Path(cmd[0]).stem == "yt-dlp"
    assert "--no-playlist" in cmd
    fmt = cmd[cmd.index("-f") + 1]
    assert fmt == "worstvideo[height<=360]/bestvideo[height<=360]/worst[height<=360]"
    assert "1080" not in fmt
    assert cmd[cmd.index("--download-sections") + 1] == "*12.000-45.000"
    assert cmd[-1] == url

    with pytest.raises(ValueError):
        fetch_visual_analysis_proxy(url, tmp_path / "proxy_work", start_sec=20.0, end_sec=10.0)




