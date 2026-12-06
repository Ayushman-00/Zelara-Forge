"""Phase 1 independent verification tests — REAL FFmpeg execution required.

These tests exercise the actual FFmpeg binary on synthetically generated
audio/video to verify:
  1. Audio-first 16kHz mono 32kbps MP3 conversion via fetch_audio_and_signals.
  2. Vocal RMS peak detection on a quiet-vs-loud synthetic signal.
  3. Local-file stream-copy section trim via download_clip_section.
  4. Real FFmpeg silencedetect + multi-chunk MP3 splitting at silence midpoints
     + exact source-clip timestamp offset continuity across chunks via
     transcribe_audio (with mocked Groq client).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.contracts import Transcript

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def _generate_sine_wav(path: Path, freq: float, duration: float, sr: int = 16000) -> None:
    """Generate a mono WAV tone via FFmpeg."""
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i",
            f"sine=frequency={freq}:duration={duration}:sample_rate={sr}",
            "-ac", "1", str(path),
        ],
        check=True, capture_output=True, text=True,
    )


def _generate_quiet_loud_silence_wav(path: Path, *, sr: int = 16000) -> None:
    """Generate 6s mono WAV: 0-2s quiet (vol=0.02), 2-4s loud (vol=1.0), 4-6s silence."""
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error",
            "-f", "lavfi", "-i",
            f"sine=frequency=440:duration=2:sample_rate={sr},volume=0.02",
            "-f", "lavfi", "-i",
            f"sine=frequency=660:duration=2:sample_rate={sr},volume=1.0",
            "-f", "lavfi", "-i",
            f"anullsrc=channel_layout=mono:sample_rate={sr}:duration=2",
            "-filter_complex",
            "[0:a][1:a][2:a]concat=n=3:v=0:a=1[out]",
            "-map", "[out]", "-ac", "1", str(path),
        ],
        check=True, capture_output=True, text=True,
    )


def _generate_multi_segment_audio(path: Path, *, sr: int = 16000) -> float:
    """Generate tone-silence-tone-silence-tone WAV (12.0s total).

    Layout: 3s tone (0-3) | 1.5s silence (3-4.5) | 3s tone (4.5-7.5)
            | 1.5s silence (7.5-9.0) | 3s tone (9.0-12.0)
    """
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error",
            "-f", "lavfi", "-i",
            f"sine=frequency=440:duration=3:sample_rate={sr}",
            "-f", "lavfi", "-i",
            f"anullsrc=channel_layout=mono:sample_rate={sr}",
            "-f", "lavfi", "-i",
            f"sine=frequency=880:duration=3:sample_rate={sr}",
            "-f", "lavfi", "-i",
            f"anullsrc=channel_layout=mono:sample_rate={sr}",
            "-f", "lavfi", "-i",
            f"sine=frequency=660:duration=3:sample_rate={sr}",
            "-filter_complex",
            (
                "[1:a]atrim=0:1.5[s1];"
                "[3:a]atrim=0:1.5[s2];"
                "[0:a][s1][2:a][s2][4:a]concat=n=5:v=0:a=1[out]"
            ),
            "-map", "[out]", "-ac", "1", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    return 12.0


def _generate_test_video(path: Path, duration: float = 5.0) -> None:
    """Generate a small test video with keyframes every 0.5s and AAC audio via FFmpeg."""
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error",
            "-f", "lavfi", "-i",
            f"testsrc=duration={duration}:size=320x240:rate=15",
            "-f", "lavfi", "-i",
            f"sine=frequency=440:duration={duration}:sample_rate=16000",
            "-c:v", "libx264", "-g", "8", "-preset", "ultrafast", "-crf", "30",
            "-c:a", "aac", "-b:a", "64k",
            "-shortest", str(path),
        ],
        check=True, capture_output=True, text=True,
    )


def _ffprobe_audio_info(path: Path) -> dict:
    """Return audio stream info via ffprobe."""
    result = subprocess.run(
        [
            FFPROBE, "-v", "quiet", "-print_format", "json",
            "-show_streams", "-select_streams", "a:0", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    assert len(streams) == 1, f"Expected 1 audio stream, got {len(streams)}"
    return streams[0]


def _ffprobe_duration(path: Path) -> float:
    """Return container duration in seconds."""
    result = subprocess.run(
        [
            FFPROBE, "-v", "quiet", "-print_format", "json",
            "-show_format", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def _transcode_16k_mp3(wav_path: Path, mp3_path: Path) -> None:
    """Encode WAV to 16kHz mono 32kbps MP3 with real FFmpeg."""
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error", "-i", str(wav_path),
            "-ar", "16000", "-ac", "1", "-b:a", "32k",
            str(mp3_path),
        ],
        check=True, capture_output=True, text=True,
    )


# ===========================================================================
# TEST 1: Real FFmpeg 16kHz mono 32kbps MP3 conversion + quiet-vs-loud RMS
# ===========================================================================


class TestAudioFirstIngestion:
    """Verify fetch_audio_and_signals produces 16kHz mono ~32k MP3 + vocal peaks."""

    def test_mp3_conversion_specs(self, tmp_path: Path) -> None:
        """Synthetic video -> fetch_audio_and_signals -> ffprobe verifies MP3 spec."""
        from src.ingest import fetch_audio_and_signals

        video_path = tmp_path / "source.mp4"
        _generate_test_video(video_path, duration=4.0)

        result = fetch_audio_and_signals(str(video_path), work_dir=tmp_path)
        audio_path = Path(result.audio_path)

        assert audio_path.exists(), "MP3 output file missing"
        info = _ffprobe_audio_info(audio_path)

        assert info["codec_name"] == "mp3", f"Expected mp3, got {info['codec_name']}"
        sr = int(info.get("sample_rate", 0))
        assert sr == 16000, f"Expected 16000 Hz, got {sr}"
        channels = int(info.get("channels", 0))
        assert channels == 1, f"Expected 1 channel, got {channels}"
        bitrate = int(info.get("bit_rate", 0))
        assert 24000 <= bitrate <= 40000, f"Expected ~32kbps, got {bitrate}"

    def test_vocal_rms_peak_detection_quiet_vs_loud(self, tmp_path: Path) -> None:
        """Loud section (2-4s) should be detected as peak while quiet (0-2s) & silence are not."""
        from src.ingest import fetch_audio_and_signals

        wav_path = tmp_path / "quiet_loud_silence.wav"
        _generate_quiet_loud_silence_wav(wav_path)

        mp4_path = tmp_path / "quiet_loud_silence.mp4"
        subprocess.run(
            [
                FFMPEG, "-y", "-v", "error", "-i", str(wav_path),
                "-f", "lavfi", "-i", "color=c=black:s=160x120:r=10:d=6",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
                "-c:a", "aac", "-shortest", str(mp4_path),
            ],
            check=True, capture_output=True, text=True,
        )

        result = fetch_audio_and_signals(str(mp4_path), work_dir=tmp_path)
        vocal_peaks = result.vocal_peaks

        assert len(vocal_peaks) >= 1, "Expected vocal peak in loud signal"
        loudest = max(vocal_peaks, key=lambda p: p.energy)
        assert loudest.energy == pytest.approx(1.0)
        # Loud tone spans [2.0, 4.0]; peak must fall inside that window, not [0.0, 2.0].
        assert 1.5 <= loudest.start <= 2.5
        assert 3.5 <= loudest.end <= 4.5
        for peak in vocal_peaks:
            assert peak.start >= 1.5, f"Quiet region falsely flagged as peak: {peak}"
            assert peak.end >= peak.start


# ===========================================================================
# TEST 2: Real FFmpeg local-file stream-copy section trim
# ===========================================================================


class TestClipSectionDownload:
    """Verify download_clip_section stream-copy trim on local files."""

    def test_local_trim_duration(self, tmp_path: Path) -> None:
        """Stream-copy trim should produce output within +/-0.5s of requested duration."""
        from src.ingest import download_clip_section

        source = tmp_path / "source.mp4"
        _generate_test_video(source, duration=12.0)

        output = tmp_path / "trimmed.mp4"
        download_clip_section(
            url=str(source),
            start_sec=3.0,
            end_sec=8.0,
            out_path=output,
            pad_sec=0.0,
        )

        assert output.exists(), "Trimmed output file missing"
        actual_dur = _ffprobe_duration(output)
        expected_dur = 5.0
        assert abs(actual_dur - expected_dur) < 0.5, (
            f"Expected ~{expected_dur}s, got {actual_dur:.2f}s"
        )


# ===========================================================================
# TEST 3: Real FFmpeg silencedetect + multi-chunk MP3 splitting
#          + transcript offset continuity (with mocked Groq)
# ===========================================================================


class TestSilenceChunkingAndTranscription:
    """Multi-chunk MP3 splitting at silence boundaries and timestamp merging."""

    def test_silence_detection(self, tmp_path: Path) -> None:
        """FFmpeg silencedetect should find the two silence gaps in our test audio."""
        from src.transcribe import SilenceSpan, detect_silences

        wav_path = tmp_path / "multi.wav"
        _generate_multi_segment_audio(wav_path)
        mp3_path = tmp_path / "multi.mp3"
        _transcode_16k_mp3(wav_path, mp3_path)

        silences = detect_silences(mp3_path)
        assert len(silences) == 2, f"Expected 2 silences, got {len(silences)}: {silences}"
        assert all(isinstance(s, SilenceSpan) for s in silences)
        assert silences[0].midpoint == pytest.approx(3.75, abs=0.15)
        assert silences[1].midpoint == pytest.approx(8.25, abs=0.15)

    def test_chunk_splitting_at_silence_boundaries(self, tmp_path: Path) -> None:
        """With a tight byte budget, splits must occur near silence midpoints under budget."""
        from src.transcribe import (
            AudioChunk,
            detect_silences,
            plan_silence_chunks,
            probe_audio_info,
            split_audio_chunks,
        )

        wav_path = tmp_path / "multi.wav"
        _generate_multi_segment_audio(wav_path)
        mp3_path = tmp_path / "multi.mp3"
        _transcode_16k_mp3(wav_path, mp3_path)

        duration_sec, file_size, _ = probe_audio_info(mp3_path)
        silences = detect_silences(mp3_path)
        assert len(silences) == 2

        # 12s at 32kbps is ~48KB; 20KB budget forces 3 chunks split at 3.75s and 8.25s.
        max_bytes = int(file_size * 0.45)
        target_chunk = int(file_size * 0.40)

        boundaries = plan_silence_chunks(
            total_duration_sec=duration_sec,
            total_size_bytes=file_size,
            silences=silences,
            target_chunk_bytes=target_chunk,
            max_file_bytes=max_bytes,
        )
        assert len(boundaries) == 3, f"Expected 3 chunks, got {len(boundaries)}: {boundaries}"
        assert boundaries[0][1] == pytest.approx(silences[0].midpoint, abs=0.1)
        assert boundaries[1][1] == pytest.approx(silences[1].midpoint, abs=0.1)

        chunks = split_audio_chunks(
            mp3_path,
            boundaries,
            tmp_path / "chunks",
            max_file_bytes=max_bytes,
            silences=silences,
        )
        assert len(chunks) == 3, f"Expected 3 chunk files, got {len(chunks)}"
        assert all(isinstance(c, AudioChunk) for c in chunks)

        for chunk in chunks:
            assert chunk.path.exists()
            assert chunk.size_bytes <= max_bytes
            assert chunk.path.stat().st_size == chunk.size_bytes

        # Offsets should advance continuously across chunks near silence midpoints.
        assert chunks[0].offset_sec == 0.0
        assert chunks[1].offset_sec == pytest.approx(silences[0].midpoint, abs=0.15)
        assert chunks[2].offset_sec == pytest.approx(silences[1].midpoint, abs=0.15)

    def test_transcribe_audio_offset_continuity(self, tmp_path: Path) -> None:
        """Mocked Groq: merged WordToken/TranscriptSegment timestamps must preserve
        exact source-clip offset continuity across silence-split chunks.
        """
        from src.transcribe import detect_silences, probe_audio_info, transcribe_audio

        wav_path = tmp_path / "multi.wav"
        _generate_multi_segment_audio(wav_path)
        mp3_path = tmp_path / "multi.mp3"
        _transcode_16k_mp3(wav_path, mp3_path)

        _, file_size, _ = probe_audio_info(mp3_path)
        silences = detect_silences(mp3_path)
        max_bytes = int(file_size * 0.45)
        target_chunk = int(file_size * 0.40)

        call_index = 0

        def mock_transcribe_create(**kwargs):
            nonlocal call_index
            idx = call_index
            call_index += 1
            assert kwargs["model"] == "whisper-large-v3-turbo"
            assert kwargs["response_format"] == "verbose_json"
            assert kwargs["timestamp_granularities"] == ["word", "segment"]
            mock_resp = MagicMock()
            mock_resp.words = [
                MagicMock(word=f"word{idx}_0", start=0.5, end=0.8),
                MagicMock(word=f"word{idx}_1", start=1.5, end=1.8),
            ]
            mock_resp.segments = [
                MagicMock(id=0, start=0.5, end=1.8, text=f"chunk {idx}", words=[]),
            ]
            mock_resp.text = f"chunk {idx}"
            mock_resp.language = "en"
            mock_resp.duration = 3.0
            return mock_resp

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = mock_transcribe_create

        with patch("src.transcribe.groq.Groq", return_value=mock_client):
            transcript = transcribe_audio(
                mp3_path,
                api_key="test-key-123",
                max_file_bytes=max_bytes,
                target_chunk_bytes=target_chunk,
            )

        assert call_index == 3
        assert isinstance(transcript, Transcript)
        assert len(transcript.words) == 6
        assert len(transcript.segments) == 3

        # Monotonic order across all words and segments.
        for i in range(1, len(transcript.words)):
            assert transcript.words[i].start >= transcript.words[i - 1].start
        for i in range(1, len(transcript.segments)):
            assert transcript.segments[i].start >= transcript.segments[i - 1].start

        # Verify exact source-clip offsets relative to silence midpoints (3.75s, 8.25s).
        expected_chunk1_start = silences[0].midpoint + 0.5
        expected_chunk2_start = silences[1].midpoint + 0.5
        assert transcript.words[2].start == pytest.approx(expected_chunk1_start, abs=0.15)
        assert transcript.words[4].start == pytest.approx(expected_chunk2_start, abs=0.15)
        assert transcript.segments[1].start == pytest.approx(expected_chunk1_start, abs=0.15)
        assert transcript.segments[2].start == pytest.approx(expected_chunk2_start, abs=0.15)

    def test_single_chunk_groq_kwargs_and_loud_failures(self, tmp_path: Path) -> None:
        """Single-chunk transcription uses exact Groq kwargs and fails loudly on errors."""
        from src.transcribe import transcribe_audio

        wav_path = tmp_path / "small.wav"
        _generate_sine_wav(wav_path, freq=440, duration=2.0)
        mp3_path = tmp_path / "small.mp3"
        _transcode_16k_mp3(wav_path, mp3_path)

        mock_resp = MagicMock()
        mock_resp.words = [
            MagicMock(word="hello", start=0.2, end=0.5),
            MagicMock(word="world", start=0.6, end=0.9),
        ]
        mock_resp.segments = [
            MagicMock(id=0, start=0.2, end=0.9, text="hello world", words=[]),
        ]
        mock_resp.text = "hello world"
        mock_resp.language = "en"
        mock_resp.duration = 2.0

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = mock_resp

        with patch("src.transcribe.groq.Groq", return_value=mock_client):
            transcript = transcribe_audio(mp3_path, api_key="test-key")

        call_kwargs = mock_client.audio.transcriptions.create.call_args.kwargs
        assert call_kwargs["model"] == "whisper-large-v3-turbo"
        assert call_kwargs["response_format"] == "verbose_json"
        assert call_kwargs["timestamp_granularities"] == ["word", "segment"]
        assert isinstance(transcript, Transcript)
        assert transcript.text == "hello world"
        assert len(transcript.words) == 2

        # Loud failure on Groq error (no fallback).
        failing_client = MagicMock()
        failing_client.audio.transcriptions.create.side_effect = RuntimeError("Groq 503")
        with patch("src.transcribe.groq.Groq", return_value=failing_client):
            with pytest.raises(RuntimeError, match="Groq 503"):
                transcribe_audio(mp3_path, api_key="test-key")

    def test_missing_api_key_and_missing_file_raise(self, tmp_path: Path) -> None:
        """Empty api_key raises ValueError; missing audio file raises FileNotFoundError."""
        from src.transcribe import transcribe_audio

        wav_path = tmp_path / "tiny.wav"
        _generate_sine_wav(wav_path, freq=440, duration=1.0)
        mp3_path = tmp_path / "tiny.mp3"
        _transcode_16k_mp3(wav_path, mp3_path)

        with pytest.raises(ValueError):
            transcribe_audio(mp3_path, api_key="")

        with pytest.raises(FileNotFoundError):
            transcribe_audio(tmp_path / "nonexistent.mp3", api_key="test-key")
