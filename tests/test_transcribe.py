"""Unit and real-FFmpeg tests for Groq audio transcription and silence chunking."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import groq
import pytest
from pydantic import ValidationError

from src.config import AppSettings, TranscriptionConfig
from src.contracts import Transcript
from src.transcribe import (
    SUPPORTED_IMPORTED_AUDIO_EXTENSIONS,
    AudioChunk,
    SilenceSpan,
    build_whisper_prompt,
    detect_silences,
    merge_chunk_transcripts,
    plan_silence_chunks,
    probe_audio_info,
    split_audio_chunks,
    transcribe_audio,
    transcribe_imported_audio,
)


def _generate_mp3_with_silences(target_path: Path) -> Path:
    """Create an 11s 16kHz mono 32kbps MP3 with tones at 0-3s, 4-7s, 8-11s."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=3",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=550:sample_rate=16000:duration=3",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=16000:duration=3",
        "-filter_complex",
        "[0:a][1:a][2:a][3:a][4:a]concat=n=5:v=0:a=1",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "32k",
        str(target_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return target_path


def _generate_continuous_mp3(target_path: Path, duration_sec: float = 10.0) -> Path:
    """Create a continuous 16kHz mono 32kbps MP3 with zero silences."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=16000:duration={duration_sec:g}",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "32k",
        str(target_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return target_path


class _RecordingGroqClient:
    """Minimal Groq SDK stub capturing calls to ``audio.transcriptions.create``."""

    def __init__(self, responses: list[Any] | Exception) -> None:
        self._responses = responses
        self.calls: list[dict[str, Any]] = []
        self.uploaded_sizes: list[int] = []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        file_obj = kwargs["file"]
        payload = file_obj.read()
        self.uploaded_sizes.append(len(payload))
        self.calls.append(kwargs)
        if isinstance(self._responses, Exception):
            raise self._responses
        idx = len(self.calls) - 1
        return self._responses[idx]


def test_single_chunk_transcription_exact_groq_kwargs_and_frozen_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_file = tmp_path / "clip.mp3"
    audio_file.write_bytes(b"ID3-synthetic-single-chunk-mp3")

    fake_response = SimpleNamespace(
        text="Hello world from Groq",
        language="en",
        duration=2.4,
        segments=[{"id": 0, "start": 0.1, "end": 2.3, "text": "Hello world from Groq"}],
        words=[
            {"word": " Hello", "start": 0.1, "end": 0.6, "probability": 0.99},
            {"word": "world", "start": 0.65, "end": 1.1, "probability": 0.95},
            {"word": "from", "start": 1.15, "end": 1.5},
            {"word": "Groq", "start": 1.55, "end": 2.25},
        ],
    )
    fake_client = _RecordingGroqClient([fake_response])
    captured_keys: list[str] = []

    def _fake_groq_factory(*, api_key: str) -> _RecordingGroqClient:
        captured_keys.append(api_key)
        return fake_client

    monkeypatch.setattr(groq, "Groq", _fake_groq_factory)

    transcript = transcribe_audio(audio_file, "gsk_test_123")

    assert captured_keys == ["gsk_test_123"]
    assert len(fake_client.calls) == 1
    call_kwargs = fake_client.calls[0]
    assert call_kwargs["model"] == "whisper-large-v3-turbo"
    assert call_kwargs["response_format"] == "verbose_json"
    assert call_kwargs["timestamp_granularities"] == ["word", "segment"]
    assert "language" not in call_kwargs

    assert isinstance(transcript, Transcript)
    assert transcript.language == "en"
    assert transcript.duration_sec == pytest.approx(2.4)
    assert transcript.text == "Hello world from Groq"
    assert [w.word for w in transcript.words] == ["Hello", "world", "from", "Groq"]
    assert len(transcript.segments) == 1
    assert len(transcript.segments[0].words) == 4
    assert Transcript.model_validate_json(transcript.model_dump_json()) == transcript

    with pytest.raises(ValidationError):
        transcript.text = "mutated"  # type: ignore[misc]


def test_single_chunk_passes_explicit_language_from_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_file = tmp_path / "spanish.mp3"
    audio_file.write_bytes(b"ID3-synthetic-es-mp3")

    fake_response = SimpleNamespace(
        text="Hola mundo",
        language="es",
        duration=1.5,
        segments=[{"id": 0, "start": 0.0, "end": 1.4, "text": "Hola mundo"}],
        words=[
            {"word": "Hola", "start": 0.0, "end": 0.6},
            {"word": "mundo", "start": 0.7, "end": 1.4},
        ],
    )
    fake_client = _RecordingGroqClient([fake_response])
    monkeypatch.setattr(groq, "Groq", lambda *, api_key: fake_client)

    settings = AppSettings(transcription=TranscriptionConfig(language="es"))
    transcript = transcribe_audio(audio_file, "gsk_test_es", source_id="es-1", settings=settings)

    assert fake_client.calls[0]["language"] == "es"
    assert transcript.source_id == "es-1"
    assert transcript.language == "es"


def test_loud_failures_no_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "does_not_exist.mp3"
    with pytest.raises(FileNotFoundError):
        transcribe_audio(missing, "gsk_valid")

    valid_audio = tmp_path / "audio.mp3"
    valid_audio.write_bytes(b"ID3-valid")
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        transcribe_audio(valid_audio, "   ")

    empty_audio = tmp_path / "empty.mp3"
    empty_audio.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        transcribe_audio(empty_audio, "gsk_valid")

    failing_client = _RecordingGroqClient(RuntimeError("Groq 429 rate limit exceeded"))
    monkeypatch.setattr(groq, "Groq", lambda *, api_key: failing_client)
    with pytest.raises(RuntimeError, match="Groq 429"):
        transcribe_audio(valid_audio, "gsk_valid")


def test_real_ffmpeg_silence_detection_and_offset_accuracy(tmp_path: Path) -> None:
    mp3_path = _generate_mp3_with_silences(tmp_path / "speech_gaps.mp3")
    duration_sec, size_bytes, _ = probe_audio_info(mp3_path)
    assert 10.9 <= duration_sec <= 11.2
    assert size_bytes > 35_000

    silences = detect_silences(mp3_path, noise_db=-30.0, min_duration_sec=0.4)
    assert len(silences) == 2
    assert silences[0].start == pytest.approx(3.0, abs=0.08)
    assert silences[0].end == pytest.approx(4.0, abs=0.08)
    assert silences[0].midpoint == pytest.approx(3.5, abs=0.08)
    assert silences[1].start == pytest.approx(7.0, abs=0.08)
    assert silences[1].end == pytest.approx(8.0, abs=0.08)
    assert silences[1].midpoint == pytest.approx(7.5, abs=0.08)

    boundaries = plan_silence_chunks(
        duration_sec,
        size_bytes,
        silences,
        max_file_bytes=20_000,
        target_chunk_bytes=18_000,
    )
    assert len(boundaries) == 3
    assert boundaries[0][1] == pytest.approx(3.5, abs=0.1)
    assert boundaries[1][1] == pytest.approx(7.5, abs=0.1)

    chunks_dir = tmp_path / "chunks"
    chunks = split_audio_chunks(mp3_path, boundaries, chunks_dir, max_file_bytes=20_000)
    assert len(chunks) == 3
    assert all(chunk.size_bytes <= 20_000 for chunk in chunks)
    assert chunks[0].offset_sec == 0.0

    # Verify via silencedetect inside chunks 1 and 2 that offset_sec + local tone start
    # aligns within 50ms of the true source tone starts (4.0s and 8.0s).
    chunk1_silences = detect_silences(chunks[1].path, noise_db=-30.0, min_duration_sec=0.2)
    chunk2_silences = detect_silences(chunks[2].path, noise_db=-30.0, min_duration_sec=0.2)
    assert chunks[1].offset_sec + chunk1_silences[0].end == pytest.approx(4.0, abs=0.05)
    assert chunks[2].offset_sec + chunk2_silences[0].end == pytest.approx(8.0, abs=0.05)


def test_real_ffmpeg_chunked_transcribe_audio_merges_offsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mp3_path = _generate_mp3_with_silences(tmp_path / "long_speech.mp3")

    chunk_responses = [
        SimpleNamespace(
            text="first part",
            language="en",
            duration=3.5,
            segments=[{"id": 0, "start": 0.2, "end": 2.9, "text": "first part"}],
            words=[
                {"word": "first", "start": 0.2, "end": 1.0},
                {"word": "part", "start": 1.1, "end": 2.9},
            ],
        ),
        SimpleNamespace(
            text="second part",
            language="en",
            duration=4.0,
            segments=[{"id": 0, "start": 0.5, "end": 3.4, "text": "second part"}],
            words=[
                {"word": "second", "start": 0.5, "end": 1.5},
                {"word": "part", "start": 1.6, "end": 3.4},
            ],
        ),
        SimpleNamespace(
            text="third part",
            language="en",
            duration=3.5,
            segments=[{"id": 0, "start": 0.5, "end": 3.2, "text": "third part"}],
            words=[
                {"word": "third", "start": 0.5, "end": 1.4},
                {"word": "part", "start": 1.5, "end": 3.2},
            ],
        ),
    ]
    fake_client = _RecordingGroqClient(chunk_responses)
    monkeypatch.setattr(groq, "Groq", lambda *, api_key: fake_client)

    transcript = transcribe_audio(
        mp3_path,
        "gsk_chunked_key",
        source_id="src-chunk-test",
        max_file_bytes=20_000,
        target_chunk_bytes=18_000,
    )

    assert len(fake_client.calls) == 3
    assert all(size <= 20_000 for size in fake_client.uploaded_sizes)
    for call in fake_client.calls:
        assert call["model"] == "whisper-large-v3-turbo"
        assert call["response_format"] == "verbose_json"
        assert call["timestamp_granularities"] == ["word", "segment"]

    assert transcript.source_id == "src-chunk-test"
    assert transcript.text == "first part second part third part"
    assert [w.word for w in transcript.words] == [
        "first",
        "part",
        "second",
        "part",
        "third",
        "part",
    ]
    assert [seg.id for seg in transcript.segments] == [0, 1, 2]

    # Chunk 1 offset ~3.5s => word "second" at ~4.0s; chunk 2 offset ~7.5s => "third" at ~8.0s.
    assert transcript.words[2].start == pytest.approx(4.0, abs=0.1)
    assert transcript.words[4].start == pytest.approx(8.0, abs=0.1)
    assert transcript.segments[1].start == pytest.approx(4.0, abs=0.1)
    assert transcript.segments[2].start == pytest.approx(8.0, abs=0.1)

    for prev_word, curr_word in zip(transcript.words, transcript.words[1:]):
        assert curr_word.start >= prev_word.start
    for prev_seg, curr_seg in zip(transcript.segments, transcript.segments[1:]):
        assert curr_seg.start >= prev_seg.start


def test_continuous_audio_without_silences_falls_back_cleanly(tmp_path: Path) -> None:
    mp3_path = _generate_continuous_mp3(tmp_path / "continuous.mp3", duration_sec=10.0)
    duration_sec, size_bytes, _ = probe_audio_info(mp3_path)

    silences = detect_silences(mp3_path, noise_db=-30.0, min_duration_sec=0.4)
    assert silences == []

    boundaries = plan_silence_chunks(
        duration_sec,
        size_bytes,
        silences,
        max_file_bytes=16_000,
        target_chunk_bytes=14_000,
    )
    assert len(boundaries) >= 3
    assert boundaries[0][0] == 0.0
    assert boundaries[-1][1] == pytest.approx(duration_sec)

    chunks = split_audio_chunks(
        mp3_path,
        boundaries,
        tmp_path / "cont_chunks",
        max_file_bytes=16_000,
    )
    assert len(chunks) >= 3
    assert all(chunk.size_bytes <= 16_000 for chunk in chunks)
    assert sum(chunk.duration_sec for chunk in chunks) == pytest.approx(duration_sec, abs=0.2)


def test_plan_silence_chunks_respects_silence_and_oversized_bisect(tmp_path: Path) -> None:
    silences = [SilenceSpan(start=1.8, end=2.2), SilenceSpan(start=6.7, end=7.3)]
    boundaries = plan_silence_chunks(
        10.0,
        40_000,
        silences,
        max_file_bytes=20_000,
        target_chunk_bytes=16_000,
    )
    assert boundaries[0] == (0.0, pytest.approx(2.0))
    assert boundaries[1] == (pytest.approx(2.0), pytest.approx(6.0))
    assert boundaries[2] == (pytest.approx(6.0), pytest.approx(10.0))

    # Exercise split_audio_chunks recursive bisection when given a deliberately large span.
    mp3_path = _generate_continuous_mp3(tmp_path / "bisect.mp3", duration_sec=6.0)
    chunks = split_audio_chunks(
        mp3_path,
        [(0.0, 6.0)],
        tmp_path / "bisect_out",
        max_file_bytes=10_000,
    )
    assert len(chunks) >= 3
    assert all(chunk.size_bytes <= 10_000 for chunk in chunks)


def test_merge_chunk_transcripts_clamps_boundary_jitter_and_nested_words() -> None:
    chunk0 = AudioChunk(
        index=0,
        path=Path("c0.mp3"),
        planned_start_sec=0.0,
        planned_end_sec=10.0,
        offset_sec=0.0,
        duration_sec=10.0,
        size_bytes=1000,
    )
    chunk1 = AudioChunk(
        index=1,
        path=Path("c1.mp3"),
        planned_start_sec=10.0,
        planned_end_sec=20.0,
        offset_sec=10.0,
        duration_sec=10.0,
        size_bytes=1000,
    )

    resp0 = {
        "language": "en",
        "text": "end of first",
        "segments": [
            {
                "id": 0,
                "start": 8.5,
                "end": 10.1,
                "text": "end of first",
                "words": [
                    {"word": "end", "start": 8.5, "end": 9.0},
                    {"word": "first", "start": 9.95, "end": 10.15},
                ],
            }
        ],
    }
    resp1 = {
        "language": "en",
        "text": "start of second",
        "segments": [
            {
                "id": 0,
                "start": -1.7,  # Jitters backward to 8.3 < 8.5
                "end": 0.4,
                "text": "start of second",
                "words": [
                    {"word": "start", "start": -0.2, "end": 0.2},  # 9.8 < 9.95
                    {"word": "second", "start": 0.25, "end": 0.6},
                ],
            }
        ],
    }

    merged = merge_chunk_transcripts([(chunk0, resp0), (chunk1, resp1)], source_id="jitter-test")
    assert merged.source_id == "jitter-test"
    assert [w.word for w in merged.words] == ["end", "first", "start", "second"]
    assert merged.words[2].start == pytest.approx(9.95)
    assert merged.words[2].end == pytest.approx(10.2)
    assert merged.segments[1].start == pytest.approx(8.5)
    assert merged.segments[1].end == pytest.approx(10.4)
    assert [seg.id for seg in merged.segments] == [0, 1]
    assert merged.duration_sec == pytest.approx(20.0)


def test_build_whisper_prompt_normalizes_dedupes_and_caps_length() -> None:
    assert build_whisper_prompt(None) is None
    assert build_whisper_prompt([]) is None
    assert build_whisper_prompt(["   ", "\t\n"]) is None

    prompt = build_whisper_prompt(
        ["  Zelara   Forge  ", "zelara forge", "FFmpeg", "ffmpeg", "Groq", ""]
    )
    assert prompt == "Zelara Forge, FFmpeg, Groq"

    assert build_whisper_prompt("  Whisper, Groq, whisper ") == "Whisper, Groq"

    many_terms = [f"TechnicalTerm_{i:03d}" for i in range(100)]
    capped = build_whisper_prompt(many_terms)
    assert capped is not None
    assert len(capped) <= 800
    assert not capped.endswith(",")


def test_transcribe_audio_custom_vocabulary_prompt_and_omission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_file = tmp_path / "vocab.mp3"
    audio_file.write_bytes(b"ID3-synthetic-vocab-mp3")

    fake_response = SimpleNamespace(
        text="Zelara uses Groq",
        language="en",
        duration=2.0,
        segments=[{"id": 0, "start": 0.1, "end": 1.9, "text": "Zelara uses Groq"}],
        words=[
            {"word": "Zelara", "start": 0.1, "end": 0.6},
            {"word": "uses", "start": 0.7, "end": 1.1},
            {"word": "Groq", "start": 1.2, "end": 1.9},
        ],
    )
    fake_client = _RecordingGroqClient([fake_response, fake_response, fake_response])
    monkeypatch.setattr(groq, "Groq", lambda *, api_key: fake_client)

    # Empty vocab -> prompt kwarg omitted
    transcribe_audio(audio_file, "gsk_vocab")
    assert "prompt" not in fake_client.calls[0]

    # Settings vocabulary fallback
    settings = AppSettings(
        _env_file=None,
        transcription=TranscriptionConfig(
            custom_vocabulary=("Zelara Forge", "FFmpeg", "zelara forge")
        ),
    )
    transcribe_audio(audio_file, "gsk_vocab", settings=settings)
    assert fake_client.calls[1]["prompt"] == "Zelara Forge, FFmpeg"

    # Explicit custom_vocabulary kwarg overrides settings
    transcribe_audio(
        audio_file,
        "gsk_vocab",
        settings=settings,
        custom_vocabulary=["MediaPipe", "Groq", "mediapipe"],
    )
    assert fake_client.calls[2]["prompt"] == "MediaPipe, Groq"


def test_transcribe_audio_timestamp_offset_single_and_multi_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Single chunk with offset
    single_mp3 = tmp_path / "trimmed_single.mp3"
    single_mp3.write_bytes(b"ID3-trimmed")
    single_resp = SimpleNamespace(
        text="hello offset",
        language="en",
        duration=4.0,
        segments=[{"id": 0, "start": 0.5, "end": 3.5, "text": "hello offset"}],
        words=[
            {"word": "hello", "start": 0.5, "end": 1.2},
            {"word": "offset", "start": 1.5, "end": 3.5},
        ],
    )
    single_client = _RecordingGroqClient([single_resp])
    monkeypatch.setattr(groq, "Groq", lambda *, api_key: single_client)

    tr_single = transcribe_audio(
        single_mp3,
        "gsk_offset",
        timestamp_offset_sec=1200.0,
        custom_vocabulary=["Groq"],
    )
    assert single_client.calls[0]["prompt"] == "Groq"
    assert tr_single.words[0].start == pytest.approx(1200.5)
    assert tr_single.words[1].end == pytest.approx(1203.5)
    assert tr_single.segments[0].start == pytest.approx(1200.5)
    assert tr_single.segments[0].end == pytest.approx(1203.5)
    assert tr_single.duration_sec == pytest.approx(1204.0)

    # 2. Real FFmpeg multi-chunk with offset + custom_vocabulary
    mp3_path = _generate_mp3_with_silences(tmp_path / "offset_multi.mp3")
    chunk_responses = [
        SimpleNamespace(
            text="part one",
            language="en",
            duration=3.5,
            segments=[{"id": 0, "start": 0.2, "end": 2.9, "text": "part one"}],
            words=[
                {"word": "part", "start": 0.2, "end": 1.0},
                {"word": "one", "start": 1.1, "end": 2.9},
            ],
        ),
        SimpleNamespace(
            text="part two",
            language="en",
            duration=4.0,
            segments=[{"id": 0, "start": 0.5, "end": 3.4, "text": "part two"}],
            words=[
                {"word": "part", "start": 0.5, "end": 1.5},
                {"word": "two", "start": 1.6, "end": 3.4},
            ],
        ),
        SimpleNamespace(
            text="part three",
            language="en",
            duration=3.5,
            segments=[{"id": 0, "start": 0.5, "end": 3.2, "text": "part three"}],
            words=[
                {"word": "part", "start": 0.5, "end": 1.4},
                {"word": "three", "start": 1.5, "end": 3.2},
            ],
        ),
    ]
    multi_client = _RecordingGroqClient(chunk_responses)
    monkeypatch.setattr(groq, "Groq", lambda *, api_key: multi_client)

    tr_multi = transcribe_audio(
        mp3_path,
        "gsk_offset_multi",
        max_file_bytes=20_000,
        target_chunk_bytes=18_000,
        timestamp_offset_sec=1800.0,
        custom_vocabulary=["Zelara", "Whisper"],
    )
    assert len(multi_client.calls) == 3
    assert all(call["prompt"] == "Zelara, Whisper" for call in multi_client.calls)
    assert tr_multi.words[0].start == pytest.approx(1800.2, abs=0.05)
    assert tr_multi.words[2].start == pytest.approx(1804.0, abs=0.1)
    assert tr_multi.words[4].start == pytest.approx(1808.0, abs=0.1)
    assert tr_multi.segments[1].start == pytest.approx(1804.0, abs=0.1)
    assert tr_multi.segments[2].start == pytest.approx(1808.0, abs=0.1)
    assert tr_multi.duration_sec == pytest.approx(1811.0, abs=0.3)

    for bad_offset in (-0.5, float("nan"), True):
        with pytest.raises(ValueError):
            transcribe_audio(
                single_mp3,
                "gsk_offset",
                timestamp_offset_sec=bad_offset,  # type: ignore[arg-type]
            )


def test_transcribe_audio_has_audio_false_skips_groq_and_returns_empty_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    silent_mp3 = tmp_path / "silent_16k.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=2.5",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            "32k",
            str(silent_mp3),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    def _fail_groq(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Groq client must not be instantiated when has_audio=False")

    monkeypatch.setattr(groq, "Groq", _fail_groq)

    transcript = transcribe_audio(
        silent_mp3,
        "",
        source_id="silent-src",
        language="fr",
        timestamp_offset_sec=10.0,
        has_audio=False,
    )
    assert transcript.source_id == "silent-src"
    assert transcript.language == "fr"
    assert transcript.duration_sec == pytest.approx(12.5, abs=0.2)
    assert transcript.segments == []
    assert transcript.words == []
    assert transcript.text == ""


def test_transcribe_imported_audio_transcodes_probes_duration_and_runs_groq(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ".wav" in SUPPORTED_IMPORTED_AUDIO_EXTENSIONS
    assert ".flac" in SUPPORTED_IMPORTED_AUDIO_EXTENSIONS

    wav_src = tmp_path / "narration.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=3.0",
            "-ac",
            "2",
            str(wav_src),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    fake_response = SimpleNamespace(
        text="Imported narration track",
        language="en",
        duration=3.0,
        segments=[{"id": 0, "start": 0.1, "end": 2.9, "text": "Imported narration track"}],
        words=[
            {"word": "Imported", "start": 0.1, "end": 0.9},
            {"word": "narration", "start": 1.0, "end": 1.9},
            {"word": "track", "start": 2.0, "end": 2.9},
        ],
    )
    fake_client = _RecordingGroqClient([fake_response, fake_response])
    monkeypatch.setattr(groq, "Groq", lambda *, api_key: fake_client)

    work_dir = tmp_path / "imp_work"
    transcript, duration_sec = transcribe_imported_audio(
        wav_src,
        "gsk_imported",
        work_dir=work_dir,
        custom_vocabulary=["Zelara", "Studio"],
    )

    assert duration_sec == pytest.approx(3.0, abs=0.25)
    assert transcript.source_id == "narration"
    assert transcript.text == "Imported narration track"
    assert [w.word for w in transcript.words] == ["Imported", "narration", "track"]
    assert len(fake_client.calls) == 1
    assert fake_client.calls[0]["model"] == "whisper-large-v3-turbo"
    assert fake_client.calls[0]["prompt"] == "Zelara, Studio"

    transcoded_mp3 = work_dir / "narration_imported_16k.mp3"
    assert transcoded_mp3.is_file()
    mp3_dur, _, _ = probe_audio_info(transcoded_mp3)
    assert mp3_dur == pytest.approx(duration_sec)

    # Without work_dir, transcoding uses a temporary directory cleanly.
    transcript_tmp, dur_tmp = transcribe_imported_audio(wav_src, "gsk_imported")
    assert dur_tmp == pytest.approx(3.0, abs=0.25)
    assert transcript_tmp.text == "Imported narration track"

    bad_ext = tmp_path / "video.mp4"
    bad_ext.write_bytes(b"mp4")
    with pytest.raises(ValueError, match="Unsupported imported audio format"):
        transcribe_imported_audio(bad_ext, "gsk_imported")
    with pytest.raises(FileNotFoundError):
        transcribe_imported_audio(tmp_path / "missing.wav", "gsk_imported")
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        transcribe_imported_audio(wav_src, "   ")

