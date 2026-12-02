"""Tests for immutable domain contracts and configuration loading."""

import pytest
from pydantic import ValidationError

from src.config import AppSettings, LLMConfig, load_settings
from src.contracts import (
    AnalyzeResult,
    BrandKit,
    BRollCue,
    ClipCandidate,
    HeatmapPeak,
    KeepInterval,
    LayoutKeyframe,
    LayoutPlan,
    RenderRequest,
    RenderResult,
    Transcript,
    TranscriptSegment,
    ViralityBreakdown,
    VocalPeak,
    WordToken,
)


def test_contracts_are_frozen_and_json_roundtrip() -> None:
    word = WordToken(word="hello", start=1.0, end=1.5, probability=0.98)
    seg = TranscriptSegment(id=0, start=1.0, end=2.5, text="hello world", words=[word])
    transcript = Transcript(
        source_id="abc123",
        language="en",
        duration_sec=60.0,
        segments=[seg],
        words=[word],
        text="hello world",
    )
    breakdown = ViralityBreakdown(
        hook=85, flow=80, engagement=90, value=75, trend=70, composite=81.5, rationale="Strong"
    )
    cue = BRollCue(start=2.0, end=4.5, query="rocket launch")
    keep = KeepInterval(start=1.0, end=30.0)
    candidate = ClipCandidate(
        clip_id="clip-1",
        start=1.0,
        end=30.0,
        hook_line="Watch this!",
        virality_score=81.5,
        breakdown=breakdown,
        broll_cues=[cue],
        keep_intervals=[keep],
        transcript_text="hello world",
        words=[word],
    )
    layout = LayoutPlan(
        clip_id="clip-1",
        keyframes=[LayoutKeyframe(timestamp=1.0, center_x=0.5)],
    )
    brand = BrandKit()
    analyze = AnalyzeResult(
        job_id="job-1",
        source_url="https://youtube.com/watch?v=abc123",
        audio_path="downloads/abc123.mp3",
        duration_sec=60.0,
        transcript=transcript,
        heatmap_peaks=[HeatmapPeak(start=1.0, end=10.0, intensity=0.9)],
        vocal_peaks=[VocalPeak(start=2.0, end=5.0, energy=0.8, rms_db=-12.0)],
        candidates=[candidate],
    )
    req = RenderRequest(
        job_id="job-1",
        source_url="https://youtube.com/watch?v=abc123",
        clip=candidate,
        words=[word],
        keep_intervals=[keep],
        layout_plan=layout,
        broll_cues=[cue],
        brand_kit=brand,
    )
    res = RenderResult(
        job_id="job-1",
        clip_id="clip-1",
        output_path="output/final/clip-1.mp4",
        duration_sec=29.0,
        encoder_used="libx264",
    )

    with pytest.raises(ValidationError):
        word.word = "mutated"  # type: ignore[misc]

    assert AnalyzeResult.model_validate_json(analyze.model_dump_json()) == analyze
    assert RenderRequest.model_validate_json(req.model_dump_json()) == req
    assert RenderResult.model_validate_json(res.model_dump_json()) == res


def test_source_clip_timestamp_validation() -> None:
    with pytest.raises(ValidationError):
        WordToken(word="neg", start=-0.1, end=1.0)
    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="bad", start=10.0, end=9.5)
    with pytest.raises(ValidationError):
        KeepInterval(start=5.0, end=4.0)
    with pytest.raises(ValidationError):
        BRollCue(start=3.0, end=2.0, query="city")
    with pytest.raises(ValidationError):
        HeatmapPeak(start=2.0, end=1.0, intensity=0.5)
    with pytest.raises(ValidationError):
        VocalPeak(start=2.0, end=1.0, energy=0.5)


def test_config_defaults_and_strict_provider_validation() -> None:
    settings = load_settings()
    assert isinstance(settings, AppSettings)
    assert settings.transcription.provider == "groq"
    assert settings.transcription.model == "whisper-large-v3-turbo"
    assert settings.llm.provider == "groq"
    assert settings.llm.model == "openai/gpt-oss-120b"
    assert settings.llm.reasoning_effort == "low"
    assert settings.ingest.audio_sample_rate == 16000
    assert settings.ingest.audio_channels == 1
    assert settings.ingest.audio_bitrate == "32k"
    assert settings.ingest.chunk_max_mb == 22.0
    assert settings.ingest.silence_noise_db == -30.0
    assert settings.ingest.silence_min_duration_sec == 0.4

    with pytest.raises(ValidationError):
        LLMConfig(provider="groq", model="other-model")

    with pytest.raises(ValueError):
        AppSettings(groq_api_key="").require_llm_api_key()
