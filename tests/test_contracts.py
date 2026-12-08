"""Tests for immutable domain contracts and configuration loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

import src.contracts as contracts_mod
from src.config import AppSettings, LLMConfig, PathsConfig, load_settings
from src.contracts import (
    AnalyzeResult,
    AspectRatio,
    BrandKit,
    BRollCue,
    ClipCandidate,
    HeatmapPeak,
    KeepInterval,
    LayoutClassifierMode,
    LayoutKeyframe,
    LayoutPlan,
    RenderRequest,
    RenderResult,
    ShotLayoutSegment,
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

    assert settings.paths.backgrounds == Path("backgrounds")


def test_v22_fields_defaults_and_legacy_backward_compat() -> None:
    assert "AspectRatio" in contracts_mod.__all__

    # Legacy payloads omitting all v2.2 optional fields hydrate with safe defaults.
    legacy_clip = ClipCandidate.model_validate({"clip_id": "legacy-1", "start": 0.0, "end": 12.0})
    assert legacy_clip.aspect_ratio == "9:16"
    assert legacy_clip.retention_background is None
    assert legacy_clip.punch_zoom_enabled is False
    assert legacy_clip.profanity_bleep_enabled is False
    assert legacy_clip.translated_language is None
    assert legacy_clip.original_words == []
    assert legacy_clip.original_title is None
    assert legacy_clip.original_hook_banner is None
    assert legacy_clip.cover_image_path is None

    legacy_plan = LayoutPlan.model_validate({"clip_id": "legacy-1"})
    assert legacy_plan.aspect_ratio == "9:16"
    assert legacy_plan.retention_background is None
    assert legacy_plan.mode == "auto"

    legacy_kit = BrandKit.model_validate({"name": "legacy"})
    assert legacy_kit.intro_clip is None
    assert legacy_kit.outro_clip is None

    legacy_req = RenderRequest.model_validate({"job_id": "j1", "clip": legacy_clip.model_dump()})
    assert legacy_req.aspect_ratio == "9:16"
    assert legacy_req.retention_background is None
    assert legacy_req.punch_zoom_enabled is False
    assert legacy_req.profanity_bleep_enabled is False

    legacy_res = RenderResult.model_validate(
        {
            "job_id": "j1",
            "clip_id": "legacy-1",
            "output_path": "out.mp4",
            "duration_sec": 12.0,
            "encoder_used": "libx264",
        }
    )
    assert legacy_res.cover_image_path is None

    # Legacy PathsConfig instantiation without backgrounds still works.
    legacy_paths = PathsConfig(downloads=Path("dl"))
    assert legacy_paths.backgrounds == Path("backgrounds")


def test_v22_aspect_ratio_retention_split_and_creator_fields_roundtrip(tmp_path: Path) -> None:
    ratios: tuple[AspectRatio, ...] = ("9:16", "1:1", "4:5")
    for ratio in ratios:
        c = ClipCandidate(clip_id=f"c-{ratio}", start=0.0, end=5.0, aspect_ratio=ratio)
        assert c.aspect_ratio == ratio

    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="bad-ar", start=0.0, end=5.0, aspect_ratio="16:9")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        LayoutPlan(aspect_ratio="4:3")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RenderRequest(
            job_id="j",
            clip=ClipCandidate(clip_id="c1", start=0.0, end=5.0),
            aspect_ratio="16:9",  # type: ignore[arg-type]
        )

    orig_words = [WordToken(word="Hello", start=0.0, end=0.5)]
    trans_words = [WordToken(word="Hola", start=0.0, end=0.5)]
    candidate = ClipCandidate(
        clip_id="clip-v22",
        start=0.0,
        end=10.0,
        title="Titulo",
        hook_banner="MIRA ESTO",
        words=trans_words,
        aspect_ratio="4:5",
        retention_background="subway.mp4",
        punch_zoom_enabled=True,
        profanity_bleep_enabled=True,
        translated_language="es",
        original_words=orig_words,
        original_title="Title",
        original_hook_banner="WATCH THIS",
        cover_image_path="output/final/clip-v22_cover.jpg",
    )
    mode_val: LayoutClassifierMode = "retention_split"
    seg = ShotLayoutSegment(start=0.0, end=10.0, layout_mode=mode_val)
    kf = LayoutKeyframe(timestamp=0.0, mode="retention_split", layout_mode=mode_val)
    plan = LayoutPlan(
        clip_id="clip-v22",
        aspect_ratio="4:5",
        mode="retention_split",
        layout_mode=mode_val,
        retention_background="subway.mp4",
        keyframes=[kf],
        segments=[seg],
    )
    kit = BrandKit(intro_clip="assets/intro.mp4", outro_clip="assets/outro.mp4")
    req = RenderRequest(
        job_id="job-v22",
        clip=candidate,
        layout_plan=plan,
        brand_kit=kit,
        aspect_ratio="4:5",
        retention_background="subway.mp4",
        punch_zoom_enabled=True,
        profanity_bleep_enabled=True,
    )
    res = RenderResult(
        job_id="job-v22",
        clip_id="clip-v22",
        output_path="output/final/clip-v22.mp4",
        duration_sec=10.0,
        encoder_used="libx264",
        cover_image_path="output/final/clip-v22_cover.jpg",
    )

    with pytest.raises(ValidationError):
        LayoutPlan(mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        LayoutKeyframe(timestamp=0.0, mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ShotLayoutSegment(start=0.0, end=1.0, layout_mode="invalid_mode")  # type: ignore[arg-type]

    assert ClipCandidate.model_validate_json(candidate.model_dump_json()) == candidate
    assert LayoutPlan.model_validate_json(plan.model_dump_json()) == plan
    assert BrandKit.model_validate_json(kit.model_dump_json()) == kit
    assert RenderRequest.model_validate_json(req.model_dump_json()) == req
    assert RenderResult.model_validate_json(res.model_dump_json()) == res

    settings = AppSettings(
        paths=PathsConfig(
            downloads=tmp_path / "downloads",
            clips=tmp_path / "clips",
            final=tmp_path / "final",
            logs=tmp_path / "logs",
            music=tmp_path / "music",
            credentials=tmp_path / "credentials",
            fonts=tmp_path / "fonts",
            backgrounds=tmp_path / "backgrounds",
        )
    )
    settings.ensure_directories()
    assert (tmp_path / "backgrounds").is_dir()
