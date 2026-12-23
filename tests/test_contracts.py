"""Tests for immutable domain contracts and configuration loading."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

import src.contracts as contracts_mod
from src.config import (
    AppSettings,
    HighlightConfig,
    LLMConfig,
    PathsConfig,
    RenderConfig,
    TranscriptionConfig,
    load_settings,
)
from src.contracts import (
    AnalyzeResult,
    AspectRatio,
    BrandKit,
    BRollCue,
    ClipCandidate,
    ExportQuality,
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
from src.vision_probe import FrameObservation, ShotInterval, VisionProbeResult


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
    ratios: tuple[AspectRatio, ...] = ("9:16", "1:1", "4:5", "16:9")
    for ratio in ratios:
        c = ClipCandidate(clip_id=f"c-{ratio}", start=0.0, end=5.0, aspect_ratio=ratio)
        assert c.aspect_ratio == ratio
        assert c.is_manual is False

    manual_clip = ClipCandidate(
        clip_id="manual-1",
        start=1.0,
        end=9.0,
        aspect_ratio="16:9",
        is_manual=True,
    )
    assert manual_clip.is_manual is True
    assert ClipCandidate.model_validate_json(manual_clip.model_dump_json()) == manual_clip
    assert set(contracts_mod.ApiMode.__args__) == {"groq", "gemini", "both"}

    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="bad-ar", start=0.0, end=5.0, aspect_ratio="21:9")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        LayoutPlan(aspect_ratio="4:3")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RenderRequest(
            job_id="j",
            clip=ClipCandidate(clip_id="c1", start=0.0, end=5.0),
            aspect_ratio="3:2",  # type: ignore[arg-type]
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
            raw=tmp_path / "raw",
            output=tmp_path / "output",
            library=tmp_path / "library",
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


def test_v23_contracts_defaults_roundtrip_and_config_validation() -> None:
    assert "ExportQuality" in contracts_mod.__all__

    # Legacy payloads omitting all v2.3 fields hydrate safely with defaults.
    legacy_clip = ClipCandidate.model_validate({"clip_id": "v23-leg", "start": 0.0, "end": 15.0})
    assert legacy_clip.micro_sfx_enabled is False
    assert legacy_clip.color_polish_enabled is False
    assert legacy_clip.progress_bar_enabled is False
    assert legacy_clip.seamless_loop_enabled is False
    assert legacy_clip.export_quality == "1080p30"
    assert legacy_clip.hook_variants == ()

    legacy_req = RenderRequest.model_validate({"job_id": "j-leg", "clip": legacy_clip.model_dump()})
    assert legacy_req.micro_sfx_enabled is False
    assert legacy_req.color_polish_enabled is False
    assert legacy_req.progress_bar_enabled is False
    assert legacy_req.seamless_loop_enabled is False
    assert legacy_req.export_quality == "1080p30"

    legacy_kit = BrandKit.model_validate({"name": "legacy"})
    assert legacy_kit.custom_vocabulary == ()

    legacy_analyze = AnalyzeResult.model_validate(
        {
            "job_id": "j-a",
            "audio_path": "a.mp3",
            "transcript": Transcript().model_dump(),
        }
    )
    assert legacy_analyze.analyze_start_sec is None
    assert legacy_analyze.analyze_end_sec is None
    assert legacy_analyze.analyzed_duration_sec is None

    # Full v2.3 field validation & JSON roundtrip
    qualities: tuple[ExportQuality, ...] = ("1080p30", "1080p60", "4k30")
    for q in qualities:
        c = ClipCandidate(clip_id=f"q-{q}", start=0.0, end=10.0, export_quality=q)
        assert c.export_quality == q

    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="bad-q", start=0.0, end=10.0, export_quality="720p")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RenderRequest(
            job_id="j",
            clip=legacy_clip,
            export_quality="8k",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        AnalyzeResult(
            job_id="j-bad-win",
            audio_path="a.mp3",
            transcript=Transcript(),
            analyze_start_sec=50.0,
            analyze_end_sec=40.0,
        )

    variants = (
        {"hook_banner": "WHY YOU FAIL", "hook_type": "contrarian"},
        {"hook_banner": "THE 10X FIX", "hook_type": "curiosity"},
    )
    v23_clip = ClipCandidate(
        clip_id="clip-v23",
        start=10.0,
        end=40.0,
        micro_sfx_enabled=True,
        color_polish_enabled=True,
        progress_bar_enabled=True,
        seamless_loop_enabled=True,
        export_quality="4k30",
        hook_variants=variants,
    )
    v23_kit = BrandKit(custom_vocabulary=("  Zelara ", "FFmpeg", ""))
    assert v23_kit.custom_vocabulary == ("Zelara", "FFmpeg")
    v23_req = RenderRequest(
        job_id="j-v23",
        clip=v23_clip,
        brand_kit=v23_kit,
        micro_sfx_enabled=True,
        color_polish_enabled=True,
        progress_bar_enabled=True,
        seamless_loop_enabled=True,
        export_quality="4k30",
    )
    v23_analyze = AnalyzeResult(
        job_id="j-v23",
        audio_path="a.mp3",
        duration_sec=3600.0,
        analyze_start_sec=600.0,
        analyze_end_sec=1200.0,
        analyzed_duration_sec=600.0,
        transcript=Transcript(),
        candidates=[v23_clip],
    )

    assert ClipCandidate.model_validate_json(v23_clip.model_dump_json()) == v23_clip
    assert RenderRequest.model_validate_json(v23_req.model_dump_json()) == v23_req
    assert BrandKit.model_validate_json(v23_kit.model_dump_json()) == v23_kit
    assert AnalyzeResult.model_validate_json(v23_analyze.model_dump_json()) == v23_analyze

    # Config extensions & strict validation
    loaded = load_settings()
    assert loaded.transcription.custom_vocabulary == ()
    assert loaded.highlight.max_candidates == "auto"
    assert loaded.highlight.top_candidates == "auto"
    assert loaded.render.max_parallel_jobs == "auto"

    assert RenderConfig(max_parallel_jobs=3).max_parallel_jobs == 3
    assert RenderConfig(max_parallel_jobs=" AUTO ").max_parallel_jobs == "auto"
    for bad_jobs in (True, False, 0, -2, "fast", 2.5):
        with pytest.raises((ValidationError, ValueError, TypeError)):
            RenderConfig(max_parallel_jobs=bad_jobs)  # type: ignore[arg-type]

    assert TranscriptionConfig(custom_vocabulary=[" Groq ", ""]).custom_vocabulary == ("Groq",)
    assert HighlightConfig(max_candidates="auto", top_candidates=4).top_candidates == 4
    for bad_limit in (True, 0, -1, "unlimited"):
        with pytest.raises((ValidationError, ValueError, TypeError)):
            HighlightConfig(max_candidates=bad_limit)  # type: ignore[arg-type]


def test_pipeline_analyze_and_render_selected_v23_wiring(tmp_path: Path) -> None:
    from src.pipeline import analyze, render_selected

    local_video = tmp_path / "src.mp4"
    local_video.write_bytes(b"mp4-bytes")
    audio_mp3 = tmp_path / "audio.mp3"
    audio_mp3.write_bytes(b"mp3-bytes")

    words = [
        WordToken(word="Hook", start=600.0, end=600.5),
        WordToken(word="setup", start=601.0, end=601.4),
        WordToken(word="middle", start=602.0, end=602.5),
        WordToken(word="twist", start=603.0, end=603.4),
        WordToken(word="Payoff", start=625.0, end=625.8),
    ]
    transcript = Transcript(source_id="src", duration_sec=630.0, words=words)
    clip = ClipCandidate(
        clip_id="clip-01",
        start=600.0,
        end=625.8,
        words=words,
        aspect_ratio="4:5",
        retention_background="subway.mp4",
        punch_zoom_enabled=True,
        profanity_bleep_enabled=True,
        micro_sfx_enabled=True,
        color_polish_enabled=True,
        progress_bar_enabled=True,
        seamless_loop_enabled=True,
        export_quality="1080p60",
    )
    ingest_stub = SimpleNamespace(
        source_id="src",
        source_url="",
        source_path=str(local_video),
        audio_path=audio_mp3,
        title="Pod",
        duration_sec=1800.0,
        analysis_start_sec=600.0,
        analysis_end_sec=900.0,
        analyzed_duration_sec=300.0,
        heatmap_peaks=[],
        vocal_peaks=[],
    )

    recorded_ingest: dict[str, object] = {}
    recorded_transcribe: dict[str, object] = {}
    recorded_curate: dict[str, object] = {}

    def fake_ingest(source: str, work_dir: Path, **kwargs: object) -> object:
        recorded_ingest.update(kwargs)
        return ingest_stub

    def fake_transcribe(audio_path: Path, api_key: str, **kwargs: object) -> Transcript:
        recorded_transcribe.update(kwargs)
        return transcript

    def fake_curate(tr: Transcript, **kwargs: object) -> list[ClipCandidate]:
        recorded_curate.update(kwargs)
        return [clip]

    settings = AppSettings(
        _env_file=None,
        groq_api_key="test-groq",
        paths=PathsConfig(
            final=tmp_path / "final",
            downloads=tmp_path / "dl",
            raw=tmp_path / "raw",
        ),
    )

    with (
        patch("src.pipeline.fetch_audio_and_signals", side_effect=fake_ingest),
        patch("src.pipeline.transcribe_audio", side_effect=fake_transcribe),
        patch("src.pipeline.curate_highlights", side_effect=fake_curate),
    ):
        analysis = analyze(
            str(local_video),
            settings=settings,
            job_id="job-v23",
            work_dir=tmp_path / "work",
            max_clips=4,
            analyze_start_sec=600.0,
            analyze_end_sec=900.0,
            custom_vocabulary=["Zelara", "FFmpeg"],
        )

    assert recorded_ingest["analyze_start_sec"] == 600.0
    assert recorded_ingest["analyze_end_sec"] == 900.0
    assert recorded_transcribe["timestamp_offset_sec"] == 600.0
    assert recorded_transcribe["custom_vocabulary"] == ["Zelara", "FFmpeg"]
    assert recorded_curate["max_clips"] == 4
    assert recorded_curate["analyzed_duration_sec"] == 300.0

    assert analysis.analyze_start_sec == 600.0
    assert analysis.analyze_end_sec == 900.0
    assert analysis.analyzed_duration_sec == 300.0

    vision_stub = VisionProbeResult(
        source_path=str(local_video),
        source_width=1920,
        source_height=1080,
        duration_sec=1800.0,
        pipe_width=320,
        pipe_height=180,
        sample_fps=2.5,
        shots=[ShotInterval(shot_index=0, start=0.0, end=1800.0)],
        frames=[FrameObservation(frame_index=0, timestamp=600.0, faces=[])],
    )
    captured_requests: list[RenderRequest] = []

    def fake_render(req: RenderRequest, **_: object) -> RenderResult:
        captured_requests.append(req)
        return RenderResult(
            job_id=req.job_id,
            clip_id=req.clip.clip_id,
            output_path=req.output_path,
            duration_sec=25.0,
            encoder_used="libx264",
        )

    with (
        patch("src.pipeline.probe_video_vision", return_value=vision_stub),
        patch("src.pipeline.render_clip", side_effect=fake_render),
    ):
        results = render_selected(
            analysis,
            settings=settings,
            layout_mode="retention_split",
        )

    assert len(results) == 1
    req = captured_requests[0]
    assert req.aspect_ratio == "4:5"
    assert req.retention_background == "subway.mp4"
    assert req.punch_zoom_enabled is True
    assert req.profanity_bleep_enabled is True
    assert req.micro_sfx_enabled is True
    assert req.color_polish_enabled is True
    assert req.progress_bar_enabled is True
    assert req.seamless_loop_enabled is True
    assert req.export_quality == "1080p60"
    assert req.layout_plan is not None
    assert req.layout_plan.aspect_ratio == "4:5"
    assert req.layout_plan.layout_mode == "retention_split"
    assert req.layout_plan.retention_background == "subway.mp4"


def test_v24_contracts_multimodal_config_and_legacy_backward_compat() -> None:
    from src.config import MultimodalConfig
    from src.contracts import CurationMode, CustomAudioMode, MultimodalMode

    for exported in ("CustomAudioMode", "MultimodalMode", "CurationMode"):
        assert exported in contracts_mod.__all__

    # Legacy payloads omitting all v2.4 fields hydrate with backward-compatible defaults.
    legacy_clip = ClipCandidate.model_validate({"clip_id": "v24-leg", "start": 0.0, "end": 12.0})
    assert legacy_clip.custom_audio_path is None
    assert legacy_clip.custom_audio_name is None
    assert legacy_clip.custom_audio_mode == "replace"
    assert legacy_clip.custom_audio_volume == 1.0
    assert legacy_clip.custom_audio_words == []
    assert legacy_clip.curation_mode == "speech"

    legacy_req = RenderRequest.model_validate({"job_id": "j-leg", "clip": legacy_clip.model_dump()})
    assert legacy_req.custom_audio_path is None
    assert legacy_req.custom_audio_name is None
    assert legacy_req.custom_audio_mode == "replace"
    assert legacy_req.custom_audio_volume == 1.0

    legacy_analyze = AnalyzeResult.model_validate(
        {
            "job_id": "j-a",
            "audio_path": "a.mp3",
            "transcript": Transcript().model_dump(),
        }
    )
    assert legacy_analyze.has_voice is True
    assert legacy_analyze.curation_mode == "speech"
    assert legacy_analyze.imported_audio_path is None
    assert legacy_analyze.imported_audio_duration_sec is None

    # Full v2.4 roundtrip & literal validation
    audio_mode: CustomAudioMode = "mix"
    curation_mode: CurationMode = "multimodal_vision"
    mm_mode: MultimodalMode = "always"
    raw_words = [WordToken(word="Beat", start=0.2, end=0.7)]
    v24_clip = ClipCandidate(
        clip_id="clip-v24",
        start=10.0,
        end=40.0,
        custom_audio_path="uploads/vo.mp3",
        custom_audio_name="vo.mp3",
        custom_audio_mode=audio_mode,
        custom_audio_volume=1.5,
        custom_audio_words=raw_words,
        curation_mode=curation_mode,
    )
    v24_req = RenderRequest(
        job_id="job-v24",
        clip=v24_clip,
        custom_audio_path="uploads/vo.mp3",
        custom_audio_name="vo.mp3",
        custom_audio_mode=audio_mode,
        custom_audio_volume=1.5,
    )
    v24_analyze = AnalyzeResult(
        job_id="job-v24",
        audio_path="a.mp3",
        transcript=Transcript(),
        candidates=[v24_clip],
        has_voice=False,
        curation_mode="imported_audio",
        imported_audio_path="uploads/vo.mp3",
        imported_audio_duration_sec=28.5,
    )
    assert ClipCandidate.model_validate_json(v24_clip.model_dump_json()) == v24_clip
    assert RenderRequest.model_validate_json(v24_req.model_dump_json()) == v24_req
    assert AnalyzeResult.model_validate_json(v24_analyze.model_dump_json()) == v24_analyze

    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="bad-vol", start=0.0, end=5.0, custom_audio_volume=2.5)
    with pytest.raises(ValidationError):
        ClipCandidate(
            clip_id="bad-mode",
            start=0.0,
            end=5.0,
            custom_audio_mode="duck",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        RenderRequest(
            job_id="j",
            clip=legacy_clip,
            custom_audio_volume=-0.1,
        )
    with pytest.raises(ValidationError):
        AnalyzeResult(
            job_id="j",
            audio_path="a.mp3",
            transcript=Transcript(),
            imported_audio_duration_sec=-1.0,
        )

    # MultimodalConfig defaults, YAML loading, and validation
    loaded = load_settings()
    assert loaded.multimodal.enabled is True
    assert loaded.multimodal.provider == "gemini"
    assert loaded.multimodal.vision_model == "gemini-3.5-flash-lite"
    assert loaded.multimodal.model == "gemini-3.5-flash-lite"
    assert loaded.multimodal.rpm_limit == "auto"
    assert loaded.multimodal.effective_rpm_limit() == 12
    assert loaded.multimodal.max_requests_per_video == 2
    assert loaded.audio.mastering_mode == "fast"
    assert loaded.paths.raw == Path("raw")
    assert loaded.paths.output == Path("output")
    assert loaded.paths.library == Path("library")
    assert MultimodalConfig(vision_model="gemini-3.8-flash").effective_rpm_limit() == 4
    assert loaded.multimodal.mode == "auto"
    assert loaded.multimodal.max_keyframes == 16
    assert loaded.multimodal.frame_width == 320
    assert loaded.multimodal.temperature == 0.2
    assert loaded.multimodal.max_output_tokens == 2048
    assert loaded.multimodal.min_speech_words == 4

    mm_custom = MultimodalConfig(model=" gemini-3-pro-preview ", mode=mm_mode, max_keyframes=24)
    assert mm_custom.model == "gemini-3-pro-preview"
    assert mm_custom.mode == "always"

    for bad_model in ("", "   ", "gemini-" + "2.5-flash", "models/GEMINI-" + "2.5-FLASH-lite"):
        with pytest.raises(ValidationError):
            MultimodalConfig(model=bad_model)
    for bad_bool_num in (True, False):
        with pytest.raises(ValidationError):
            MultimodalConfig(min_speech_words=bad_bool_num)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MultimodalConfig(max_keyframes=2)
    with pytest.raises(ValidationError):
        MultimodalConfig(frame_width=120)
    with pytest.raises(ValidationError):
        MultimodalConfig(mode="invalid")  # type: ignore[arg-type]


def test_align_imported_audio_words_and_render_selected_custom_audio_forwarding(
    tmp_path: Path,
) -> None:
    from src.pipeline import align_imported_audio_words_to_clip, render_selected

    orig_words = [
        WordToken(word="Original", start=20.2, end=20.8),
        WordToken(word="speech", start=21.0, end=21.6),
    ]
    clip = ClipCandidate(
        clip_id="clip-01",
        start=20.0,
        end=35.0,
        words=orig_words,
        transcript_text="Original speech",
        start_word_idx=4,
        end_word_idx=5,
    )
    vo_words = [
        WordToken(word="New", start=0.5, end=1.0),
        WordToken(word="voice", start=1.2, end=1.8),
        WordToken(word="ending", start=14.5, end=16.0),  # Clamped at clip.end=35.0
        WordToken(word="overflow", start=15.5, end=17.0),  # Past clip.end -> excluded
    ]

    aligned = align_imported_audio_words_to_clip(
        clip,
        vo_words,
        "/tmp/narration.wav",
        audio_mode="mix",
        audio_volume=1.35,
    )
    assert aligned.custom_audio_path == "/tmp/narration.wav"
    assert aligned.custom_audio_name == "narration.wav"
    assert aligned.custom_audio_mode == "mix"
    assert aligned.custom_audio_volume == 1.35
    assert aligned.original_words == orig_words
    assert aligned.custom_audio_words == vo_words
    assert aligned.start_word_idx == 0
    assert aligned.end_word_idx == 2
    assert aligned.transcript_text == "New voice ending"
    assert aligned.words[0].start == pytest.approx(20.5)
    assert aligned.words[0].end == pytest.approx(21.0)
    assert aligned.words[2].start == pytest.approx(34.5)
    assert aligned.words[2].end == pytest.approx(35.0)

    # Re-aligning with second audio preserves original_words and handles empty words cleanly.
    realigned = align_imported_audio_words_to_clip(
        aligned,
        [],
        "/tmp/instrumental.mp3",
        audio_name="Beat.mp3",
        audio_mode="replace",
        audio_volume=0.8,
    )
    assert realigned.original_words == orig_words
    assert realigned.custom_audio_name == "Beat.mp3"
    assert realigned.custom_audio_words == []
    assert realigned.words == []
    assert realigned.start_word_idx is None
    assert realigned.end_word_idx is None
    assert realigned.transcript_text == ""

    # Remote section-downloaded render_selected shifts [clip.start, clip.end] -> [0, clip_dur]
    settings = AppSettings(
        _env_file=None,
        groq_api_key="test-groq",
        paths=PathsConfig(final=tmp_path / "final", clips=tmp_path / "clips", raw=tmp_path / "raw"),
    )
    analysis = AnalyzeResult(
        job_id="job-vo",
        source_url="https://youtube.com/watch?v=vo123",
        audio_path=str(tmp_path / "a.mp3"),
        duration_sec=60.0,
        transcript=Transcript(words=orig_words, duration_sec=60.0),
        candidates=[aligned],
        has_voice=False,
        curation_mode="multimodal_vision",
    )
    vision_stub = VisionProbeResult(
        source_path="section.mp4",
        source_width=1920,
        source_height=1080,
        duration_sec=15.0,
        pipe_width=320,
        pipe_height=180,
        sample_fps=2.5,
        shots=[ShotInterval(shot_index=0, start=0.0, end=15.0)],
        frames=[],
    )
    captured: list[RenderRequest] = []

    def fake_dl(url: str, s: float, e: float, out_path: Path, **_: object) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"mp4")
        return out_path

    def fake_render(req: RenderRequest, **_: object) -> RenderResult:
        captured.append(req)
        return RenderResult(
            job_id=req.job_id,
            clip_id=req.clip.clip_id,
            output_path=req.output_path,
            duration_sec=15.0,
            encoder_used="libx264",
        )

    with (
        patch("src.pipeline.download_clip_section", side_effect=fake_dl),
        patch("src.pipeline.probe_video_vision", return_value=vision_stub),
        patch("src.pipeline.render_clip", side_effect=fake_render),
    ):
        render_selected(
            analysis,
            settings=settings,
            custom_audio_mode="replace",
            custom_audio_volume=1.6,
        )

    assert len(captured) == 1
    req = captured[0]
    assert req.custom_audio_path == "/tmp/narration.wav"
    assert req.custom_audio_name == "narration.wav"
    assert req.custom_audio_mode == "replace"
    assert req.custom_audio_volume == 1.6
    assert req.words[0].start == pytest.approx(0.5)
    assert req.words[0].end == pytest.approx(1.0)
    assert req.words[2].start == pytest.approx(14.5)
    assert req.words[2].end == pytest.approx(15.0)


