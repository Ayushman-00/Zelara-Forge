"""Immutable Pydantic v2 domain contracts for Zelara Forge.

All timeline timestamps across upstream analysis, transcription, jump-cut
intervals, B-roll cues, and layout keyframes are expressed in **source-clip
time** (seconds relative to the extracted source media). Conversion from source
time to post-jump-cut output time happens deterministically inside the renderer.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _FrozenContract(BaseModel):
    """Base model enforcing immutability across pipeline contracts."""

    model_config = ConfigDict(frozen=True)


class _TimeInterval(_FrozenContract):
    """Base contract for non-negative intervals in source-clip time."""

    start: float = Field(ge=0.0, description="Start timestamp in source-clip seconds.")
    end: float = Field(ge=0.0, description="End timestamp in source-clip seconds.")

    @model_validator(mode="after")
    def _validate_bounds(self) -> _TimeInterval:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        """Return interval duration in seconds."""
        return self.end - self.start


class WordToken(_TimeInterval):
    """Single transcribed word with source-clip timestamps."""

    word: str
    probability: float | None = Field(default=None, ge=0.0, le=1.0)


class TranscriptSegment(_TimeInterval):
    """Transcript phrase/sentence segment in source-clip time."""

    id: int | None = None
    text: str
    words: list[WordToken] = Field(default_factory=list)


class Transcript(_FrozenContract):
    """Complete source-clip transcript with segment and word-level timing."""

    source_id: str = ""
    language: str = "en"
    duration_sec: float = Field(default=0.0, ge=0.0)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    words: list[WordToken] = Field(default_factory=list)
    text: str = ""


class HeatmapPeak(_TimeInterval):
    """YouTube Most-Replayed heatmap peak in source-clip time."""

    intensity: float = Field(ge=0.0, le=1.0)


class VocalPeak(_TimeInterval):
    """Vocal energy / excitement peak extracted from 16kHz audio in source-clip time."""

    energy: float = Field(ge=0.0, le=1.0)
    rms_db: float | None = None


class ViralityBreakdown(_FrozenContract):
    """Virality scoring breakdown supporting 4-dim (0-25) and legacy 5-dim (0-100) callers."""

    hook: int = Field(ge=0, le=100)
    flow: int = Field(ge=0, le=100)
    engagement: int = Field(default=0, ge=0, le=100)
    value: int = Field(default=0, ge=0, le=100)
    trend: int = Field(default=0, ge=0, le=100)
    emotion: int = Field(default=0, ge=0, le=100)
    shareability: int = Field(default=0, ge=0, le=100)
    composite: float = Field(default=0.0, ge=0.0, le=100.0)
    rationale: str = ""


class BRollCue(_TimeInterval):
    """Stock B-roll overlay cue anchored in source-clip time."""

    query: str
    asset_path: str | None = None
    asset_url: str | None = None
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)


class KeepInterval(_TimeInterval):
    """Non-silent interval to retain during jump-cut trimming (source-clip time)."""


AspectRatio = Literal["9:16", "1:1", "4:5", "16:9"]
ApiMode = Literal["groq", "gemini", "both"]
ExportQuality = Literal["1080p30", "1080p60", "4k30"]
CustomAudioMode = Literal["replace", "mix"]
MultimodalMode = Literal["auto", "always", "off"]
CurationMode = Literal["speech", "multimodal_vision", "visual_motion", "imported_audio"]
SourceAudioKind = Literal["speech", "non_speech_audio", "voiceless"]
VisionCurationMode = Literal["auto", "offline_motion", "gemini_vision"]
ResolvedCurationMode = Literal["speech_groq", "offline_motion", "gemini_vision"]
MasteringMode = Literal["fast", "broadcast"]
SignalKind = Literal[
    "heatmap",
    "vocal_peak",
    "motion_burst",
    "shot_density",
    "face_expression",
    "vision_ai",
]


def _normalize_string_tuple(value: object) -> tuple[str, ...]:
    """Normalize a sequence of strings into a clean immutable tuple."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError("Expected a sequence of strings, not a bare string.")
    if not isinstance(value, (list, tuple, set)):
        raise TypeError(f"Expected a sequence of strings, got {type(value).__name__}")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError("Sequence entries must be strings.")
        normalized = " ".join(item.split())
        if normalized:
            cleaned.append(normalized)
    return tuple(cleaned)


class ClipCandidate(_TimeInterval):
    """Proposed and scored Short clip candidate in source-clip time."""

    clip_id: str
    start_word_idx: int | None = Field(default=None, ge=0)
    end_word_idx: int | None = Field(default=None, ge=0)
    hook_line: str = ""
    hook_banner: str = ""
    hook_type: str = ""
    payoff_type: str = ""
    title: str = ""
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    emphasis_words: list[str] = Field(default_factory=list)
    virality_score: float = Field(default=0.0, ge=0.0, le=100.0)
    breakdown: ViralityBreakdown | None = None
    broll_cues: list[BRollCue] = Field(default_factory=list)
    keep_intervals: list[KeepInterval] = Field(default_factory=list)
    transcript_text: str = ""
    words: list[WordToken] = Field(default_factory=list)
    aspect_ratio: AspectRatio = "9:16"
    retention_background: str | None = None
    punch_zoom_enabled: bool = False
    profanity_bleep_enabled: bool = False
    micro_sfx_enabled: bool = False
    color_polish_enabled: bool = False
    progress_bar_enabled: bool = False
    seamless_loop_enabled: bool = False
    export_quality: ExportQuality = "1080p30"
    hook_variants: tuple[dict[str, str], ...] = ()
    translated_language: str | None = None
    original_words: list[WordToken] = Field(default_factory=list)
    original_title: str | None = None
    original_hook_banner: str | None = None
    cover_image_path: str | None = None
    custom_audio_path: str | None = None
    custom_audio_name: str | None = None
    custom_audio_mode: CustomAudioMode = "replace"
    custom_audio_volume: float = Field(default=1.0, ge=0.0, le=2.0)
    custom_audio_words: list[WordToken] = Field(default_factory=list)
    curation_mode: CurationMode = "speech"
    resolved_curation_mode: ResolvedCurationMode | None = None
    signals_used: tuple[str, ...] = ()
    signal_evidence: str | None = None
    is_manual: bool = False

    @field_validator("signals_used", mode="before")
    @classmethod
    def _normalize_signals_used(cls, value: object) -> tuple[str, ...]:
        return _normalize_string_tuple(value)

    @model_validator(mode="after")
    def _validate_word_indices(self) -> ClipCandidate:
        if (
            self.start_word_idx is not None
            and self.end_word_idx is not None
            and self.end_word_idx < self.start_word_idx
        ):
            raise ValueError(
                f"end_word_idx ({self.end_word_idx}) must be >= "
                f"start_word_idx ({self.start_word_idx})"
            )
        return self


LayoutClassifierMode = Literal[
    "single_crop",
    "active_speaker_cut",
    "split_vertical_2speaker",
    "screenshare_pip",
    "retention_split",
    "fit_blur_bg",
]


class LayoutRegion(_FrozenContract):
    """Normalized and pixel crop region mapped onto the vertical target canvas."""

    role: Literal["primary", "top_speaker", "bottom_speaker", "background", "pip_face"]
    speaker_id: int | None = Field(default=None, ge=0)
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)
    src_x: int = Field(ge=0)
    src_y: int = Field(ge=0)
    src_w: int = Field(gt=0)
    src_h: int = Field(gt=0)
    dst_x: int = Field(ge=0)
    dst_y: int = Field(ge=0)
    dst_w: int = Field(gt=0)
    dst_h: int = Field(gt=0)


class SplitScreenMetadata(_FrozenContract):
    """Vertical 2-speaker split-screen framing metadata (top and bottom speaker crops)."""

    top_region: LayoutRegion
    bottom_region: LayoutRegion
    speaker_separation: float = Field(ge=0.0, le=1.0)
    co_active: bool = False
    filter_complex: str = ""


class ScreensharePiPMetadata(_FrozenContract):
    """Screenshare + corner talking-head picture-in-picture framing metadata."""

    background_region: LayoutRegion
    face_region: LayoutRegion
    corner: Literal["top_left", "top_right", "bottom_left", "bottom_right"]
    filter_complex: str = ""


class ShotLayoutSegment(_TimeInterval):
    """Per-shot 4-mode layout classification and metadata in source-clip time."""

    shot_index: int = Field(default=0, ge=0)
    layout_mode: LayoutClassifierMode
    speaker_count: int = Field(default=0, ge=0)
    active_speaker_ids: list[int] = Field(default_factory=list)
    regions: list[LayoutRegion] = Field(default_factory=list)
    split_metadata: SplitScreenMetadata | None = None
    pip_metadata: ScreensharePiPMetadata | None = None
    filter_complex: str = ""


class LayoutKeyframe(_FrozenContract):
    """Active-speaker / framing keyframe emitted in source-clip time."""

    timestamp: float = Field(ge=0.0, description="Timestamp in source-clip seconds.")
    center_x: float = Field(default=0.5, ge=0.0, le=1.0)
    center_y: float = Field(default=0.5, ge=0.0, le=1.0)
    mode: Literal["single", "split", "wide", "center", "retention_split", "fit_blur_bg"] = "single"
    crop_x: int | None = Field(default=None, ge=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    shot_index: int | None = Field(default=None, ge=0)
    speaker_id: int | None = Field(default=None, ge=0)
    layout_mode: LayoutClassifierMode | None = None


class LayoutPlan(_FrozenContract):
    """Vertical framing trajectory across a clip."""

    clip_id: str = ""
    source_width: int = Field(default=1920, gt=0)
    source_height: int = Field(default=1080, gt=0)
    target_width: int = Field(default=1080, gt=0)
    target_height: int = Field(default=1920, gt=0)
    aspect_ratio: AspectRatio = "9:16"
    mode: Literal["single", "split", "wide", "center", "auto", "retention_split", "fit_blur_bg"] = (
        "auto"
    )
    keyframes: list[LayoutKeyframe] = Field(default_factory=list)
    layout_mode: LayoutClassifierMode | None = None
    retention_background: str | None = None
    scaled_width: int | None = Field(default=None, gt=0)
    crop_width: int | None = Field(default=None, gt=0)
    segments: list[ShotLayoutSegment] = Field(default_factory=list)
    split_metadata: SplitScreenMetadata | None = None
    pip_metadata: ScreensharePiPMetadata | None = None


class BrandKit(_FrozenContract):
    """Visual caption, hook banner, and audio styling configuration."""

    name: str = "default"
    font_name: str = "Montserrat-ExtraBold"
    font_dir: str = "assets/fonts"
    font_size: int = Field(default=74, gt=0)
    primary_color: str = "&H00FFFFFF"
    highlight_color: str = "&H0000FFFF"
    outline_color: str = "&H00000000"
    outline_width: int = Field(default=5, ge=0)
    shadow: int = Field(default=2, ge=0)
    margin_v: int = Field(default=420, ge=0)
    margin_l: int = Field(default=60, ge=0)
    margin_r: int = Field(default=60, ge=0)
    captions_enabled: bool = True
    hook_banner_enabled: bool = True
    hook_font_size: int = Field(default=64, gt=0)
    hook_margin_v: int = Field(default=220, ge=0)
    hook_duration_sec: float = Field(default=2.5, gt=0.0)
    music_track: str | None = None
    music_volume: float = Field(default=0.22, ge=0.0, le=1.0)
    border_style: int = Field(default=1, ge=1, le=3)
    back_color: str = "&H80000000"
    bold: bool = True
    uppercase: bool = True
    hook_border_style: int = Field(default=3, ge=1, le=3)
    hook_back_color: str = "&H80000000"
    watermark_text: str | None = None
    watermark_path: str | None = None
    watermark_opacity: float = Field(default=0.75, ge=0.0, le=1.0)
    intro_clip: str | None = None
    outro_clip: str | None = None
    custom_vocabulary: tuple[str, ...] = ()

    @field_validator("custom_vocabulary", mode="before")
    @classmethod
    def _normalize_custom_vocabulary(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, bytes, bytearray)):
            raise TypeError("custom_vocabulary must be a sequence of strings, not a bare string.")
        if not isinstance(value, (list, tuple, set)):
            raise TypeError(
                f"custom_vocabulary must be a sequence of strings, got {type(value).__name__}"
            )
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise TypeError("custom_vocabulary entries must be strings.")
            normalized = " ".join(item.split())
            if normalized:
                cleaned.append(normalized)
        return tuple(cleaned)


class AnalyzeResult(_FrozenContract):
    """Output of the audio-first analysis stage before section video download."""

    job_id: str
    source_url: str = ""
    source_path: str = ""
    audio_path: str
    title: str = ""
    duration_sec: float = Field(default=0.0, ge=0.0)
    analyze_start_sec: float | None = Field(default=None, ge=0.0)
    analyze_end_sec: float | None = Field(default=None, ge=0.0)
    analyzed_duration_sec: float | None = Field(default=None, ge=0.0)
    transcript: Transcript
    heatmap_peaks: list[HeatmapPeak] = Field(default_factory=list)
    vocal_peaks: list[VocalPeak] = Field(default_factory=list)
    candidates: list[ClipCandidate] = Field(default_factory=list)
    has_voice: bool = True
    curation_mode: CurationMode = "speech"
    source_audio_kind: SourceAudioKind = "speech"
    vision_curation_mode: VisionCurationMode = "auto"
    resolved_curation_mode: ResolvedCurationMode | None = None
    collection: str = "default"
    imported_audio_path: str | None = None
    imported_audio_duration_sec: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_analysis_window(self) -> AnalyzeResult:
        if (
            self.analyze_start_sec is not None
            and self.analyze_end_sec is not None
            and self.analyze_end_sec < self.analyze_start_sec
        ):
            raise ValueError(
                f"analyze_end_sec ({self.analyze_end_sec}) must be >= "
                f"analyze_start_sec ({self.analyze_start_sec})"
            )
        return self


class RenderRequest(_FrozenContract):
    """Input payload for single-pass FFmpeg Short rendering."""

    job_id: str
    source_url: str = ""
    source_path: str = ""
    clip: ClipCandidate
    words: list[WordToken] = Field(default_factory=list)
    keep_intervals: list[KeepInterval] = Field(default_factory=list)
    layout_plan: LayoutPlan | None = None
    broll_cues: list[BRollCue] = Field(default_factory=list)
    brand_kit: BrandKit = Field(default_factory=BrandKit)
    output_path: str = ""
    fps: int = Field(default=30, gt=0)
    jump_cuts_enabled: bool = True
    burn_captions: bool = True
    aspect_ratio: AspectRatio = "9:16"
    retention_background: str | None = None
    punch_zoom_enabled: bool = False
    profanity_bleep_enabled: bool = False
    micro_sfx_enabled: bool = False
    color_polish_enabled: bool = False
    progress_bar_enabled: bool = False
    seamless_loop_enabled: bool = False
    export_quality: ExportQuality = "1080p30"
    custom_audio_path: str | None = None
    custom_audio_name: str | None = None
    custom_audio_mode: CustomAudioMode = "replace"
    custom_audio_volume: float = Field(default=1.0, ge=0.0, le=2.0)
    collection: str = "default"


class RenderResult(_FrozenContract):
    """Output metadata produced by single-pass FFmpeg rendering."""

    job_id: str
    clip_id: str
    output_path: str
    duration_sec: float = Field(ge=0.0)
    encoder_used: str
    captions_path: str | None = None
    cover_image_path: str | None = None
    render_time_sec: float = Field(default=0.0, ge=0.0)
    file_size_bytes: int = Field(default=0, ge=0)
    quality_warnings: tuple[str, ...] = ()
    collection: str = "default"
    audio_duration_sec: float | None = Field(default=None, ge=0.0)
    video_duration_sec: float | None = Field(default=None, ge=0.0)
    av_duration_delta_sec: float | None = None

    @field_validator("quality_warnings", mode="before")
    @classmethod
    def _normalize_quality_warnings(cls, value: object) -> tuple[str, ...]:
        return _normalize_string_tuple(value)


__all__ = [
    "AnalyzeResult",
    "ApiMode",
    "AspectRatio",
    "BRollCue",
    "BrandKit",
    "ClipCandidate",
    "CurationMode",
    "CustomAudioMode",
    "ExportQuality",
    "HeatmapPeak",
    "KeepInterval",
    "LayoutClassifierMode",
    "LayoutKeyframe",
    "LayoutPlan",
    "LayoutRegion",
    "MasteringMode",
    "MultimodalMode",
    "RenderRequest",
    "RenderResult",
    "ResolvedCurationMode",
    "ScreensharePiPMetadata",
    "ShotLayoutSegment",
    "SignalKind",
    "SourceAudioKind",
    "SplitScreenMetadata",
    "Transcript",
    "TranscriptSegment",
    "ViralityBreakdown",
    "VisionCurationMode",
    "VocalPeak",
    "WordToken",
]
