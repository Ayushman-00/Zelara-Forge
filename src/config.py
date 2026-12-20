"""Configuration schemas and YAML + .env loader using Pydantic Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.contracts import MasteringMode, MultimodalMode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class _FrozenConfig(BaseModel):
    """Immutable sub-configuration section."""

    model_config = ConfigDict(frozen=True)


class PathsConfig(_FrozenConfig):
    """Filesystem directory layout for pipeline artifacts and credentials."""

    downloads: Path = Path("downloads")
    raw: Path = Path("raw")
    output: Path = Path("output")
    library: Path = Path("library")
    clips: Path = Path("output/clips")
    final: Path = Path("output/final")
    logs: Path = Path("output/logs")
    music: Path = Path("music")
    credentials: Path = Path("credentials")
    fonts: Path = Path("assets/fonts")
    backgrounds: Path = Path("backgrounds")


class IngestConfig(_FrozenConfig):
    """Audio-first ingestion and section-download settings."""

    audio_sample_rate: int = Field(default=16000, gt=0)
    audio_channels: int = Field(default=1, ge=1, le=2)
    audio_bitrate: str = "32k"
    audio_format: Literal["mp3"] = "mp3"
    chunk_max_mb: float = Field(default=22.0, gt=0.0, le=25.0)
    chunk_max_minutes: float = Field(default=90.0, gt=0.0)
    silence_noise_db: float = -30.0
    silence_min_duration_sec: float = Field(default=0.4, gt=0.0)
    section_video_format: str = "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]"
    cookies_file: str | None = None
    cookies_from_browser: str | None = None

    @field_validator("cookies_file", "cookies_from_browser", mode="before")
    @classmethod
    def _normalize_optional_cookie_str(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, Path):
            cleaned = str(value).strip()
            return cleaned or None
        if not isinstance(value, str):
            raise TypeError("Cookie setting must be a string or None.")
        cleaned = value.strip()
        return cleaned or None


def _validate_positive_int_or_auto(value: Any, *, field_label: str) -> int | Literal["auto"]:
    """Validate a setting that accepts an integer >= 1 or the literal ``'auto'``."""
    if isinstance(value, bool):
        raise ValueError(f"{field_label} must be an integer >= 1 or 'auto', not bool.")
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned == "auto":
            return "auto"
        raise ValueError(f"Unsupported {field_label} value {value!r}; expected 'auto' or int >= 1.")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"{field_label} must be >= 1, got {value}")
        return value
    raise TypeError(f"{field_label} must be int >= 1 or 'auto', got {type(value).__name__}")


def _normalize_custom_vocabulary(value: Any) -> tuple[str, ...]:
    """Normalize a sequence of custom vocabulary terms into a clean immutable tuple."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError("custom_vocabulary must be a list/tuple of strings, not a bare string.")
    if not isinstance(value, (list, tuple, set)):
        raise TypeError(
            f"custom_vocabulary must be a list/tuple of strings, got {type(value).__name__}"
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError("custom_vocabulary entries must be strings.")
        normalized = " ".join(item.split())
        if normalized:
            cleaned.append(normalized)
    return tuple(cleaned)


class TranscriptionConfig(_FrozenConfig):
    """Cloud transcription settings (strictly Groq whisper-large-v3-turbo)."""

    provider: Literal["groq"] = "groq"
    model: Literal["whisper-large-v3-turbo"] = "whisper-large-v3-turbo"
    response_format: Literal["verbose_json"] = "verbose_json"
    timestamp_granularities: list[str] = Field(default_factory=lambda: ["word", "segment"])
    language: str | None = None
    custom_vocabulary: tuple[str, ...] = ()

    @field_validator("custom_vocabulary", mode="before")
    @classmethod
    def _validate_custom_vocabulary(cls, value: Any) -> tuple[str, ...]:
        return _normalize_custom_vocabulary(value)


class ScoringWeightsConfig(_FrozenConfig):
    """Composite virality dimension weights."""

    hook: float = Field(default=0.30, ge=0.0, le=1.0)
    flow: float = Field(default=0.20, ge=0.0, le=1.0)
    engagement: float = Field(default=0.20, ge=0.0, le=1.0)
    value: float = Field(default=0.15, ge=0.0, le=1.0)
    trend: float = Field(default=0.15, ge=0.0, le=1.0)


class LLMConfig(_FrozenConfig):
    """Highlight/virality LLM configuration (no silent provider fallbacks)."""

    provider: Literal["groq", "gemini"] = "groq"
    model: str = "openai/gpt-oss-120b"
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    tpm_limit: int = Field(default=8000, gt=0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_completion_tokens: int = Field(default=2048, gt=0)

    @model_validator(mode="after")
    def _validate_provider_model(self) -> LLMConfig:
        if self.provider == "groq" and self.model != "openai/gpt-oss-120b":
            raise ValueError(
                "Groq LLM provider must use 'openai/gpt-oss-120b' (no fallback models)."
            )
        if self.provider == "gemini":
            cleaned = self.model.strip()
            if not cleaned or cleaned == "openai/gpt-oss-120b" or "2.5-flash" in cleaned:
                raise ValueError(
                    "When llm.provider is 'gemini', llm.model must specify a supported BYOK "
                    "Gemini model."
                )
        return self


class AudioConfig(_FrozenConfig):
    """Single-pass audio mastering mode configuration."""

    mastering_mode: MasteringMode = "fast"


class MultimodalConfig(_FrozenConfig):
    """Multimodal visual curation settings for voiceless or vision-first videos."""

    enabled: bool = True
    provider: Literal["gemini"] = "gemini"
    vision_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias=AliasChoices("vision_model", "model"),
    )
    mode: MultimodalMode = "auto"
    rpm_limit: int | Literal["auto"] = "auto"
    max_requests_per_video: int = Field(default=2, ge=1, le=10)
    max_keyframes: int = Field(default=16, ge=4, le=48)
    frame_width: int = Field(default=320, ge=160, le=640)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, gt=0)
    min_speech_words: int = Field(default=4, ge=0)

    @property
    def model(self) -> str:
        """Backward-compatible alias returning ``vision_model``."""
        return self.vision_model

    def effective_rpm_limit(self) -> int:
        """Resolve ``rpm_limit`` ('auto' -> 12 for flash-lite, 4 for 3.8-flash, 10 otherwise)."""
        if isinstance(self.rpm_limit, int):
            return self.rpm_limit
        lowered = self.vision_model.lower()
        if "flash-lite" in lowered:
            return 12
        if "3.8-flash" in lowered:
            return 4
        return 10

    @field_validator("rpm_limit", mode="before")
    @classmethod
    def _validate_rpm_limit(cls, value: Any) -> int | Literal["auto"]:
        return _validate_positive_int_or_auto(value, field_label="multimodal.rpm_limit")

    @field_validator(
        "max_requests_per_video",
        "max_keyframes",
        "frame_width",
        "temperature",
        "max_output_tokens",
        "min_speech_words",
        mode="before",
    )
    @classmethod
    def _reject_bool_numbers(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Numeric multimodal config value must not be a boolean.")
        return value

    @field_validator("vision_model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        if not isinstance(value, str):
            raise TypeError("multimodal.vision_model must be a string.")
        cleaned = value.strip()
        if not cleaned or "2.5-flash" in cleaned.lower():
            raise ValueError(
                "multimodal.vision_model must specify a non-empty supported Gemini "
                "multimodal model."
            )
        return cleaned


class HighlightConfig(_FrozenConfig):
    """Highlight selection and jump-cut sensitivity settings."""

    max_candidates: int | Literal["auto"] = 10
    top_candidates: int | Literal["auto"] = 5
    min_duration_sec: float = Field(default=20.0, gt=0.0)
    max_duration_sec: float = Field(default=75.0, gt=0.0)
    min_candidate_separation_sec: float = Field(default=20.0, ge=0.0)
    llm_weight: float = Field(default=0.60, ge=0.0, le=1.0)
    weights: ScoringWeightsConfig = Field(default_factory=ScoringWeightsConfig)
    jump_cuts_enabled: bool = True
    jump_cut_padding_sec: float = Field(default=0.12, ge=0.0)
    jump_cut_min_silence_sec: float = Field(default=0.50, gt=0.0)

    @field_validator("max_candidates", mode="before")
    @classmethod
    def _validate_max_candidates(cls, value: Any) -> int | Literal["auto"]:
        return _validate_positive_int_or_auto(value, field_label="highlight.max_candidates")

    @field_validator("top_candidates", mode="before")
    @classmethod
    def _validate_top_candidates(cls, value: Any) -> int | Literal["auto"]:
        return _validate_positive_int_or_auto(value, field_label="highlight.top_candidates")


class TrackingConfig(_FrozenConfig):
    """Low-CPU 320px @ 2.5 FPS MediaPipe face tracking settings."""

    pipe_width: int = Field(default=320, gt=0)
    sample_fps: float = Field(default=2.5, gt=0.0)
    smoothing_alpha: float = Field(default=0.25, gt=0.0, le=1.0)
    split_screen_threshold: float = Field(default=0.35, ge=0.0, le=1.0)


class RenderConfig(_FrozenConfig):
    """Single-pass FFmpeg render and audio mastering settings."""

    target_width: int = Field(default=1080, gt=0)
    target_height: int = Field(default=1920, gt=0)
    fps: int = Field(default=30, gt=0)
    crf: int = Field(default=21, ge=0, le=51)
    cpu_preset: str = "veryfast"
    cpu_threads: int = Field(default=4, gt=0)
    filter_threads: int = Field(default=2, gt=0)
    max_parallel_jobs: int | Literal["auto"] = "auto"
    music_volume: float = Field(default=0.22, ge=0.0, le=1.0)
    duck_threshold: float = Field(default=0.03, gt=0.0, le=1.0)
    duck_ratio: float = Field(default=6.0, ge=1.0)

    @field_validator("max_parallel_jobs", mode="before")
    @classmethod
    def _validate_max_parallel_jobs(cls, value: Any) -> int | Literal["auto"]:
        return _validate_positive_int_or_auto(value, field_label="render.max_parallel_jobs")


class CaptionsConfig(_FrozenConfig):
    """ASS word-pop caption and hook banner defaults."""

    enabled: bool = True
    font_name: str = "Montserrat-ExtraBold"
    font_size: int = Field(default=74, gt=0)
    margin_v: int = Field(default=420, ge=0)
    margin_l: int = Field(default=60, ge=0)
    margin_r: int = Field(default=60, ge=0)
    outline_width: int = Field(default=5, ge=0)
    shadow: int = Field(default=2, ge=0)
    primary_color: str = "&H00FFFFFF"
    highlight_color: str = "&H0000FFFF"
    hook_banner_enabled: bool = True
    hook_font_size: int = Field(default=64, gt=0)
    hook_margin_v: int = Field(default=220, ge=0)
    hook_duration_sec: float = Field(default=2.5, gt=0.0)


class BRollConfig(_FrozenConfig):
    """Stock B-roll search, caching, and cue defaults (Pixabay Video API)."""

    provider: Literal["pixabay"] = "pixabay"
    enabled: bool = True
    orientation: Literal["portrait", "landscape", "square"] = "portrait"
    cache_dir: Path = Path("downloads/broll")
    cache_ttl_sec: int = Field(default=86400, ge=86400)
    max_cues_per_clip: int = Field(default=2, ge=0)
    min_duration_sec: float = Field(default=2.0, gt=0.0)
    max_duration_sec: float = Field(default=5.0, gt=0.0)
    default_opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    per_page: int = Field(default=5, ge=1, le=200)
    timeout_sec: float = Field(default=15.0, gt=0.0)


class UploadConfig(_FrozenConfig):
    """YouTube upload metadata defaults."""

    platform: Literal["youtube"] = "youtube"
    category_id: str = "22"
    privacy_status: Literal["private", "public", "unlisted"] = "private"
    made_for_kids: bool = False


class ServerConfig(_FrozenConfig):
    """FastAPI server bind settings."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class AppSettings(BaseSettings):
    """Root settings combining config/config.yaml with .env secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        frozen=True,
        populate_by_name=True,
    )

    groq_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("groq_api_key", "GROQ_API_KEY"),
    )
    pixabay_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("pixabay_api_key", "PIXABAY_API_KEY"),
    )
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("gemini_api_key", "GEMINI_API_KEY"),
    )

    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    multimodal: MultimodalConfig = Field(default_factory=MultimodalConfig)
    highlight: HighlightConfig = Field(default_factory=HighlightConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    captions: CaptionsConfig = Field(default_factory=CaptionsConfig)
    broll: BRollConfig = Field(default_factory=BRollConfig)
    upload: UploadConfig = Field(default_factory=UploadConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def require_groq_api_key(self) -> str:
        """Return GROQ_API_KEY or fail loudly if unset."""
        key = self.groq_api_key.strip()
        if not key:
            raise ValueError("GROQ_API_KEY is required but not configured.")
        return key

    def require_llm_api_key(self) -> str:
        """Return the API key required by the configured LLM provider without fallbacks."""
        if self.llm.provider == "groq":
            return self.require_groq_api_key()
        key = self.gemini_api_key.strip()
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is required when llm.provider is set to 'gemini'."
            )
        return key

    def resolve_path(self, path: Path) -> Path:
        """Resolve a configured relative path against the repository root."""
        return path if path.is_absolute() else PROJECT_ROOT / path

    def ensure_directories(self) -> None:
        """Create configured working directories on disk."""
        for attr in (
            "downloads",
            "raw",
            "output",
            "library",
            "clips",
            "final",
            "logs",
            "music",
            "credentials",
            "fonts",
            "backgrounds",
        ):
            target = self.resolve_path(getattr(self.paths, attr))
            target.mkdir(parents=True, exist_ok=True)


def load_settings(
    config_path: Path | str | None = None,
    env_file: Path | str | None = None,
) -> AppSettings:
    """Load pipeline settings from YAML configuration and .env/environment variables.

    Environment variables and ``.env`` entries override YAML values.
    """
    yaml_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if config_path is not None and not yaml_path.is_file():
        raise FileNotFoundError(f"Config file not found: {yaml_path}")

    yaml_data: dict[str, Any] = {}
    if yaml_path.is_file():
        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            yaml_data = loaded

    resolved_env: Path | None
    if env_file is not None:
        resolved_env = Path(env_file)
    elif DEFAULT_ENV_PATH.is_file():
        resolved_env = DEFAULT_ENV_PATH
    else:
        resolved_env = None

    env_only = AppSettings(_env_file=resolved_env)
    merged = dict(yaml_data)
    for field_name in env_only.model_fields_set:
        merged[field_name] = getattr(env_only, field_name)

    return AppSettings.model_validate(merged)


__all__ = [
    "AppSettings",
    "AudioConfig",
    "BRollConfig",
    "CaptionsConfig",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_ENV_PATH",
    "HighlightConfig",
    "IngestConfig",
    "LLMConfig",
    "MultimodalConfig",
    "PROJECT_ROOT",
    "PathsConfig",
    "RenderConfig",
    "ScoringWeightsConfig",
    "ServerConfig",
    "TrackingConfig",
    "TranscriptionConfig",
    "UploadConfig",
    "load_settings",
]
