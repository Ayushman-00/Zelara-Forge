"""End-to-end Zelara Forge pipeline orchestration.

Stage 1 (``analyze``): audio-first 16kHz MP3 ingestion, Groq transcription,
and LLM story-arc highlight curation without downloading source 1080p video.

Stage 2 (``render_selected``): lazy per-clip section download (only when
``source_path`` is not already local), 320px @ 2.5 FPS vision probing +
reframing, Pixabay B-roll resolution, jump-cut detection, and single-pass
FFmpeg rendering.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from pydantic import ValidationError

import src.ingest as _ingest_module
from src.api_router import (
    ApiMode,
    normalize_api_mode,
    resolve_llm_provider,
    resolve_stt_backend,
)
from src.ass_builder import load_brand_preset
from src.broll import resolve_broll_cues
from src.config import AppSettings, load_settings
from src.contracts import (
    AnalyzeResult,
    AspectRatio,
    BrandKit,
    BRollCue,
    ClipCandidate,
    CurationMode,
    CustomAudioMode,
    ExportQuality,
    KeepInterval,
    MultimodalMode,
    RenderRequest,
    RenderResult,
    ResolvedCurationMode,
    SourceAudioKind,
    Transcript,
    VisionCurationMode,
    WordToken,
)
from src.curator import compute_target_clip_count, curate_highlights
from src.hw_encoder import EncoderSelection
from src.ingest import (
    download_clip_section,
    fetch_audio_and_signals,
    fetch_visual_analysis_proxy,
)
from src.jumpcut import detect_keep_intervals
from src.llm.base import LLMConfigError
from src.llm.gemini_rest import transcribe_audio_gemini
from src.reframer import build_layout_plan
from src.renderer import render_clip
from src.transcribe import probe_audio_info, transcribe_audio, transcribe_imported_audio
from src.translator import LANGUAGE_WHISPER_CODES, transliterate_transcript_to_hinglish
from src.vision_probe import VisionProbeResult, probe_video_vision

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_UNSET_ARG = object()
_VISION_CACHE_SCHEMA_VERSION = 1
_VALID_VISION_CURATION_MODES: frozenset[str] = frozenset(
    {"auto", "offline_motion", "gemini_vision"}
)
_VALID_SOURCE_AUDIO_KINDS: frozenset[str] = frozenset(
    {"speech", "non_speech_audio", "voiceless"}
)


def _sanitize_id(raw: str, default: str = "item") -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw).strip("._-")
    return cleaned[:80] or default


def _normalize_collection(collection: str | None) -> str:
    cleaned = (collection or "").strip()
    return cleaned or "default"


def compute_vision_cache_key(section_hash: str, start: float, end: float) -> str:
    """Return a deterministic SHA-256 cache key for a clip's ``VisionProbeResult``."""
    payload = f"{section_hash}|{round(float(start), 2):.2f}|{round(float(end), 2):.2f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _compute_section_hash(
    source_url: str,
    local_source_path: Path | None,
    start: float,
    end: float,
) -> str:
    """Compute a deterministic hash identifying a clip section (local file or remote URL)."""
    if local_source_path is not None and local_source_path.is_file():
        resolved = local_source_path.resolve()
        try:
            st = resolved.stat()
            sig = f"local|{resolved}|{st.st_size}|{st.st_mtime_ns}"
        except OSError:
            sig = f"local|{resolved}"
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:32]

    helper = getattr(_ingest_module, "compute_section_cache_key", None)
    if callable(helper):
        try:
            key = helper(source_url, round(float(start), 2), round(float(end), 2))
            if isinstance(key, str) and key.strip():
                return key.strip()
        except Exception:
            pass
    sig = f"url|{source_url.strip()}|{round(float(start), 2):.2f}|{round(float(end), 2):.2f}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:32]


def _load_cached_vision_probe(
    cache_file: Path,
    expected_section_hash: str,
) -> VisionProbeResult | None:
    """Load and validate a cached ``VisionProbeResult`` JSON; unlink and return None if corrupt."""
    if not cache_file.is_file():
        return None
    try:
        raw_text = cache_file.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
        if not isinstance(payload, dict):
            raise ValueError("Vision cache payload is not a JSON object.")
        if payload.get("schema_version") != _VISION_CACHE_SCHEMA_VERSION:
            raise ValueError("Vision cache schema_version mismatch.")
        if payload.get("section_hash") != expected_section_hash:
            raise ValueError("Vision cache section_hash mismatch.")
        result_data = payload.get("result")
        if not isinstance(result_data, dict):
            raise ValueError("Vision cache missing result object.")
        return VisionProbeResult.model_validate(result_data)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
        logger.warning("Invalidating corrupt vision cache %s: %s", cache_file, exc)
        try:
            cache_file.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _save_cached_vision_probe(
    cache_file: Path,
    section_hash: str,
    start: float,
    end: float,
    result: VisionProbeResult,
) -> None:
    """Atomically persist a ``VisionProbeResult`` JSON cache entry."""
    envelope = {
        "schema_version": _VISION_CACHE_SCHEMA_VERSION,
        "section_hash": section_hash,
        "start": round(float(start), 2),
        "end": round(float(end), 2),
        "result": result.model_dump(mode="json"),
    }
    serialized = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
    tmp_path: Path | None = None
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_file.parent,
            prefix=f".{cache_file.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
        os.replace(tmp_path, cache_file)
        tmp_path = None
    except OSError as exc:
        logger.warning("Failed to write vision cache %s: %s", cache_file, exc)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _resolve_curation_mode_label(
    curated_mode: CurationMode,
    explicit_vision_mode: VisionCurationMode,
) -> ResolvedCurationMode:
    if explicit_vision_mode == "offline_motion":
        return "offline_motion"
    if explicit_vision_mode == "gemini_vision":
        return "gemini_vision"
    if curated_mode == "visual_motion":
        return "offline_motion"
    if curated_mode == "multimodal_vision":
        return "gemini_vision"
    return "speech_groq"


def resolve_brand_kit(
    brand_kit: BrandKit | str | None = None,
    *,
    settings: AppSettings | None = None,
    music_track: str | None = None,
    music_volume: float | None = None,
    override_music: bool = False,
) -> BrandKit:
    """Resolve a ``BrandKit`` from a model, preset name/path, or ``AppSettings`` defaults."""
    cfg = settings if settings is not None else load_settings()

    if isinstance(brand_kit, BrandKit):
        kit = brand_kit
    elif isinstance(brand_kit, str):
        kit = load_brand_preset(brand_kit)
    elif brand_kit is None:
        kit = BrandKit(
            font_name=cfg.captions.font_name,
            font_dir=str(cfg.resolve_path(cfg.paths.fonts)),
            font_size=cfg.captions.font_size,
            primary_color=cfg.captions.primary_color,
            highlight_color=cfg.captions.highlight_color,
            outline_width=cfg.captions.outline_width,
            shadow=cfg.captions.shadow,
            margin_v=cfg.captions.margin_v,
            margin_l=cfg.captions.margin_l,
            margin_r=cfg.captions.margin_r,
            captions_enabled=cfg.captions.enabled,
            hook_banner_enabled=cfg.captions.hook_banner_enabled,
            hook_font_size=cfg.captions.hook_font_size,
            hook_margin_v=cfg.captions.hook_margin_v,
            hook_duration_sec=cfg.captions.hook_duration_sec,
            music_volume=cfg.render.music_volume,
            custom_vocabulary=cfg.transcription.custom_vocabulary,
        )
    else:
        raise TypeError(f"brand_kit must be BrandKit, str, or None, got {type(brand_kit).__name__}")

    updates: dict[str, Any] = {}
    if override_music or music_track is not None:
        cleaned_music = (music_track or "").strip() or None
        updates["music_track"] = cleaned_music
    if music_volume is not None:
        updates["music_volume"] = float(music_volume)
    if updates:
        kit = kit.model_copy(update=updates)
    return kit


def align_imported_audio_words_to_clip(
    clip: ClipCandidate,
    audio_words: Sequence[WordToken],
    audio_path: str,
    *,
    audio_name: str | None = None,
    audio_mode: CustomAudioMode = "replace",
    audio_volume: float = 1.0,
) -> ClipCandidate:
    """Attach imported audio metadata and align ``[0, audio_dur]`` words onto ``clip``."""
    cleaned_path = str(audio_path or "").strip()
    if not cleaned_path:
        raise ValueError("audio_path must be a non-empty path.")
    if audio_mode not in ("replace", "mix"):
        raise ValueError(f"audio_mode must be 'replace' or 'mix', got {audio_mode!r}")
    if (
        isinstance(audio_volume, bool)
        or not math.isfinite(audio_volume)
        or not 0.0 <= float(audio_volume) <= 2.0
    ):
        raise ValueError(f"audio_volume must be in [0.0, 2.0], got {audio_volume!r}")

    if audio_name is not None:
        resolved_name = str(audio_name).strip() or Path(cleaned_path).name or None
    else:
        resolved_name = Path(cleaned_path).name or None

    if clip.original_words:
        preserved_original = list(clip.original_words)
    elif clip.words and not clip.custom_audio_path:
        preserved_original = list(clip.words)
    else:
        preserved_original = []

    raw_audio_words = [
        w.model_copy(
            update={
                "start": round(max(0.0, float(w.start)), 6),
                "end": round(max(0.0, float(w.end)), 6),
            }
        )
        for w in audio_words
    ]

    mapped: list[WordToken] = []
    for token in raw_audio_words:
        mapped_start = round(clip.start + token.start, 6)
        mapped_end = round(clip.start + token.end, 6)
        if mapped_start >= clip.end:
            continue
        clamped_start = max(clip.start, mapped_start)
        clamped_end = min(clip.end, mapped_end)
        if clamped_end <= clamped_start:
            continue
        mapped.append(
            token.model_copy(
                update={
                    "start": clamped_start,
                    "end": clamped_end,
                }
            )
        )

    transcript_text = " ".join(w.word for w in mapped)
    return clip.model_copy(
        update={
            "custom_audio_path": cleaned_path,
            "custom_audio_name": resolved_name,
            "custom_audio_mode": audio_mode,
            "custom_audio_volume": float(audio_volume),
            "custom_audio_words": raw_audio_words,
            "original_words": preserved_original,
            "words": mapped,
            "start_word_idx": 0 if mapped else None,
            "end_word_idx": (len(mapped) - 1) if mapped else None,
            "transcript_text": transcript_text,
        }
    )


def _resolve_language_hint(language: str | None) -> tuple[str | None, bool, str | None]:
    """Return ``(whisper_code, is_hinglish, gemini_language)`` for a requested language label."""
    cleaned = " ".join((language or "").split())
    if not cleaned or cleaned.lower() == "auto":
        return None, False, None
    if cleaned.lower() == "hinglish":
        return None, True, "Hinglish"
    for label, code in LANGUAGE_WHISPER_CODES.items():
        if label.lower() == cleaned.lower():
            return code, False, label
    return cleaned, False, cleaned


def analyze(
    source: str,
    custom_prompt: str | None = None,
    *,
    settings: AppSettings | None = None,
    job_id: str | None = None,
    work_dir: Path | None = None,
    transcription_client: Any | None = None,
    llm_provider: Any | None = None,
    max_clips: int | None = None,
    analyze_start_sec: float | None = None,
    analyze_end_sec: float | None = None,
    custom_vocabulary: Sequence[str] | None = None,
    imported_audio_path: str | Path | None = None,
    custom_audio_mode: CustomAudioMode = "replace",
    custom_audio_volume: float = 1.0,
    multimodal_mode: MultimodalMode | None = None,
    multimodal_client: Any | None = None,
    vision_curation_mode: VisionCurationMode = "auto",
    collection: str = "default",
    api_mode: ApiMode = "both",
    min_duration_sec: float | None = None,
    max_duration_sec: float | None = None,
    language: str | None = None,
    genre: str | None = None,
) -> AnalyzeResult:
    """Run audio-first ingest, routed STT transcription, and speech/multimodal curation."""
    normalized_api_mode = normalize_api_mode(api_mode)
    if min_duration_sec is not None and (
        isinstance(min_duration_sec, bool)
        or not math.isfinite(min_duration_sec)
        or float(min_duration_sec) <= 0.0
    ):
        raise ValueError(f"min_duration_sec must be > 0, got {min_duration_sec!r}")
    if max_duration_sec is not None and (
        isinstance(max_duration_sec, bool)
        or not math.isfinite(max_duration_sec)
        or float(max_duration_sec) <= 0.0
    ):
        raise ValueError(f"max_duration_sec must be > 0, got {max_duration_sec!r}")
    if (
        min_duration_sec is not None
        and max_duration_sec is not None
        and float(max_duration_sec) < float(min_duration_sec)
    ):
        raise ValueError(
            f"max_duration_sec ({max_duration_sec}) must be >= min_duration_sec "
            f"({min_duration_sec})"
        )
    if max_clips is not None and (isinstance(max_clips, bool) or max_clips <= 0):
        raise ValueError(f"max_clips must be a positive integer, got {max_clips!r}")
    if custom_audio_mode not in ("replace", "mix"):
        raise ValueError(
            f"custom_audio_mode must be 'replace' or 'mix', got {custom_audio_mode!r}"
        )
    if (
        isinstance(custom_audio_volume, bool)
        or not math.isfinite(custom_audio_volume)
        or not 0.0 <= float(custom_audio_volume) <= 2.0
    ):
        raise ValueError(
            f"custom_audio_volume must be in [0.0, 2.0], got {custom_audio_volume!r}"
        )
    if multimodal_mode is not None and multimodal_mode not in ("auto", "always", "off"):
        raise ValueError(
            f"multimodal_mode must be 'auto', 'always', or 'off', got {multimodal_mode!r}"
        )
    if vision_curation_mode not in _VALID_VISION_CURATION_MODES:
        raise ValueError(
            "vision_curation_mode must be 'auto', 'offline_motion', or 'gemini_vision', "
            f"got {vision_curation_mode!r}"
        )
    resolved_collection = _normalize_collection(collection)

    resolved_imported_path: Path | None = None
    resolved_imported_path_str: str | None = None
    if imported_audio_path is not None:
        cleaned_imported = str(imported_audio_path).strip()
        if cleaned_imported:
            candidate_imported = Path(cleaned_imported)
            if not candidate_imported.is_file():
                raise FileNotFoundError(
                    f"Imported audio file not found: {candidate_imported}"
                )
            resolved_imported_path = candidate_imported.resolve()
            resolved_imported_path_str = str(resolved_imported_path)

    cfg = settings if settings is not None else load_settings()
    whisper_lang, is_hinglish, gemini_lang = _resolve_language_hint(language)
    stt_backend = resolve_stt_backend(cfg, api_mode=normalized_api_mode, language=language)
    use_gemini_stt = stt_backend == "gemini" and transcription_client is None

    resolved_job_id = (
        _sanitize_id(job_id, "job")
        if (job_id is not None and job_id.strip())
        else f"job-{uuid4().hex[:12]}"
    )
    resolved_work_dir = (
        Path(work_dir)
        if work_dir is not None
        else (cfg.resolve_path(cfg.paths.downloads) / resolved_job_id)
    )
    resolved_work_dir.mkdir(parents=True, exist_ok=True)

    ingest_kwargs: dict[str, Any] = {"settings": cfg}
    if analyze_start_sec is not None:
        ingest_kwargs["analyze_start_sec"] = analyze_start_sec
    if analyze_end_sec is not None:
        ingest_kwargs["analyze_end_sec"] = analyze_end_sec
    ingest_result = fetch_audio_and_signals(source, resolved_work_dir, **ingest_kwargs)
    ingest_has_audio = bool(getattr(ingest_result, "has_audio", True))
    raw_audio_kind = getattr(ingest_result, "source_audio_kind", None)
    if isinstance(raw_audio_kind, str) and raw_audio_kind in _VALID_SOURCE_AUDIO_KINDS:
        source_audio_kind: SourceAudioKind = raw_audio_kind  # type: ignore[assignment]
    else:
        source_audio_kind = "speech" if ingest_has_audio else "voiceless"

    should_transcribe_source = source_audio_kind == "speech" and ingest_has_audio
    groq_key = ""
    gemini_key = cfg.gemini_api_key.strip()
    if use_gemini_stt:
        if (should_transcribe_source or resolved_imported_path is not None) and not gemini_key:
            raise LLMConfigError("GEMINI_API_KEY is required when api_mode is 'gemini'.")
    elif transcription_client is not None:
        groq_key = cfg.groq_api_key.strip() or "mock-groq-key"
    elif should_transcribe_source or resolved_imported_path is not None:
        groq_key = cfg.require_groq_api_key()
    else:
        groq_key = cfg.groq_api_key.strip()

    eff_start_sec = float(getattr(ingest_result, "analysis_start_sec", 0.0) or 0.0)
    raw_end_sec = getattr(ingest_result, "analysis_end_sec", None)
    eff_end_sec = float(raw_end_sec) if raw_end_sec is not None else None
    raw_analyzed_dur = getattr(ingest_result, "analyzed_duration_sec", None)
    if raw_analyzed_dur is not None:
        eff_analyzed_dur: float | None = float(raw_analyzed_dur)
    elif eff_end_sec is not None:
        eff_analyzed_dur = max(0.0, eff_end_sec - eff_start_sec)
    elif ingest_result.duration_sec > 0.0:
        eff_analyzed_dur = max(0.0, float(ingest_result.duration_sec) - eff_start_sec)
    else:
        eff_analyzed_dur = None

    resolved_llm_provider: Any | None = llm_provider
    if should_transcribe_source:
        if use_gemini_stt:
            transcript = transcribe_audio_gemini(
                ingest_result.audio_path,
                gemini_key,
                language=gemini_lang,
                source_id=ingest_result.source_id,
                timestamp_offset_sec=eff_start_sec,
            )
        else:
            transcribe_kwargs: dict[str, Any] = {
                "source_id": ingest_result.source_id,
                "settings": cfg,
                "client": transcription_client,
                "has_audio": ingest_has_audio,
            }
            if whisper_lang is not None:
                transcribe_kwargs["language"] = whisper_lang
            if eff_start_sec > 0.0:
                transcribe_kwargs["timestamp_offset_sec"] = eff_start_sec
            if custom_vocabulary is not None:
                transcribe_kwargs["custom_vocabulary"] = custom_vocabulary
            transcript = transcribe_audio(ingest_result.audio_path, groq_key, **transcribe_kwargs)
            if is_hinglish and transcript.words:
                if resolved_llm_provider is None:
                    resolved_llm_provider = resolve_llm_provider(
                        cfg,
                        api_mode=normalized_api_mode,
                        prefer_gemini_for_hinglish=True,
                    )
                transcript = transliterate_transcript_to_hinglish(
                    transcript,
                    provider=resolved_llm_provider,
                )
    else:
        transcript = Transcript(
            source_id=ingest_result.source_id,
            duration_sec=float(ingest_result.duration_sec or 0.0),
        )

    imported_transcript: Transcript | None = None
    imported_dur: float | None = None
    if resolved_imported_path is not None:
        if use_gemini_stt:
            imported_transcript = transcribe_audio_gemini(
                resolved_imported_path,
                gemini_key,
                language=gemini_lang,
                source_id=resolved_imported_path.stem,
            )
            imported_dur, _, _ = probe_audio_info(resolved_imported_path)
        else:
            imported_transcript, imported_dur = transcribe_imported_audio(
                resolved_imported_path,
                groq_key,
                work_dir=resolved_work_dir / "imported_audio",
                source_id=resolved_imported_path.stem,
                settings=cfg,
                client=transcription_client,
                custom_vocabulary=custom_vocabulary,
            )

    analyzed_span = (
        eff_analyzed_dur
        if eff_analyzed_dur is not None
        else float(transcript.duration_sec or ingest_result.duration_sec or 0.0)
    )
    has_voice = (
        source_audio_kind == "speech"
        and bool(transcript.words)
        and (len(transcript.words) >= cfg.multimodal.min_speech_words or analyzed_span < 6.0)
    )

    if multimodal_mode is not None:
        effective_mode: MultimodalMode = multimodal_mode
    elif not cfg.multimodal.enabled:
        effective_mode = "off"
    else:
        effective_mode = cfg.multimodal.mode

    is_trimmed = (
        analyze_start_sec is not None
        or analyze_end_sec is not None
        or eff_start_sec > 0.0
        or eff_end_sec is not None
    )

    resolved_curation_mode: ResolvedCurationMode | None
    explicit_vision_requested = vision_curation_mode in ("offline_motion", "gemini_vision")
    if (
        has_voice
        and effective_mode != "always"
        and not explicit_vision_requested
    ):
        if resolved_llm_provider is None:
            resolved_llm_provider = resolve_llm_provider(cfg, api_mode=normalized_api_mode)
        curate_kwargs: dict[str, Any] = {
            "heatmap_peaks": ingest_result.heatmap_peaks,
            "vocal_peaks": ingest_result.vocal_peaks,
            "custom_prompt": custom_prompt,
            "settings": cfg,
            "provider": resolved_llm_provider,
        }
        try:
            curate_sig = inspect.signature(curate_highlights).parameters
        except (TypeError, ValueError):
            curate_sig = {}
        curate_accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in curate_sig.values()
        )
        vocal_rms_buckets = getattr(ingest_result, "rms_buckets", None) or None
        if vocal_rms_buckets is not None and (
            "vocal_rms_buckets" in curate_sig or curate_accepts_varkw
        ):
            curate_kwargs["vocal_rms_buckets"] = vocal_rms_buckets
        if min_duration_sec is not None and (
            "min_duration_sec" in curate_sig or curate_accepts_varkw
        ):
            curate_kwargs["min_duration_sec"] = float(min_duration_sec)
        if max_duration_sec is not None and (
            "max_duration_sec" in curate_sig or curate_accepts_varkw
        ):
            curate_kwargs["max_duration_sec"] = float(max_duration_sec)
        if genre is not None and ("genre" in curate_sig or curate_accepts_varkw):
            curate_kwargs["genre"] = genre
        if max_clips is not None:
            curate_kwargs["max_clips"] = max_clips
        if eff_analyzed_dur is not None and eff_analyzed_dur > 0.0:
            curate_kwargs["analyzed_duration_sec"] = eff_analyzed_dur
        candidates = curate_highlights(transcript, **curate_kwargs)
        curated_mode: CurationMode = "speech"
        resolved_curation_mode = "speech_groq"
        candidates = [
            cand.model_copy(update={"resolved_curation_mode": "speech_groq"})
            if cand.resolved_curation_mode is None
            else cand
            for cand in candidates
        ]
    elif effective_mode == "off" and not has_voice and not explicit_vision_requested:
        candidates = []
        curated_mode = "speech"
        resolved_curation_mode = None
    else:
        visual_proxy_path = fetch_visual_analysis_proxy(
            source,
            resolved_work_dir,
            start_sec=eff_start_sec if is_trimmed else None,
            end_sec=eff_end_sec if is_trimmed else None,
            settings=cfg,
        )
        from src.multimodal_vision import curate_visual_shorts

        vision_dur = (
            float(ingest_result.duration_sec)
            if ingest_result.duration_sec > 0.0
            else analyzed_span
        )
        visual_kwargs: dict[str, Any] = {
            "analyze_start_sec": eff_start_sec,
            "analyze_end_sec": eff_end_sec,
            "custom_prompt": custom_prompt,
            "max_clips": max_clips,
            "imported_transcript": imported_transcript,
            "settings": cfg,
            "multimodal_client": multimodal_client,
        }
        try:
            sig_params = inspect.signature(curate_visual_shorts).parameters
        except (TypeError, ValueError):
            sig_params = {}
        visual_accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )
        optional_visual_args: dict[str, Any] = {
            "vision_curation_mode": vision_curation_mode,
            "api_mode": normalized_api_mode,
            "heatmap_peaks": ingest_result.heatmap_peaks,
            "vocal_peaks": ingest_result.vocal_peaks,
            "vocal_rms_buckets": getattr(ingest_result, "rms_buckets", None) or None,
        }
        for key, value in optional_visual_args.items():
            if (key in sig_params or visual_accepts_varkw) and value is not None:
                visual_kwargs[key] = value

        candidates, curated_mode = curate_visual_shorts(
            visual_proxy_path,
            vision_dur,
            **visual_kwargs,
        )
        resolved_curation_mode = _resolve_curation_mode_label(
            curated_mode,
            vision_curation_mode,
        )
        candidates = [
            cand.model_copy(
                update={
                    "curation_mode": (
                        curated_mode
                        if cand.curation_mode == "speech" and curated_mode != "speech"
                        else cand.curation_mode
                    ),
                    "resolved_curation_mode": (
                        cand.resolved_curation_mode
                        if cand.resolved_curation_mode is not None
                        else resolved_curation_mode
                    ),
                }
            )
            for cand in candidates
        ]

    if (
        resolved_imported_path is not None
        and resolved_imported_path_str is not None
        and imported_transcript is not None
    ):
        candidates = [
            align_imported_audio_words_to_clip(
                cand,
                imported_transcript.words,
                resolved_imported_path_str,
                audio_name=resolved_imported_path.name,
                audio_mode=custom_audio_mode,
                audio_volume=custom_audio_volume,
            )
            for cand in candidates
        ]

    resolved_analyzed_dur = (
        eff_analyzed_dur
        if (eff_analyzed_dur is not None and eff_analyzed_dur > 0.0)
        else (transcript.duration_sec if transcript.duration_sec > 0.0 else None)
    )
    return AnalyzeResult(
        job_id=resolved_job_id,
        source_url=ingest_result.source_url,
        source_path=ingest_result.source_path,
        audio_path=str(ingest_result.audio_path),
        title=ingest_result.title,
        duration_sec=ingest_result.duration_sec,
        analyze_start_sec=eff_start_sec if is_trimmed else None,
        analyze_end_sec=eff_end_sec,
        analyzed_duration_sec=resolved_analyzed_dur,
        transcript=transcript,
        heatmap_peaks=ingest_result.heatmap_peaks,
        vocal_peaks=ingest_result.vocal_peaks,
        candidates=candidates,
        has_voice=has_voice,
        curation_mode=curated_mode,
        source_audio_kind=source_audio_kind,
        vision_curation_mode=vision_curation_mode,
        resolved_curation_mode=resolved_curation_mode,
        collection=resolved_collection,
        imported_audio_path=resolved_imported_path_str,
        imported_audio_duration_sec=imported_dur,
    )


def _select_candidates(
    analyze_result: AnalyzeResult,
    clip_ids: Sequence[str] | None,
    top_k: int | None,
    cfg: AppSettings,
) -> list[ClipCandidate]:
    if clip_ids is not None:
        by_id = {candidate.clip_id: candidate for candidate in analyze_result.candidates}
        selected: list[ClipCandidate] = []
        for cid in clip_ids:
            if cid not in by_id:
                raise ValueError(
                    f"Unknown clip_id {cid!r}; available candidates: {list(by_id.keys())}"
                )
            selected.append(by_id[cid])
        return selected

    if top_k is not None:
        if isinstance(top_k, bool) or top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        limit = int(top_k)
    elif cfg.highlight.top_candidates == "auto":
        dur = (
            analyze_result.analyzed_duration_sec
            if analyze_result.analyzed_duration_sec is not None
            else analyze_result.duration_sec
        )
        _, limit = compute_target_clip_count(dur)
    else:
        limit = int(cfg.highlight.top_candidates)
        if limit <= 0:
            raise ValueError(f"top_k must be > 0, got {limit}")

    ranked = sorted(
        analyze_result.candidates,
        key=lambda item: (-item.virality_score, item.start, item.end),
    )
    return ranked[:limit]


def _extract_clip_words(
    clip: ClipCandidate,
    transcript_words: Sequence[WordToken],
) -> list[WordToken]:
    if clip.words:
        return list(clip.words)
    if clip.custom_audio_path and clip.custom_audio_mode == "replace":
        return []
    if (
        clip.start_word_idx is not None
        and clip.end_word_idx is not None
        and 0 <= clip.start_word_idx <= clip.end_word_idx < len(transcript_words)
    ):
        return list(transcript_words[clip.start_word_idx : clip.end_word_idx + 1])

    extracted: list[WordToken] = []
    for token in transcript_words:
        if token.end <= clip.start or token.start >= clip.end:
            continue
        clamped_start = max(clip.start, token.start)
        clamped_end = min(clip.end, token.end)
        if clamped_end > clamped_start:
            extracted.append(token.model_copy(update={"start": clamped_start, "end": clamped_end}))
    return extracted


def _shift_words(
    words: Sequence[WordToken],
    *,
    offset: float,
    max_duration: float,
) -> list[WordToken]:
    shifted: list[WordToken] = []
    for token in words:
        new_start = max(0.0, round(token.start - offset, 6))
        new_end = min(max_duration, round(token.end - offset, 6)) if max_duration > 0.0 else (
            max(0.0, round(token.end - offset, 6))
        )
        if new_end > new_start:
            shifted.append(token.model_copy(update={"start": new_start, "end": new_end}))
    return shifted


def _shift_broll_cues(
    cues: Sequence[BRollCue],
    *,
    offset: float,
    max_duration: float,
) -> list[BRollCue]:
    shifted: list[BRollCue] = []
    for cue in cues:
        new_start = max(0.0, round(cue.start - offset, 6))
        new_end = min(max_duration, round(cue.end - offset, 6)) if max_duration > 0.0 else (
            max(0.0, round(cue.end - offset, 6))
        )
        if new_end > new_start:
            shifted.append(cue.model_copy(update={"start": new_start, "end": new_end}))
    return shifted


def _shift_keep_intervals(
    intervals: Sequence[KeepInterval],
    *,
    offset: float,
    max_duration: float,
) -> list[KeepInterval]:
    shifted: list[KeepInterval] = []
    for seg in intervals:
        new_start = max(0.0, round(seg.start - offset, 6))
        new_end = min(max_duration, round(seg.end - offset, 6)) if max_duration > 0.0 else (
            max(0.0, round(seg.end - offset, 6))
        )
        if new_end > new_start:
            shifted.append(seg.model_copy(update={"start": new_start, "end": new_end}))
    return shifted


def _prepare_clip_for_source(
    clip: ClipCandidate,
    transcript_words: Sequence[WordToken],
    *,
    offset: float,
) -> tuple[ClipCandidate, list[WordToken]]:
    raw_words = _extract_clip_words(clip, transcript_words)
    if offset <= 0.0:
        prepared_clip = (
            clip.model_copy(update={"words": raw_words})
            if not clip.words and raw_words
            else clip
        )
        return prepared_clip, raw_words

    clip_dur = max(0.0, round(clip.end - clip.start, 6))
    shifted_words = _shift_words(raw_words, offset=offset, max_duration=clip_dur)
    shifted_cues = _shift_broll_cues(clip.broll_cues, offset=offset, max_duration=clip_dur)
    shifted_keeps = _shift_keep_intervals(
        clip.keep_intervals, offset=offset, max_duration=clip_dur
    )
    shifted_clip = clip.model_copy(
        update={
            "start": 0.0,
            "end": clip_dur,
            "words": shifted_words,
            "broll_cues": shifted_cues,
            "keep_intervals": shifted_keeps,
        }
    )
    return shifted_clip, shifted_words


def render_selected(
    analyze_result: AnalyzeResult,
    clip_ids: Sequence[str] | None = None,
    brand_kit: BrandKit | str | None = None,
    *,
    settings: AppSettings | None = None,
    top_k: int | None = None,
    output_dir: Path | None = None,
    jump_cuts_enabled: bool | None = None,
    burn_captions: bool | None = None,
    broll_client: httpx.Client | None = None,
    encoder: EncoderSelection | None = None,
    music_track: Any = _UNSET_ARG,
    music_volume: float | None = None,
    layout_mode: str | None = None,
    aspect_ratio: AspectRatio | None = None,
    retention_background: Any = _UNSET_ARG,
    punch_zoom_enabled: bool | None = None,
    profanity_bleep_enabled: bool | None = None,
    micro_sfx_enabled: bool | None = None,
    color_polish_enabled: bool | None = None,
    progress_bar_enabled: bool | None = None,
    seamless_loop_enabled: bool | None = None,
    export_quality: ExportQuality | None = None,
    custom_audio_path: Any = _UNSET_ARG,
    custom_audio_mode: CustomAudioMode | None = None,
    custom_audio_volume: float | None = None,
    collection: str | None = None,
) -> list[RenderResult]:
    """Lazily download selected clip sections, track faces, resolve B-roll, and render."""
    if custom_audio_mode is not None and custom_audio_mode not in ("replace", "mix"):
        raise ValueError(
            f"custom_audio_mode must be 'replace' or 'mix', got {custom_audio_mode!r}"
        )
    if custom_audio_volume is not None and (
        isinstance(custom_audio_volume, bool)
        or not math.isfinite(custom_audio_volume)
        or not 0.0 <= float(custom_audio_volume) <= 2.0
    ):
        raise ValueError(
            f"custom_audio_volume must be in [0.0, 2.0], got {custom_audio_volume!r}"
        )

    cfg = settings if settings is not None else load_settings()
    selected_clips = _select_candidates(analyze_result, clip_ids, top_k, cfg)
    if not selected_clips:
        return []

    if music_track is _UNSET_ARG:
        resolved_kit = resolve_brand_kit(
            brand_kit,
            settings=cfg,
            music_volume=music_volume,
        )
    else:
        resolved_kit = resolve_brand_kit(
            brand_kit,
            settings=cfg,
            music_track=music_track,
            music_volume=music_volume,
            override_music=True,
        )
    resolved_out_dir = (
        Path(output_dir) if output_dir is not None else cfg.resolve_path(cfg.paths.final)
    )
    resolved_out_dir.mkdir(parents=True, exist_ok=True)

    raw_local = analyze_result.source_path.strip()
    local_path = Path(raw_local) if raw_local else None
    has_local_source = local_path is not None and local_path.is_file()

    eff_jump_cuts = (
        jump_cuts_enabled if jump_cuts_enabled is not None else cfg.highlight.jump_cuts_enabled
    )
    eff_burn_captions = True if burn_captions is None else bool(burn_captions)
    eff_collection = _normalize_collection(
        collection if collection is not None else analyze_result.collection
    )
    safe_job = _sanitize_id(analyze_result.job_id, "job")
    raw_dir = cfg.resolve_path(cfg.paths.raw)
    vision_cache_dir = raw_dir / "vision_cache"
    section_cache_dir = raw_dir / "section_cache"

    vision_cache: dict[str, VisionProbeResult] = {}
    results: list[RenderResult] = []

    for clip in selected_clips:
        safe_clip = _sanitize_id(clip.clip_id, "clip")
        section_hash = _compute_section_hash(
            analyze_result.source_url,
            local_path if has_local_source else None,
            clip.start,
            clip.end,
        )
        if has_local_source and local_path is not None:
            clip_source_path = local_path
            offset = 0.0
        else:
            source_url = analyze_result.source_url.strip()
            if not source_url:
                raise FileNotFoundError(
                    "AnalyzeResult has neither an existing source_path nor a source_url."
                )
            clips_dir = cfg.resolve_path(cfg.paths.clips)
            clips_dir.mkdir(parents=True, exist_ok=True)
            section_path = clips_dir / f"{safe_job}_{safe_clip}_section.mp4"
            cached_section = section_cache_dir / f"{section_hash}.mp4"
            if cached_section.is_file() and cached_section.stat().st_size > 0:
                clip_source_path = cached_section
            elif section_path.is_file() and section_path.stat().st_size > 0:
                clip_source_path = section_path
            else:
                clip_source_path = download_clip_section(
                    source_url,
                    clip.start,
                    clip.end,
                    section_path,
                    pad_sec=0.0,
                    settings=cfg,
                )
            offset = clip.start

        shifted_clip, shifted_words = _prepare_clip_for_source(
            clip,
            analyze_result.transcript.words,
            offset=offset,
        )

        if has_local_source:
            vcache_key = compute_vision_cache_key(section_hash, 0.0, 0.0)
        else:
            vcache_key = compute_vision_cache_key(section_hash, clip.start, clip.end)
        vcache_file = vision_cache_dir / f"{vcache_key}.json"

        if vcache_key in vision_cache:
            vision_res = vision_cache[vcache_key]
        else:
            cached_vision = _load_cached_vision_probe(
                vcache_file,
                expected_section_hash=section_hash,
            )
            if cached_vision is not None:
                vision_res = cached_vision
            else:
                vision_res = probe_video_vision(
                    clip_source_path,
                    tracking_config=cfg.tracking,
                    settings=cfg,
                )
                _save_cached_vision_probe(
                    vcache_file,
                    section_hash,
                    0.0 if has_local_source else clip.start,
                    0.0 if has_local_source else clip.end,
                    vision_res,
                )
            vision_cache[vcache_key] = vision_res

        if shifted_clip.end <= shifted_clip.start and vision_res.duration_sec > 0.0:
            shifted_clip = shifted_clip.model_copy(
                update={"start": 0.0, "end": vision_res.duration_sec}
            )

        eff_aspect_ratio: AspectRatio = (
            aspect_ratio if aspect_ratio is not None else shifted_clip.aspect_ratio
        )
        if retention_background is _UNSET_ARG:
            eff_retention_bg = shifted_clip.retention_background
        else:
            eff_retention_bg = (
                str(retention_background).strip() or None
                if retention_background is not None
                else None
            )
        eff_punch_zoom = (
            bool(punch_zoom_enabled)
            if punch_zoom_enabled is not None
            else shifted_clip.punch_zoom_enabled
        )
        eff_profanity_bleep = (
            bool(profanity_bleep_enabled)
            if profanity_bleep_enabled is not None
            else shifted_clip.profanity_bleep_enabled
        )
        eff_micro_sfx = (
            bool(micro_sfx_enabled)
            if micro_sfx_enabled is not None
            else shifted_clip.micro_sfx_enabled
        )
        eff_color_polish = (
            bool(color_polish_enabled)
            if color_polish_enabled is not None
            else shifted_clip.color_polish_enabled
        )
        eff_progress_bar = (
            bool(progress_bar_enabled)
            if progress_bar_enabled is not None
            else shifted_clip.progress_bar_enabled
        )
        eff_seamless_loop = (
            bool(seamless_loop_enabled)
            if seamless_loop_enabled is not None
            else shifted_clip.seamless_loop_enabled
        )
        eff_export_quality: ExportQuality = (
            export_quality if export_quality is not None else shifted_clip.export_quality
        )
        if custom_audio_path is _UNSET_ARG:
            eff_custom_audio_path = shifted_clip.custom_audio_path
            eff_custom_audio_name = shifted_clip.custom_audio_name
        elif custom_audio_path is None:
            eff_custom_audio_path = None
            eff_custom_audio_name = None
        else:
            cleaned_custom = str(custom_audio_path).strip()
            eff_custom_audio_path = cleaned_custom or None
            eff_custom_audio_name = Path(cleaned_custom).name if cleaned_custom else None
        eff_custom_audio_mode: CustomAudioMode = (
            custom_audio_mode
            if custom_audio_mode is not None
            else shifted_clip.custom_audio_mode
        )
        eff_custom_audio_volume = (
            float(custom_audio_volume)
            if custom_audio_volume is not None
            else shifted_clip.custom_audio_volume
        )

        layout_kwargs: dict[str, Any] = {
            "clip_id": shifted_clip.clip_id,
            "tracking_config": cfg.tracking,
            "render_config": cfg.render,
            "settings": cfg,
            "start_sec": shifted_clip.start,
            "end_sec": shifted_clip.end,
        }
        # Preserve compatibility if an external caller temporarily wraps build_layout_plan.
        if getattr(build_layout_plan, "__name__", "") != "_build_layout_with_v22":
            layout_kwargs["aspect_ratio"] = eff_aspect_ratio
            layout_kwargs["retention_background"] = eff_retention_bg
            if layout_mode is not None:
                layout_kwargs["layout_mode"] = layout_mode

        layout_plan = build_layout_plan(vision_res, **layout_kwargs)

        clip_jump_cuts = (
            False
            if (eff_custom_audio_path and eff_custom_audio_mode == "replace")
            else eff_jump_cuts
        )
        if clip_jump_cuts:
            if shifted_clip.keep_intervals:
                keep_intervals = list(shifted_clip.keep_intervals)
            elif shifted_words:
                keep_intervals = detect_keep_intervals(
                    shifted_words,
                    clip_start=shifted_clip.start,
                    clip_end=shifted_clip.end,
                    min_silence_sec=cfg.highlight.jump_cut_min_silence_sec,
                    breath_buffer_sec=cfg.highlight.jump_cut_padding_sec,
                )
            elif shifted_clip.end > shifted_clip.start:
                keep_intervals = [KeepInterval(start=shifted_clip.start, end=shifted_clip.end)]
            else:
                keep_intervals = []
        elif shifted_clip.end > shifted_clip.start:
            keep_intervals = [KeepInterval(start=shifted_clip.start, end=shifted_clip.end)]
        else:
            keep_intervals = []

        resolved_broll = (
            resolve_broll_cues(shifted_clip.broll_cues, settings=cfg, client=broll_client)
            if shifted_clip.broll_cues
            else []
        )

        out_path = resolved_out_dir / f"{safe_job}_{safe_clip}.mp4"
        updated_clip = shifted_clip.model_copy(
            update={
                "broll_cues": resolved_broll,
                "keep_intervals": keep_intervals,
                "aspect_ratio": eff_aspect_ratio,
                "retention_background": eff_retention_bg,
                "punch_zoom_enabled": eff_punch_zoom,
                "profanity_bleep_enabled": eff_profanity_bleep,
                "micro_sfx_enabled": eff_micro_sfx,
                "color_polish_enabled": eff_color_polish,
                "progress_bar_enabled": eff_progress_bar,
                "seamless_loop_enabled": eff_seamless_loop,
                "export_quality": eff_export_quality,
                "custom_audio_path": eff_custom_audio_path,
                "custom_audio_name": eff_custom_audio_name,
                "custom_audio_mode": eff_custom_audio_mode,
                "custom_audio_volume": eff_custom_audio_volume,
            }
        )
        request = RenderRequest(
            job_id=analyze_result.job_id,
            source_url=analyze_result.source_url,
            source_path=str(clip_source_path),
            clip=updated_clip,
            words=shifted_words,
            keep_intervals=keep_intervals,
            layout_plan=layout_plan,
            broll_cues=resolved_broll,
            brand_kit=resolved_kit,
            output_path=str(out_path),
            fps=cfg.render.fps,
            jump_cuts_enabled=clip_jump_cuts,
            burn_captions=eff_burn_captions,
            aspect_ratio=eff_aspect_ratio,
            retention_background=eff_retention_bg,
            punch_zoom_enabled=eff_punch_zoom,
            profanity_bleep_enabled=eff_profanity_bleep,
            micro_sfx_enabled=eff_micro_sfx,
            color_polish_enabled=eff_color_polish,
            progress_bar_enabled=eff_progress_bar,
            seamless_loop_enabled=eff_seamless_loop,
            export_quality=eff_export_quality,
            custom_audio_path=eff_custom_audio_path,
            custom_audio_name=eff_custom_audio_name,
            custom_audio_mode=eff_custom_audio_mode,
            custom_audio_volume=eff_custom_audio_volume,
            collection=eff_collection,
        )
        results.append(render_clip(request, settings=cfg, encoder=encoder))

    return results


__all__ = [
    "align_imported_audio_words_to_clip",
    "analyze",
    "compute_vision_cache_key",
    "render_selected",
    "resolve_brand_kit",
]
