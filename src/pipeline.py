"""End-to-end Zelara Forge pipeline orchestration.

Stage 1 (``analyze``): audio-first 16kHz MP3 ingestion, Groq transcription,
and LLM story-arc highlight curation without downloading source 1080p video.

Stage 2 (``render_selected``): lazy per-clip section download (only when
``source_path`` is not already local), 320px @ 2.5 FPS vision probing +
reframing, Pixabay B-roll resolution, jump-cut detection, and single-pass
FFmpeg rendering.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from src.ass_builder import load_brand_preset
from src.broll import resolve_broll_cues
from src.config import AppSettings, load_settings
from src.contracts import (
    AnalyzeResult,
    BrandKit,
    BRollCue,
    ClipCandidate,
    KeepInterval,
    RenderRequest,
    RenderResult,
    WordToken,
)
from src.curator import curate_highlights
from src.hw_encoder import EncoderSelection
from src.ingest import download_clip_section, fetch_audio_and_signals
from src.jumpcut import detect_keep_intervals
from src.reframer import build_layout_plan
from src.renderer import render_clip
from src.transcribe import transcribe_audio
from src.vision_probe import VisionProbeResult, probe_video_vision

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_UNSET_ARG = object()


def _sanitize_id(raw: str, default: str = "item") -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw).strip("._-")
    return cleaned[:80] or default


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


def analyze(
    source: str,
    custom_prompt: str | None = None,
    *,
    settings: AppSettings | None = None,
    job_id: str | None = None,
    work_dir: Path | None = None,
    transcription_client: Any | None = None,
    llm_provider: Any | None = None,
) -> AnalyzeResult:
    """Run audio-first ingest, Groq transcription, and highlight curation."""
    cfg = settings if settings is not None else load_settings()

    if transcription_client is None:
        groq_key = cfg.require_groq_api_key()
    else:
        groq_key = cfg.groq_api_key.strip() or "mock-groq-key"

    if llm_provider is None:
        cfg.require_llm_api_key()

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

    ingest_result = fetch_audio_and_signals(source, resolved_work_dir, settings=cfg)
    transcript = transcribe_audio(
        ingest_result.audio_path,
        groq_key,
        source_id=ingest_result.source_id,
        settings=cfg,
        client=transcription_client,
    )
    candidates = curate_highlights(
        transcript,
        heatmap_peaks=ingest_result.heatmap_peaks,
        vocal_peaks=ingest_result.vocal_peaks,
        custom_prompt=custom_prompt,
        settings=cfg,
        provider=llm_provider,
    )

    return AnalyzeResult(
        job_id=resolved_job_id,
        source_url=ingest_result.source_url,
        source_path=ingest_result.source_path,
        audio_path=str(ingest_result.audio_path),
        title=ingest_result.title,
        duration_sec=ingest_result.duration_sec,
        transcript=transcript,
        heatmap_peaks=ingest_result.heatmap_peaks,
        vocal_peaks=ingest_result.vocal_peaks,
        candidates=candidates,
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

    limit = top_k if top_k is not None else cfg.highlight.top_candidates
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
) -> list[RenderResult]:
    """Lazily download selected clip sections, track faces, resolve B-roll, and render."""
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
    safe_job = _sanitize_id(analyze_result.job_id, "job")

    vision_cache: dict[Path, VisionProbeResult] = {}
    results: list[RenderResult] = []

    for clip in selected_clips:
        safe_clip = _sanitize_id(clip.clip_id, "clip")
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

        cache_key = clip_source_path.resolve()
        if cache_key not in vision_cache:
            vision_cache[cache_key] = probe_video_vision(
                clip_source_path,
                tracking_config=cfg.tracking,
                settings=cfg,
            )
        vision_res = vision_cache[cache_key]

        if shifted_clip.end <= shifted_clip.start and vision_res.duration_sec > 0.0:
            shifted_clip = shifted_clip.model_copy(
                update={"start": 0.0, "end": vision_res.duration_sec}
            )

        layout_plan = build_layout_plan(
            vision_res,
            clip_id=shifted_clip.clip_id,
            tracking_config=cfg.tracking,
            render_config=cfg.render,
            settings=cfg,
            start_sec=shifted_clip.start,
            end_sec=shifted_clip.end,
        )

        if eff_jump_cuts:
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
            update={"broll_cues": resolved_broll, "keep_intervals": keep_intervals}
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
            jump_cuts_enabled=eff_jump_cuts,
            burn_captions=eff_burn_captions,
        )
        results.append(render_clip(request, settings=cfg, encoder=encoder))

    return results


__all__ = [
    "analyze",
    "render_selected",
    "resolve_brand_kit",
]
