"""Semantic story-arc highlight curation and virality scoring via structured LLM output."""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import AppSettings, load_settings
from src.contracts import (
    BRollCue,
    ClipCandidate,
    HeatmapPeak,
    Transcript,
    ViralityBreakdown,
    VocalPeak,
    WordToken,
)
from src.llm import LLMProvider, estimate_messages_tokens, get_llm_provider

DEFAULT_CHUNK_WINDOW_SEC = 720.0
DEFAULT_CHUNK_OVERLAP_SEC = 60.0
DEFAULT_MAX_CHUNK_INPUT_TOKENS = 2800
DEFAULT_MIN_DURATION_SEC = 20.0
DEFAULT_MAX_DURATION_SEC = 75.0
DEFAULT_MAX_CANDIDATES = 10
DEFAULT_OVERLAP_DEDUP_RATIO = 0.40
DEFAULT_IOU_DEDUP_THRESHOLD = 0.35
DEFAULT_TOKEN_SIMILARITY_THRESHOLD = 0.70
DEFAULT_TOKEN_SIMILARITY_MAX_GAP_SEC = 120.0
DEFAULT_PRE_ROLL_SEC = 0.15
DEFAULT_TAIL_PAD_SEC = 0.25
DANGLING_CONNECTORS: frozenset[str] = frozenset({"and", "but", "so", "because"})

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "so", "that", "the", "this", "to",
        "was", "were", "with", "because",
    }
)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MAX_MARKERS_PER_TYPE_PER_CHUNK = 24
_DURATION_EPSILON_SEC = 1e-6


class LLMBRollCue(BaseModel):
    """Strict structured output model for a visual B-roll cue inside a clip."""

    model_config = ConfigDict(extra="forbid")

    start_word_idx: int = Field(ge=0, description="Inclusive start word index inside the clip.")
    end_word_idx: int = Field(ge=0, description="Inclusive end word index inside the clip.")
    query: str = Field(description="Concise 2-5 word stock footage search query.")


class LLMClipArc(BaseModel):
    """Strict structured output model for a 20s-75s semantic story-arc highlight."""

    model_config = ConfigDict(extra="forbid")

    start_word_idx: int = Field(ge=0, description="Inclusive first word index of the story arc.")
    end_word_idx: int = Field(ge=0, description="Inclusive last word index of the story arc.")
    virality_score: int = Field(description="Overall virality score (integer 0-99).")
    hook: int = Field(description="Hook strength sub-score (integer 0-25, never > 25).")
    flow: int = Field(description="Narrative flow and pacing sub-score (integer 0-25, never > 25).")
    emotion: int = Field(description="Emotional resonance sub-score (integer 0-25, never > 25).")
    shareability: int = Field(description="Shareability sub-score (integer 0-25, never > 25).")
    rationale: str = Field(description="Concise 1-line rationale for why the clip resonates.")
    hook_banner: str = Field(description="3-6 punchy words for the opening hook banner.")
    emphasis_words: list[str] = Field(description="Key high-impact words to emphasize in captions.")
    broll_cues: list[LLMBRollCue] = Field(
        description="1-2 visual B-roll cues anchored within [start_word_idx, end_word_idx]."
    )
    title: str = Field(description="Catchy YouTube Shorts title.")
    description: str = Field(description="Concise Shorts description.")
    hashtags: list[str] = Field(description="3-5 relevant hashtags starting with '#'.")

    @field_validator("hook", "flow", "emotion", "shareability")
    @classmethod
    def _clamp_subscore(cls, value: int) -> int:
        """Clamp LLM sub-scores to ``[0, 25]`` if the model slightly overshoots."""
        return min(25, max(0, int(value)))

    @field_validator("virality_score")
    @classmethod
    def _clamp_virality_score(cls, value: int) -> int:
        """Clamp overall LLM virality score to ``[0, 99]``."""
        return min(99, max(0, int(value)))


class LLMHighlightBatch(BaseModel):
    """Top-level strict structured output schema returned for each transcript chunk."""

    model_config = ConfigDict(extra="forbid")

    clips: list[LLMClipArc] = Field(
        description="Selected story-arc clips in this chunk, or empty list if none qualify."
    )


class TranscriptChunk(BaseModel):
    """One token-bounded overlapping transcript chunk in source-clip time."""

    model_config = ConfigDict(frozen=True)

    chunk_index: int = Field(ge=0)
    start_word_idx: int = Field(ge=0)
    end_word_idx: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    word_count: int = Field(gt=0)
    system_prompt: str
    user_prompt: str
    estimated_tokens: int = Field(gt=0)


def _normalize_custom_prompt(custom_prompt: str | None) -> str | None:
    if custom_prompt is None:
        return None
    cleaned = " ".join(custom_prompt.split())
    return cleaned or None


_GENRE_GUIDANCE_MAP: dict[str, str] = {
    "podcast": (
        "Genre focus (Podcast): prioritize bold opinions, contrarian takes, "
        "tight Q&A payoffs, and clear emotional beats."
    ),
    "gaming": (
        "Genre focus (Gaming): prioritize clutch plays, intense reactions, "
        "unexpected fails, and fast rising tension."
    ),
    "tutorial": (
        "Genre focus (Tutorial): prioritize crisp actionable tips, before/after results, "
        "and self-contained how-to steps."
    ),
    "education": (
        "Genre focus (Education): prioritize surprising facts, clear mental models, "
        "and memorable aha-moment explanations."
    ),
    "commentary": (
        "Genre focus (Commentary): prioritize sharp punchlines, strong claims, "
        "and compelling evidence-to-verdict arcs."
    ),
    "interview": (
        "Genre focus (Interview): prioritize candid reveals, emotional stories, "
        "and high-curiosity answer payoffs."
    ),
    "comedy": (
        "Genre focus (Comedy): prioritize fast setups, escalating absurdity, "
        "and clean punchline endings with breathing room."
    ),
    "fitness": (
        "Genre focus (Fitness): prioritize myth-busting hooks, concrete form cues, "
        "and motivating transformations."
    ),
    "news": (
        "Genre focus (News): prioritize breaking stakes, concise context, "
        "and why-it-matters takeaways."
    ),
    "tech": (
        "Genre focus (Tech): prioritize product reveals, benchmarks, "
        "bold predictions, and practical implications."
    ),
    "vlog": (
        "Genre focus (Vlog): prioritize relatable moments, visual turning points, "
        "and spontaneous reactions."
    ),
    "music": (
        "Genre focus (Music): prioritize hook drops, vocal peaks, "
        "and emotionally charged transitions."
    ),
    "sports": (
        "Genre focus (Sports): prioritize turning-point plays, crowd energy, "
        "and dramatic commentary payoffs."
    ),
    "finance": (
        "Genre focus (Finance): prioritize concrete numbers, counterintuitive money rules, "
        "and urgent risk/reward hooks."
    ),
    "storytelling": (
        "Genre focus (Storytelling): prioritize suspenseful openings, clear stakes, "
        "and satisfying twist endings."
    ),
}


def _normalize_genre(genre: str | None) -> str | None:
    if genre is None:
        return None
    cleaned = " ".join(genre.split())
    if not cleaned or cleaned.lower() == "auto":
        return None
    return cleaned


def _build_genre_guidance(genre: str | None) -> str:
    cleaned = _normalize_genre(genre)
    if cleaned is None:
        return ""
    preset = _GENRE_GUIDANCE_MAP.get(cleaned.lower())
    if preset is not None:
        return f"- {preset}\n"
    return (
        f"- Genre focus ({cleaned}): tailor hook selection, pacing, and title/hashtag framing "
        f"for {cleaned} audiences.\n"
    )


def _clean_word_text(raw: str) -> str:
    return " ".join(raw.split())


def compute_target_clip_count(
    duration_sec: float,
    override: int | None = None,
) -> tuple[int, int]:
    """Return ``(max_candidates, default_preselect)`` scaled by source duration.

    When ``override`` is provided, validates ``override > 0`` and returns
    ``(override, min(default_preselect_for_duration, override))`` (at least ``1``).
    """
    if isinstance(duration_sec, bool) or not math.isfinite(duration_sec) or duration_sec < 0.0:
        raise ValueError(f"duration_sec must be finite and >= 0, got {duration_sec!r}")

    d = float(duration_sec)
    if d <= 300.0:
        max_candidates, default_preselect = 2, 1
    elif d <= 900.0:
        ratio = (d - 300.0) / 600.0
        max_candidates = int(round(3.0 + ratio * 2.0))
        default_preselect = 2
    elif d <= 1800.0:
        ratio = (d - 900.0) / 900.0
        max_candidates = int(round(6.0 + ratio * 6.0))
        default_preselect = 3
    elif d <= 3600.0:
        ratio = (d - 1800.0) / 1800.0
        max_candidates = int(round(12.0 + ratio * 10.0))
        default_preselect = 5
    else:
        ratio = min(1.0, (d - 3600.0) / 3600.0)
        max_candidates = min(35, int(round(22.0 + ratio * 13.0)))
        default_preselect = 6

    if override is not None:
        if isinstance(override, bool) or not isinstance(override, int) or override <= 0:
            raise ValueError(f"override must be a positive integer, got {override!r}")
        return override, max(1, min(default_preselect, override))

    return max_candidates, default_preselect


def compute_chunk_clip_quotas(
    chunks: Sequence[TranscriptChunk],
    total_target: int,
    *,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
) -> list[int]:
    """Compute per-chunk target candidate quotas scaled for multi-chunk transcripts."""
    if not chunks:
        return []
    if isinstance(total_target, bool) or total_target <= 0:
        raise ValueError(f"total_target must be > 0, got {total_target!r}")
    if min_duration_sec <= 0.0:
        raise ValueError(f"min_duration_sec must be > 0, got {min_duration_sec!r}")

    if len(chunks) == 1:
        chunk_dur = max(0.0, chunks[0].end_sec - chunks[0].start_sec)
        max_fit = max(1, int(chunk_dur // min_duration_sec)) if chunk_dur >= min_duration_sec else 1
        return [max(1, min(total_target, max_fit))]

    total_dur = sum(max(1.0, c.end_sec - c.start_sec) for c in chunks)
    target_pool = max(total_target, math.ceil(total_target * 1.5))
    per_chunk_cap = max(8, math.ceil(target_pool / len(chunks)))

    quotas: list[int] = []
    for chunk in chunks:
        c_dur = max(0.0, chunk.end_sec - chunk.start_sec)
        max_fit = max(1, int(c_dur // min_duration_sec)) if c_dur >= min_duration_sec else 1
        share = math.ceil(target_pool * (max(1.0, c_dur) / total_dur))
        quotas.append(max(1, min(total_target, per_chunk_cap, max_fit, share)))
    return quotas


def build_system_prompt(
    *,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    custom_prompt: str | None = None,
    target_clips: int | None = None,
    genre: str | None = None,
) -> str:
    """Build the compact system prompt for story-arc curation and 4-dim virality scoring."""
    filter_rule = (
        "- Apply the FILTER FOCUS strictly: return ONLY arcs matching it, "
        "or `clips: []` if none match.\n"
        if _normalize_custom_prompt(custom_prompt)
        else ""
    )
    genre_rule = _build_genre_guidance(genre)
    quota_label = f"top {target_clips}" if target_clips is not None else "all qualifying"
    return (
        "You are a viral short-form video editor curating vertical Shorts from a transcript.\n"
        f"Select complete, self-contained story arcs (Hook -> Context -> Payoff) lasting "
        f"{min_duration_sec:.0f}-{max_duration_sec:.0f}s.\n"
        "Words are indexed `idx:word`. Inline markers `[HIGH_REPLAY]` (viewer replays) and "
        "`[VOCAL_PEAK]` (vocal energy spikes) flag standout moments.\n"
        "Rules:\n"
        "- Choose exact `start_word_idx` and `end_word_idx` from the chunk (no mid-thought cuts).\n"
        f"- Return up to {quota_label} distinct non-overlapping clips from this chunk.\n"
        f"{filter_rule}"
        f"{genre_rule}"
        "- Score `virality_score` (integer 0-99) and 4 independent sub-scores `hook`, `flow`, "
        "`emotion`, `shareability` (0-25 each, never > 25) with a 1-line `rationale`.\n"
        "- `hook_banner`: 3-6 punchy words. `emphasis_words`: key spoken words for captions.\n"
        "- `broll_cues`: 1-2 cues inside [start_word_idx, end_word_idx] with concise `query`.\n"
        "- Provide `title`, `description`, and `hashtags` (prefixed with `#`)."
    )


def _peak_overlaps_chunk(
    peak_start: float,
    peak_end: float,
    chunk_start_sec: float,
    chunk_end_sec: float,
) -> bool:
    """Return True if a peak overlaps ``[chunk_start_sec, chunk_end_sec]``."""
    if peak_start == peak_end:
        return chunk_start_sec <= peak_start <= chunk_end_sec
    return peak_end > chunk_start_sec and peak_start < chunk_end_sec


def _select_chunk_heatmap_peaks(
    heatmap_peaks: Sequence[HeatmapPeak],
    chunk_start_sec: float,
    chunk_end_sec: float,
) -> list[HeatmapPeak]:
    overlapping = [
        peak
        for peak in heatmap_peaks
        if peak.intensity > 0.0
        and _peak_overlaps_chunk(peak.start, peak.end, chunk_start_sec, chunk_end_sec)
    ]
    if len(overlapping) > _MAX_MARKERS_PER_TYPE_PER_CHUNK:
        overlapping = sorted(
            overlapping,
            key=lambda peak: (-peak.intensity, peak.start, peak.end),
        )[:_MAX_MARKERS_PER_TYPE_PER_CHUNK]
    overlapping.sort(key=lambda peak: (peak.start, peak.end))
    return overlapping


def _select_chunk_vocal_peaks(
    vocal_peaks: Sequence[VocalPeak],
    chunk_start_sec: float,
    chunk_end_sec: float,
) -> list[VocalPeak]:
    overlapping = [
        peak
        for peak in vocal_peaks
        if peak.energy > 0.0
        and _peak_overlaps_chunk(peak.start, peak.end, chunk_start_sec, chunk_end_sec)
    ]
    if len(overlapping) > _MAX_MARKERS_PER_TYPE_PER_CHUNK:
        overlapping = sorted(
            overlapping,
            key=lambda peak: (-peak.energy, peak.start, peak.end),
        )[:_MAX_MARKERS_PER_TYPE_PER_CHUNK]
    overlapping.sort(key=lambda peak: (peak.start, peak.end))
    return overlapping


def _attach_peak_markers(
    words: Sequence[WordToken],
    start_word_idx: int,
    end_word_idx: int,
    heatmap_peaks: Sequence[HeatmapPeak],
    vocal_peaks: Sequence[VocalPeak],
) -> dict[int, list[str]]:
    """Map overlapping heatmap and vocal peaks onto their first matching word index."""
    chunk_start_sec = words[start_word_idx].start
    chunk_end_sec = max(w.end for w in words[start_word_idx : end_word_idx + 1])

    selected_heatmaps = _select_chunk_heatmap_peaks(heatmap_peaks, chunk_start_sec, chunk_end_sec)
    selected_vocals = _select_chunk_vocal_peaks(vocal_peaks, chunk_start_sec, chunk_end_sec)
    if not selected_heatmaps and not selected_vocals:
        return {}

    prefix_max_end: list[float] = []
    running_end = 0.0
    for idx in range(start_word_idx, end_word_idx + 1):
        running_end = max(running_end, words[idx].end)
        prefix_max_end.append(running_end)

    span_len = end_word_idx - start_word_idx + 1
    markers: dict[int, list[str]] = {}

    def _add_marker(peak_start: float, tag: str) -> None:
        if peak_start <= chunk_start_sec:
            target_idx = start_word_idx
        else:
            rel_idx = bisect_right(prefix_max_end, peak_start)
            if rel_idx >= span_len:
                rel_idx = span_len - 1
            target_idx = start_word_idx + rel_idx

        bucket = markers.setdefault(target_idx, [])
        if tag not in bucket:
            bucket.append(tag)

    for peak in selected_heatmaps:
        _add_marker(peak.start, "[HIGH_REPLAY]")
    for peak in selected_vocals:
        _add_marker(peak.start, "[VOCAL_PEAK]")

    return markers


def format_chunk_prompt(
    words: Sequence[WordToken],
    start_word_idx: int,
    end_word_idx: int,
    *,
    heatmap_peaks: Sequence[HeatmapPeak] = (),
    vocal_peaks: Sequence[VocalPeak] = (),
    custom_prompt: str | None = None,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    source_title: str = "",
    target_clips: int | None = None,
) -> str:
    """Format a compact, word-indexed chunk prompt with inline signal markers."""
    if not words:
        raise ValueError("words must not be empty")
    if start_word_idx < 0 or end_word_idx >= len(words) or end_word_idx < start_word_idx:
        raise ValueError(
            f"Invalid word range [{start_word_idx}, {end_word_idx}] for {len(words)} words"
        )

    chunk_start_sec = words[start_word_idx].start
    chunk_end_sec = words[end_word_idx].end
    markers = _attach_peak_markers(
        words,
        start_word_idx,
        end_word_idx,
        heatmap_peaks,
        vocal_peaks,
    )

    tokens_out: list[str] = []
    for idx in range(start_word_idx, end_word_idx + 1):
        word_markers = markers.get(idx)
        if word_markers:
            tokens_out.extend(word_markers)
        cleaned = _clean_word_text(words[idx].word)
        tokens_out.append(f"{idx}:{cleaned}")

    quota_suffix = (
        f" | Target count: up to {target_clips} clips"
        if target_clips is not None
        else ""
    )
    header_lines = [
        (
            f"Window: {chunk_start_sec:.1f}s-{chunk_end_sec:.1f}s | "
            f"Words: {start_word_idx}-{end_word_idx} | "
            f"Target clip: {min_duration_sec:.0f}s-{max_duration_sec:.0f}s"
            f"{quota_suffix}"
        )
    ]
    cleaned_title = " ".join(source_title.split())
    if cleaned_title:
        header_lines.append(f"Title: {cleaned_title[:120]}")

    cleaned_filter = _normalize_custom_prompt(custom_prompt)
    if cleaned_filter:
        header_lines.append(
            f"FILTER FOCUS: {cleaned_filter} (Return ONLY matching story arcs, else clips=[].)"
        )

    header_lines.append("Transcript:")
    header_lines.append(" ".join(tokens_out))
    return "\n".join(header_lines)


def _compute_next_chunk_start(
    words: Sequence[WordToken],
    start_idx: int,
    end_idx: int,
    overlap_sec: float,
) -> int:
    """Advance to the next chunk start index while preserving ``overlap_sec`` and progress."""
    if overlap_sec <= 0.0 or end_idx <= start_idx:
        return end_idx + 1

    chunk_start_sec = words[start_idx].start
    chunk_end_sec = words[end_idx].end
    target_next_start = chunk_end_sec - overlap_sec

    if target_next_start <= chunk_start_sec:
        # Ultra-dense burst shorter than overlap_sec: advance ~half the chunk to guarantee progress.
        next_idx = max(start_idx + 1, (start_idx + end_idx + 1) // 2)
        return min(next_idx, end_idx)

    for idx in range(end_idx, start_idx, -1):
        if words[idx].start <= target_next_start:
            return idx

    return start_idx + 1


def chunk_transcript(
    transcript: Transcript,
    *,
    heatmap_peaks: Sequence[HeatmapPeak] = (),
    vocal_peaks: Sequence[VocalPeak] = (),
    custom_prompt: str | None = None,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    chunk_window_sec: float = DEFAULT_CHUNK_WINDOW_SEC,
    overlap_sec: float = DEFAULT_CHUNK_OVERLAP_SEC,
    max_input_tokens: int = DEFAULT_MAX_CHUNK_INPUT_TOKENS,
    genre: str | None = None,
) -> list[TranscriptChunk]:
    """Split ``transcript.words`` into overlapping chunks capped at ``max_input_tokens``."""
    if chunk_window_sec <= 0.0:
        raise ValueError(f"chunk_window_sec must be > 0, got {chunk_window_sec}")
    if overlap_sec < 0.0:
        raise ValueError(f"overlap_sec must be >= 0, got {overlap_sec}")
    if max_input_tokens <= 0:
        raise ValueError(f"max_input_tokens must be > 0, got {max_input_tokens}")

    words = transcript.words
    if not words:
        return []

    system_prompt = build_system_prompt(
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        custom_prompt=custom_prompt,
        genre=genre,
    )

    def _evaluate(start_idx: int, end_idx: int) -> tuple[str, int]:
        user_prompt = format_chunk_prompt(
            words,
            start_idx,
            end_idx,
            heatmap_peaks=heatmap_peaks,
            vocal_peaks=vocal_peaks,
            custom_prompt=custom_prompt,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
        )
        tokens = estimate_messages_tokens(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        return user_prompt, tokens

    total_words = len(words)
    chunks: list[TranscriptChunk] = []
    start_idx = 0

    while start_idx < total_words:
        window_end_sec = words[start_idx].start + chunk_window_sec
        time_limit_idx = start_idx
        while time_limit_idx + 1 < total_words and words[time_limit_idx + 1].end <= window_end_sec:
            time_limit_idx += 1

        user_prompt, tokens = _evaluate(start_idx, time_limit_idx)
        best_end = time_limit_idx
        best_prompt = user_prompt
        best_tokens = tokens

        if tokens > max_input_tokens:
            min_prompt, min_tokens = _evaluate(start_idx, start_idx)
            if min_tokens > max_input_tokens:
                raise ValueError(
                    f"Single-word prompt at index {start_idx} requires {min_tokens} tokens, "
                    f"exceeding max_input_tokens={max_input_tokens}."
                )

            best_end = start_idx
            best_prompt = min_prompt
            best_tokens = min_tokens

            lo = start_idx + 1
            hi = time_limit_idx - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                mid_prompt, mid_tokens = _evaluate(start_idx, mid)
                if mid_tokens <= max_input_tokens:
                    best_end = mid
                    best_prompt = mid_prompt
                    best_tokens = mid_tokens
                    lo = mid + 1
                else:
                    hi = mid - 1

            # Defensive check against minor marker-length non-monotonicity at boundaries.
            while best_tokens > max_input_tokens and best_end > start_idx:
                best_end -= 1
                best_prompt, best_tokens = _evaluate(start_idx, best_end)

        chunks.append(
            TranscriptChunk(
                chunk_index=len(chunks),
                start_word_idx=start_idx,
                end_word_idx=best_end,
                start_sec=words[start_idx].start,
                end_sec=words[best_end].end,
                word_count=best_end - start_idx + 1,
                system_prompt=system_prompt,
                user_prompt=best_prompt,
                estimated_tokens=best_tokens,
            )
        )

        if best_end >= total_words - 1:
            break

        next_start = _compute_next_chunk_start(words, start_idx, best_end, overlap_sec)
        start_idx = max(start_idx + 1, next_start)

    return chunks


def _build_broll_cues(
    raw_cues: Sequence[LLMBRollCue],
    words: Sequence[WordToken],
    clip_start_idx: int,
    clip_end_idx: int,
    clip_start_sec: float,
    clip_end_sec: float,
) -> list[BRollCue]:
    """Clamp B-roll cues inside ``[clip_start_sec, clip_end_sec]`` and cap at 2 cues."""
    cues: list[BRollCue] = []
    for raw_cue in raw_cues:
        query = " ".join(raw_cue.query.split())
        if not query:
            continue

        c_start_idx = max(clip_start_idx, min(clip_end_idx, raw_cue.start_word_idx))
        c_end_idx = max(c_start_idx, min(clip_end_idx, raw_cue.end_word_idx))

        c_start_sec = max(clip_start_sec, min(clip_end_sec, words[c_start_idx].start))
        c_end_sec = max(c_start_sec, min(clip_end_sec, words[c_end_idx].end))

        cues.append(BRollCue(start=c_start_sec, end=c_end_sec, query=query))
        if len(cues) >= 2:
            break
    return cues


def _format_mmss(seconds: float) -> str:
    """Format a non-negative timestamp in seconds as ``MM:SS``."""
    total_sec = max(0, int(round(seconds)))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def _extract_normalized_tokens(raw_text: str) -> list[str]:
    """Extract lowercase alphanumeric words stripped of punctuation."""
    return _WORD_TOKEN_RE.findall(raw_text.lower())


def _is_dangling_connector(raw_word: str) -> bool:
    """Return True if a boundary word is a dangling connector (and, but, so, because)."""
    tokens = _extract_normalized_tokens(raw_word)
    if not tokens:
        return False
    return tokens[0] in DANGLING_CONNECTORS


def _trim_dangling_boundaries(
    words: Sequence[WordToken],
    start_idx: int,
    end_idx: int,
    *,
    min_idx: int,
    max_idx: int,
    max_trim: int = 3,
) -> tuple[int, int] | None:
    """Trim leading/trailing dangling connectors or return None if still dangling."""
    s = start_idx
    e = end_idx
    trimmed = 0
    while s < e and trimmed < max_trim and _is_dangling_connector(words[s].word):
        s += 1
        trimmed += 1
    trimmed = 0
    while e > s and trimmed < max_trim and _is_dangling_connector(words[e].word):
        e -= 1
        trimmed += 1
    if s < min_idx or e > max_idx or e < s:
        return None
    if _is_dangling_connector(words[s].word) or _is_dangling_connector(words[e].word):
        return None
    return s, e


def _is_boundary_dead_silence(
    ts_sec: float,
    vocal_rms_buckets: Sequence[float] | None,
    *,
    bucket_sec: float = 0.5,
) -> bool:
    """Return True when 4 kHz RMS buckets show dead silence at ``ts_sec``."""
    if not vocal_rms_buckets:
        return False
    max_rms = max(vocal_rms_buckets)
    if max_rms <= 0.0:
        return True
    idx = int(max(0.0, ts_sec) // bucket_sec)
    if idx >= len(vocal_rms_buckets):
        idx = len(vocal_rms_buckets) - 1
    return vocal_rms_buckets[idx] <= max_rms * 0.02


def _compute_speech_signal_evidence(
    clip_start_sec: float,
    clip_end_sec: float,
    *,
    heatmap_peaks: Sequence[HeatmapPeak] = (),
    vocal_peaks: Sequence[VocalPeak] = (),
) -> tuple[tuple[str, ...], str]:
    """Build ``(signals_used, signal_evidence)`` summary for a curated speech clip."""
    signals: list[str] = []
    parts: list[str] = []
    anchor_ts: float | None = None
    best_score = -1.0

    in_heatmap = [
        p
        for p in heatmap_peaks
        if p.intensity > 0.0 and _peak_overlaps_chunk(p.start, p.end, clip_start_sec, clip_end_sec)
    ]
    if in_heatmap:
        top_hm = max(in_heatmap, key=lambda p: p.intensity)
        signals.append("heatmap")
        parts.append("Heatmap peak")
        if top_hm.intensity > best_score:
            best_score = top_hm.intensity
            anchor_ts = max(clip_start_sec, top_hm.start)

    in_vocal = [
        p
        for p in vocal_peaks
        if p.energy > 0.0 and _peak_overlaps_chunk(p.start, p.end, clip_start_sec, clip_end_sec)
    ]
    if in_vocal:
        top_vp = max(in_vocal, key=lambda p: p.energy)
        signals.append("vocal_peak")
        parts.append("vocal spike")
        if top_vp.energy > best_score:
            best_score = top_vp.energy
            anchor_ts = max(clip_start_sec, top_vp.start)

    ts_label = _format_mmss(anchor_ts if anchor_ts is not None else clip_start_sec)
    if parts:
        label = " + ".join(parts)
        evidence = f"{label[0].upper()}{label[1:]} @ {ts_label}"
    else:
        evidence = f"Story arc peak @ {ts_label}"
    return tuple(signals), evidence


def _arc_to_candidate(
    arc: LLMClipArc,
    words: Sequence[WordToken],
    chunk: TranscriptChunk,
    *,
    min_duration_sec: float,
    max_duration_sec: float,
    heatmap_peaks: Sequence[HeatmapPeak] = (),
    vocal_peaks: Sequence[VocalPeak] = (),
    vocal_rms_buckets: Sequence[float] | None = None,
    pre_roll_sec: float = 0.0,
    tail_pad_sec: float = 0.0,
    window_floor_sec: float = 0.0,
    window_ceil_sec: float | None = None,
) -> ClipCandidate | None:
    """Snap an ``LLMClipArc`` onto word boundaries with anti-garbage guards and padding."""
    total_words = len(words)
    if (
        arc.start_word_idx < chunk.start_word_idx
        or arc.end_word_idx > chunk.end_word_idx
        or arc.start_word_idx < 0
        or arc.end_word_idx >= total_words
        or arc.end_word_idx < arc.start_word_idx
    ):
        return None

    trimmed_bounds = _trim_dangling_boundaries(
        words,
        arc.start_word_idx,
        arc.end_word_idx,
        min_idx=chunk.start_word_idx,
        max_idx=chunk.end_word_idx,
    )
    if trimmed_bounds is None:
        return None
    start_idx, end_idx = trimmed_bounds

    raw_start_sec = words[start_idx].start
    raw_end_sec = words[end_idx].end
    if raw_end_sec < raw_start_sec:
        return None

    raw_duration = raw_end_sec - raw_start_sec
    if raw_duration + _DURATION_EPSILON_SEC < min_duration_sec:
        return None
    if raw_duration - _DURATION_EPSILON_SEC > max_duration_sec:
        return None

    if _is_boundary_dead_silence(raw_start_sec, vocal_rms_buckets) or _is_boundary_dead_silence(
        raw_end_sec, vocal_rms_buckets
    ):
        return None

    ceil_sec = window_ceil_sec if window_ceil_sec is not None else max(raw_end_sec, words[-1].end)
    clip_start_sec = round(max(window_floor_sec, raw_start_sec - max(0.0, pre_roll_sec)), 4)
    clip_end_sec = round(min(ceil_sec, raw_end_sec + max(0.0, tail_pad_sec)), 4)
    if clip_end_sec < clip_start_sec:
        return None

    clip_words = list(words[start_idx : end_idx + 1])
    transcript_text = " ".join(
        cleaned for token in clip_words if (cleaned := _clean_word_text(token.word))
    )

    hook_score = min(25, max(0, int(arc.hook)))
    flow_score = min(25, max(0, int(arc.flow)))
    emotion_score = min(25, max(0, int(arc.emotion)))
    shareability_score = min(25, max(0, int(arc.shareability)))
    virality_score = float(min(99, max(0, int(arc.virality_score))))

    hook_banner = " ".join(arc.hook_banner.split())
    emphasis_words = [cleaned for item in arc.emphasis_words if (cleaned := " ".join(item.split()))]
    hashtags = [cleaned for item in arc.hashtags if (cleaned := " ".join(item.split()))]
    broll_cues = _build_broll_cues(
        arc.broll_cues,
        words,
        start_idx,
        end_idx,
        clip_start_sec,
        clip_end_sec,
    )
    signals_used, signal_evidence = _compute_speech_signal_evidence(
        clip_start_sec,
        clip_end_sec,
        heatmap_peaks=heatmap_peaks,
        vocal_peaks=vocal_peaks,
    )

    breakdown = ViralityBreakdown(
        hook=hook_score,
        flow=flow_score,
        emotion=emotion_score,
        shareability=shareability_score,
        composite=virality_score,
        rationale=" ".join(arc.rationale.split()),
    )

    return ClipCandidate(
        clip_id="pending",
        start=clip_start_sec,
        end=clip_end_sec,
        start_word_idx=start_idx,
        end_word_idx=end_idx,
        hook_line=hook_banner,
        hook_banner=hook_banner,
        title=" ".join(arc.title.split()),
        description=" ".join(arc.description.split()),
        hashtags=hashtags,
        emphasis_words=emphasis_words,
        virality_score=virality_score,
        breakdown=breakdown,
        broll_cues=broll_cues,
        transcript_text=transcript_text,
        words=clip_words,
        resolved_curation_mode="speech_groq",
        signals_used=signals_used,
        signal_evidence=signal_evidence,
    )


def _overlap_ratio(first: ClipCandidate, second: ClipCandidate) -> float:
    """Compute intersection / min(duration_a, duration_b) for two clip intervals."""
    intersection = max(0.0, min(first.end, second.end) - max(first.start, second.start))
    if intersection <= 0.0:
        return 0.0
    min_dur = min(first.duration, second.duration)
    if min_dur <= 0.0:
        return 1.0
    return intersection / min_dur


def _temporal_iou(first: ClipCandidate, second: ClipCandidate) -> float:
    """Compute temporal intersection-over-union (IoU) for two clip intervals."""
    intersection = max(0.0, min(first.end, second.end) - max(first.start, second.start))
    if intersection <= 0.0:
        return 0.0
    union = max(first.end, second.end) - min(first.start, second.start)
    if union <= 0.0:
        return 1.0
    return intersection / union


def _meaningful_token_set(text: str) -> set[str]:
    return {tok for tok in _extract_normalized_tokens(text) if tok not in _STOPWORDS}


def _token_similarity(first: ClipCandidate, second: ClipCandidate) -> float:
    """Compute Jaccard similarity over transcript tokens (or title/event tokens if voiceless)."""
    if first.transcript_text.strip() and second.transcript_text.strip():
        a_tokens = _meaningful_token_set(first.transcript_text)
        b_tokens = _meaningful_token_set(second.transcript_text)
        if len(a_tokens) < 6 or len(b_tokens) < 6:
            return 0.0
    else:
        a_tokens = _meaningful_token_set(first.title)
        b_tokens = _meaningful_token_set(second.title)
        if len(a_tokens) < 4 or len(b_tokens) < 4:
            return 0.0
    union_len = len(a_tokens | b_tokens)
    if union_len == 0:
        return 0.0
    return len(a_tokens & b_tokens) / union_len


def _interval_gap_sec(first: ClipCandidate, second: ClipCandidate) -> float:
    """Return non-negative temporal gap (seconds) between two clip intervals."""
    return max(0.0, max(first.start, second.start) - min(first.end, second.end))


def deduplicate_candidates(
    candidates: Sequence[ClipCandidate],
    *,
    overlap_threshold: float = DEFAULT_OVERLAP_DEDUP_RATIO,
    iou_threshold: float = DEFAULT_IOU_DEDUP_THRESHOLD,
    token_similarity_threshold: float = DEFAULT_TOKEN_SIMILARITY_THRESHOLD,
    token_similarity_max_gap_sec: float = DEFAULT_TOKEN_SIMILARITY_MAX_GAP_SEC,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> list[ClipCandidate]:
    """Keep top-scoring diverse candidates via IoU, overlap, and nearby token similarity."""
    ranked = sorted(
        candidates,
        key=lambda clip: (-clip.virality_score, clip.start, clip.end),
    )

    selected: list[ClipCandidate] = []
    for candidate in ranked:
        if any(
            _overlap_ratio(candidate, kept) >= overlap_threshold
            or _temporal_iou(candidate, kept) >= iou_threshold
            or (
                _interval_gap_sec(candidate, kept) <= token_similarity_max_gap_sec
                and _token_similarity(candidate, kept) >= token_similarity_threshold
            )
            for kept in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= max_candidates:
            break

    return [
        clip.model_copy(update={"clip_id": f"clip-{idx:02d}"})
        for idx, clip in enumerate(selected, start=1)
    ]


def _resolve_analyzed_duration(
    transcript: Transcript,
    analyzed_duration_sec: float | None,
) -> float:
    """Resolve the analyzed duration used for duration-scaled clip targets."""
    if analyzed_duration_sec is not None:
        if (
            isinstance(analyzed_duration_sec, bool)
            or not math.isfinite(analyzed_duration_sec)
            or analyzed_duration_sec < 0.0
        ):
            raise ValueError(
                f"analyzed_duration_sec must be finite and >= 0, got {analyzed_duration_sec!r}"
            )
        return float(analyzed_duration_sec)

    if transcript.words:
        word_span = max(0.0, transcript.words[-1].end - transcript.words[0].start)
        if (
            transcript.words[0].start > 60.0
            and transcript.duration_sec >= transcript.words[-1].end - 1e-3
        ):
            return word_span
        return max(float(transcript.duration_sec), word_span)

    return float(transcript.duration_sec)


def curate_highlights(
    transcript: Transcript,
    *,
    heatmap_peaks: Sequence[HeatmapPeak] = (),
    vocal_peaks: Sequence[VocalPeak] = (),
    vocal_rms_buckets: Sequence[float] | None = None,
    custom_prompt: str | None = None,
    settings: AppSettings | None = None,
    provider: LLMProvider | None = None,
    min_duration_sec: float | None = None,
    max_duration_sec: float | None = None,
    max_candidates: int | None = None,
    max_clips: int | None = None,
    analyzed_duration_sec: float | None = None,
    pre_roll_sec: float = 0.0,
    tail_pad_sec: float = 0.0,
    genre: str | None = None,
) -> list[ClipCandidate]:
    """Curate top 20s-75s semantic story-arc ``ClipCandidate`` items in source-clip time."""
    cfg = settings if settings is not None else load_settings()

    eff_min_dur = (
        float(min_duration_sec)
        if min_duration_sec is not None
        else float(cfg.highlight.min_duration_sec)
    )
    eff_max_dur = (
        float(max_duration_sec)
        if max_duration_sec is not None
        else float(cfg.highlight.max_duration_sec)
    )
    eff_duration = _resolve_analyzed_duration(transcript, analyzed_duration_sec)

    if max_clips is not None:
        eff_max_candidates, _ = compute_target_clip_count(eff_duration, override=max_clips)
    elif max_candidates is not None:
        if isinstance(max_candidates, bool) or int(max_candidates) <= 0:
            raise ValueError(f"max_candidates must be > 0, got {max_candidates}")
        eff_max_candidates = int(max_candidates)
    elif cfg.highlight.max_candidates == "auto":
        eff_max_candidates, _ = compute_target_clip_count(eff_duration)
    else:
        eff_max_candidates = int(cfg.highlight.max_candidates)

    if eff_min_dur <= 0.0:
        raise ValueError(f"min_duration_sec must be > 0, got {eff_min_dur}")
    if eff_max_dur < eff_min_dur:
        raise ValueError(
            f"max_duration_sec ({eff_max_dur}) must be >= min_duration_sec ({eff_min_dur})"
        )
    if eff_max_candidates <= 0:
        raise ValueError(f"max_candidates must be > 0, got {eff_max_candidates}")

    if not transcript.words:
        return []

    active_provider = provider if provider is not None else get_llm_provider(cfg)
    window_floor_sec = transcript.words[0].start if transcript.words[0].start > 60.0 else 0.0
    window_ceil_sec = max(float(transcript.duration_sec), transcript.words[-1].end)

    chunks = chunk_transcript(
        transcript,
        heatmap_peaks=heatmap_peaks,
        vocal_peaks=vocal_peaks,
        custom_prompt=custom_prompt,
        min_duration_sec=eff_min_dur,
        max_duration_sec=eff_max_dur,
        genre=genre,
    )
    chunk_quotas = compute_chunk_clip_quotas(
        chunks,
        eff_max_candidates,
        min_duration_sec=eff_min_dur,
    )

    raw_candidates: list[ClipCandidate] = []
    for chunk, quota in zip(chunks, chunk_quotas):
        chunk_system_prompt = build_system_prompt(
            min_duration_sec=eff_min_dur,
            max_duration_sec=eff_max_dur,
            custom_prompt=custom_prompt,
            target_clips=quota,
            genre=genre,
        )
        batch = active_provider.generate_structured(
            system_prompt=chunk_system_prompt,
            user_prompt=chunk.user_prompt,
            response_model=LLMHighlightBatch,
            temperature=cfg.llm.temperature,
            max_completion_tokens=cfg.llm.max_completion_tokens,
        )
        for arc in batch.clips:
            candidate = _arc_to_candidate(
                arc,
                transcript.words,
                chunk,
                min_duration_sec=eff_min_dur,
                max_duration_sec=eff_max_dur,
                heatmap_peaks=heatmap_peaks,
                vocal_peaks=vocal_peaks,
                vocal_rms_buckets=vocal_rms_buckets,
                pre_roll_sec=pre_roll_sec,
                tail_pad_sec=tail_pad_sec,
                window_floor_sec=window_floor_sec,
                window_ceil_sec=window_ceil_sec,
            )
            if candidate is not None:
                raw_candidates.append(candidate)

    return deduplicate_candidates(
        raw_candidates,
        overlap_threshold=DEFAULT_OVERLAP_DEDUP_RATIO,
        max_candidates=eff_max_candidates,
    )


__all__ = [
    "DANGLING_CONNECTORS",
    "DEFAULT_CHUNK_OVERLAP_SEC",
    "DEFAULT_CHUNK_WINDOW_SEC",
    "DEFAULT_IOU_DEDUP_THRESHOLD",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MAX_CHUNK_INPUT_TOKENS",
    "DEFAULT_MAX_DURATION_SEC",
    "DEFAULT_MIN_DURATION_SEC",
    "DEFAULT_OVERLAP_DEDUP_RATIO",
    "DEFAULT_PRE_ROLL_SEC",
    "DEFAULT_TAIL_PAD_SEC",
    "DEFAULT_TOKEN_SIMILARITY_MAX_GAP_SEC",
    "DEFAULT_TOKEN_SIMILARITY_THRESHOLD",
    "LLMBRollCue",
    "LLMClipArc",
    "LLMHighlightBatch",
    "TranscriptChunk",
    "build_system_prompt",
    "chunk_transcript",
    "compute_chunk_clip_quotas",
    "compute_target_clip_count",
    "curate_highlights",
    "deduplicate_candidates",
    "format_chunk_prompt",
]
