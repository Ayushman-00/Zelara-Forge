"""Jump-cut silence and filler-word detection operating in source-clip time."""

from __future__ import annotations

import math
import string
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.contracts import KeepInterval, WordToken

DEFAULT_MIN_SILENCE_SEC: float = 0.55
DEFAULT_BREATH_BUFFER_SEC: float = 0.10
DEFAULT_FILLER_WORDS: frozenset[str] = frozenset({"um", "uh", "uhh", "umm"})

_GAP_EPS_SEC = 1e-9
_MIN_INTERVAL_DURATION_SEC = 1e-9
_STRIP_CHARS = (
    string.punctuation
    + string.whitespace
    + "\u2018\u2019\u201c\u201d\u2026\u2013\u2014\u00ab\u00bb\u201e"
)


@dataclass
class _SpeechRun:
    """Mutable intermediate speech run bounded by adjacent filler barriers."""

    start: float
    end: float
    prev_filler_end: float | None = None
    next_filler_start: float | None = None


def _normalize_token_text(raw: str) -> str:
    """Strip surrounding whitespace/punctuation and lowercase a word token."""
    return raw.strip(_STRIP_CHARS).lower()


def _normalize_filler_words(filler_words: Iterable[str] | None) -> frozenset[str]:
    """Normalize a collection of filler tokens into a lowercase frozenset."""
    if filler_words is None:
        return DEFAULT_FILLER_WORDS
    return frozenset(
        cleaned for token in filler_words if (cleaned := _normalize_token_text(str(token)))
    )


def _validate_non_negative_finite(value: float, name: str) -> float:
    """Validate that a numeric parameter is finite and non-negative."""
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return numeric


def is_filler_word(
    word: WordToken | str,
    filler_words: Iterable[str] | None = DEFAULT_FILLER_WORDS,
) -> bool:
    """Return True when ``word`` matches ``filler_words`` after punctuation/case normalization."""
    if isinstance(word, WordToken):
        raw_text = word.word
    elif isinstance(word, str):
        raw_text = word
    else:
        raise TypeError(f"Expected WordToken or str, got {type(word).__name__}")

    normalized = _normalize_token_text(raw_text)
    if not normalized:
        return False
    return normalized in _normalize_filler_words(filler_words)


def filter_filler_words(
    words: Sequence[WordToken],
    filler_words: Iterable[str] | None = DEFAULT_FILLER_WORDS,
) -> list[WordToken]:
    """Return a list of non-filler ``WordToken``s preserving input order."""
    filler_set = _normalize_filler_words(filler_words)
    return [token for token in words if _normalize_token_text(token.word) not in filler_set]


def _subtract_cut_spans(
    start: float,
    end: float,
    cut_spans: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract positive-duration cut spans from ``[start, end]``."""
    fragments: list[tuple[float, float]] = [(start, end)]
    for cut_start, cut_end in cut_spans:
        next_fragments: list[tuple[float, float]] = []
        for frag_start, frag_end in fragments:
            if cut_end <= frag_start + _GAP_EPS_SEC or cut_start >= frag_end - _GAP_EPS_SEC:
                next_fragments.append((frag_start, frag_end))
                continue
            if cut_start > frag_start + _MIN_INTERVAL_DURATION_SEC:
                next_fragments.append((frag_start, cut_start))
            if cut_end < frag_end - _MIN_INTERVAL_DURATION_SEC:
                next_fragments.append((cut_end, frag_end))
        fragments = next_fragments
        if not fragments:
            break
    return fragments


def detect_keep_intervals(
    words: Sequence[WordToken],
    *,
    clip_start: float | None = None,
    clip_end: float | None = None,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    breath_buffer_sec: float = DEFAULT_BREATH_BUFFER_SEC,
    filler_words: Iterable[str] | None = DEFAULT_FILLER_WORDS,
) -> list[KeepInterval]:
    """Detect kept speech intervals in source-clip time by cutting dead air and fillers.

    Consecutive kept non-filler words separated by at most ``min_silence_sec`` (with no
    intervening filler word) are grouped into speech runs. Each run is expanded by
    ``breath_buffer_sec`` on both sides, clamped to ``[clip_start, clip_end]`` and bounded
    away from removed filler intervals so filler words are never merged back in.
    """
    silence_limit = _validate_non_negative_finite(min_silence_sec, "min_silence_sec")
    breath_pad = _validate_non_negative_finite(breath_buffer_sec, "breath_buffer_sec")

    resolved_start = (
        0.0 if clip_start is None else _validate_non_negative_finite(clip_start, "clip_start")
    )
    resolved_end = (
        None if clip_end is None else _validate_non_negative_finite(clip_end, "clip_end")
    )

    if resolved_end is not None and resolved_end <= resolved_start:
        return []

    upper_bound = math.inf if resolved_end is None else resolved_end

    def _empty_or_all_filler_fallback() -> list[KeepInterval]:
        if resolved_end is not None and resolved_end > resolved_start:
            return [KeepInterval(start=round(resolved_start, 9), end=round(resolved_end, 9))]
        return []

    if not words:
        return _empty_or_all_filler_fallback()

    filler_set = _normalize_filler_words(filler_words)
    sorted_words = sorted(words, key=lambda token: (token.start, token.end))

    clipped_tokens: list[tuple[float, float, bool]] = []
    for token in sorted_words:
        is_interior_point = (
            token.start == token.end and resolved_start < token.start < upper_bound
        )
        if not is_interior_point and (token.end <= resolved_start or token.start >= upper_bound):
            continue

        eff_start = max(token.start, resolved_start)
        eff_end = min(token.end, upper_bound)
        if eff_end < eff_start:
            continue

        cleaned = _normalize_token_text(token.word)
        token_is_filler = bool(cleaned) and cleaned in filler_set
        clipped_tokens.append((eff_start, eff_end, token_is_filler))

    if not clipped_tokens:
        return _empty_or_all_filler_fallback()

    # Split runs on gaps > min_silence_sec AND across any intervening filler word.
    runs: list[_SpeechRun] = []
    positive_filler_spans: list[tuple[float, float]] = []
    last_filler_end: float | None = None
    active_run: _SpeechRun | None = None

    for eff_start, eff_end, token_is_filler in clipped_tokens:
        if token_is_filler:
            if eff_end - eff_start > _MIN_INTERVAL_DURATION_SEC:
                positive_filler_spans.append((eff_start, eff_end))
            if active_run is not None:
                active_run.next_filler_start = eff_start
                active_run = None
            last_filler_end = eff_end if last_filler_end is None else max(last_filler_end, eff_end)
            continue

        if active_run is None:
            active_run = _SpeechRun(start=eff_start, end=eff_end, prev_filler_end=last_filler_end)
            runs.append(active_run)
            continue

        if eff_start - active_run.end <= silence_limit + _GAP_EPS_SEC:
            active_run.end = max(active_run.end, eff_end)
        else:
            active_run = _SpeechRun(start=eff_start, end=eff_end, prev_filler_end=last_filler_end)
            runs.append(active_run)

    if not runs:
        return _empty_or_all_filler_fallback()

    positive_filler_spans.sort()
    expanded_intervals: list[tuple[float, float]] = []

    for run in runs:
        exp_start = max(resolved_start, run.start - breath_pad)
        if run.prev_filler_end is not None:
            exp_start = max(exp_start, run.prev_filler_end)

        exp_end = min(upper_bound, run.end + breath_pad)
        if run.next_filler_start is not None:
            exp_end = min(exp_end, run.next_filler_start)

        if exp_end - exp_start <= _MIN_INTERVAL_DURATION_SEC:
            continue

        for frag_start, frag_end in _subtract_cut_spans(exp_start, exp_end, positive_filler_spans):
            if frag_end - frag_start > _MIN_INTERVAL_DURATION_SEC:
                expanded_intervals.append((frag_start, frag_end))

    if not expanded_intervals:
        return _empty_or_all_filler_fallback()

    expanded_intervals.sort()
    merged: list[tuple[float, float]] = []
    for seg_start, seg_end in expanded_intervals:
        if not merged or seg_start > merged[-1][1] + _GAP_EPS_SEC:
            merged.append((seg_start, seg_end))
        else:
            prev_s, prev_e = merged[-1]
            merged[-1] = (prev_s, max(prev_e, seg_end))

    return [
        KeepInterval(start=round(s, 9), end=round(e, 9))
        for s, e in merged
        if round(e, 9) > round(s, 9)
    ]


__all__ = [
    "DEFAULT_BREATH_BUFFER_SEC",
    "DEFAULT_FILLER_WORDS",
    "DEFAULT_MIN_SILENCE_SEC",
    "detect_keep_intervals",
    "filter_filler_words",
    "is_filler_word",
]
