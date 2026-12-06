"""Deterministic source-clip <-> post-jump-cut output timeline mapping."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from typing import TypeVar

from src.contracts import BRollCue, KeepInterval, WordToken

_BOUNDARY_EPS_SEC = 1e-6
_MERGE_EPS_SEC = 1e-9
_OVERLAP_EPS_SEC = 1e-9

_TimedModelT = TypeVar("_TimedModelT", WordToken, BRollCue)


def _coerce_interval(item: KeepInterval | tuple[float, float]) -> tuple[float, float]:
    """Validate and coerce a KeepInterval or (start, end) tuple into raw float bounds."""
    if isinstance(item, KeepInterval):
        start_raw, end_raw = item.start, item.end
    elif isinstance(item, tuple) and len(item) == 2:
        start_raw, end_raw = item
    else:
        raise TypeError(
            f"Expected KeepInterval or 2-tuple (start, end), got {type(item).__name__}"
        )

    start = float(start_raw)
    end = float(end_raw)
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(f"Keep interval bounds must be finite, got ({start_raw!r}, {end_raw!r})")
    if start < 0.0 or end < 0.0:
        raise ValueError(f"Keep interval bounds must be >= 0.0, got ({start}, {end})")
    if end <= start:
        raise ValueError(f"Keep interval end must be > start, got ({start}, {end})")
    return (start, end)


class TimelineMapper:
    """Deterministic piecewise-linear mapper from source-clip time to post-jump-cut output time.

    Conforms structurally to ``src.reframer.TimelineMapperProtocol``.
    """

    def __init__(self, keep_intervals: Sequence[KeepInterval | tuple[float, float]]) -> None:
        raw_intervals = [_coerce_interval(item) for item in keep_intervals]
        raw_intervals.sort()

        merged: list[tuple[float, float]] = []
        for start, end in raw_intervals:
            if not merged or start > merged[-1][1] + _MERGE_EPS_SEC:
                merged.append((start, end))
            else:
                prev_start, prev_end = merged[-1]
                merged[-1] = (prev_start, max(prev_end, end))

        self._kept_intervals: tuple[KeepInterval, ...] = tuple(
            KeepInterval(start=round(s, 9), end=round(e, 9)) for s, e in merged
        )
        self._starts: tuple[float, ...] = tuple(k.start for k in self._kept_intervals)
        self._ends: tuple[float, ...] = tuple(k.end for k in self._kept_intervals)

        offsets: list[float] = []
        cursor = 0.0
        for interval in self._kept_intervals:
            offsets.append(cursor)
            cursor = round(cursor + interval.duration, 9)

        self._offsets: tuple[float, ...] = tuple(offsets)
        self._output_duration: float = cursor

    @property
    def kept_intervals(self) -> tuple[KeepInterval, ...]:
        """Return normalized, sorted, merged kept intervals in source-clip time."""
        return self._kept_intervals

    @property
    def output_duration(self) -> float:
        """Return total duration of the post-jump-cut output timeline in seconds."""
        return self._output_duration

    def map_time(self, source_time: float) -> float | None:
        """Map source-clip timestamp ``source_time`` to output timeline seconds, or None if cut."""
        if not self._kept_intervals or not math.isfinite(source_time):
            return None

        t = float(source_time)
        idx = bisect_right(self._starts, t) - 1

        if idx >= 0 and self._starts[idx] <= t <= self._ends[idx]:
            return round(max(0.0, self._offsets[idx] + (t - self._starts[idx])), 9)

        # Handle boundary endpoints cleanly within epsilon 1e-6.
        best_dist = math.inf
        best_out: float | None = None

        if idx >= 0:
            dist_right_edge = t - self._ends[idx]
            if 0.0 <= dist_right_edge <= _BOUNDARY_EPS_SEC:
                best_dist = dist_right_edge
                best_out = self._offsets[idx] + self._kept_intervals[idx].duration

        next_idx = idx + 1
        if next_idx < len(self._kept_intervals):
            dist_left_edge = self._starts[next_idx] - t
            if 0.0 <= dist_left_edge <= _BOUNDARY_EPS_SEC and dist_left_edge < best_dist:
                best_out = self._offsets[next_idx]

        return round(max(0.0, best_out), 9) if best_out is not None else None

    def map_intervals(self, start: float, end: float) -> list[tuple[float, float]]:
        """Map source range ``[start, end]`` onto clipped post-jump-cut output segments."""
        s = float(start)
        e = float(end)
        if not (math.isfinite(s) and math.isfinite(e)):
            raise ValueError(f"Interval bounds must be finite, got ({start!r}, {end!r})")
        if e < s:
            raise ValueError(f"end ({end}) must be >= start ({start})")
        if not self._kept_intervals or e <= s:
            return []

        mapped: list[tuple[float, float]] = []
        idx = bisect_left(self._ends, s)
        count = len(self._kept_intervals)

        while idx < count and self._starts[idx] < e:
            ov_start = max(s, self._starts[idx])
            ov_end = min(e, self._ends[idx])
            if ov_end - ov_start > _OVERLAP_EPS_SEC:
                out_start = round(max(0.0, self._offsets[idx] + (ov_start - self._starts[idx])), 9)
                out_end = round(
                    max(out_start, self._offsets[idx] + (ov_end - self._starts[idx])),
                    9,
                )
                if out_end > out_start:
                    mapped.append((out_start, out_end))
            idx += 1

        return mapped

    def map_interval(self, start: float, end: float) -> tuple[float, float] | None:
        """Map source range ``[start, end]`` to its spanned ``(out_start, out_end)`` or None."""
        pieces = self.map_intervals(start, end)
        if not pieces:
            return None
        return (pieces[0][0], pieces[-1][1])

    def _map_timed_models(self, items: Sequence[_TimedModelT]) -> list[_TimedModelT]:
        """Remap immutable timed Pydantic contracts onto output timeline, dropping cut items."""
        mapped_items: list[_TimedModelT] = []
        for item in items:
            mapped = self.map_interval(item.start, item.end)
            if mapped is None:
                continue
            out_start = max(0.0, mapped[0])
            out_end = max(out_start, mapped[1])
            if out_end <= out_start:
                continue
            mapped_items.append(item.model_copy(update={"start": out_start, "end": out_end}))
        return mapped_items

    def map_words(self, words: Sequence[WordToken]) -> list[WordToken]:
        """Filter and remap ``WordToken``s onto the output timeline via ``model_copy``."""
        return self._map_timed_models(words)

    def map_broll_cues(self, cues: Sequence[BRollCue]) -> list[BRollCue]:
        """Filter and remap ``BRollCue``s onto the output timeline via ``model_copy``."""
        return self._map_timed_models(cues)

    def clamp_time(self, source_time: float) -> float:
        """Project ``source_time`` monotonically onto ``[0.0, output_duration]``."""
        if not math.isfinite(source_time):
            raise ValueError(f"source_time must be finite, got {source_time!r}")
        if not self._kept_intervals:
            return 0.0

        t = float(source_time)
        idx = bisect_right(self._starts, t) - 1
        if idx < 0:
            return 0.0
        if t <= self._ends[idx]:
            return round(max(0.0, self._offsets[idx] + (t - self._starts[idx])), 9)
        return round(self._offsets[idx] + self._kept_intervals[idx].duration, 9)

    def unmap_time(self, output_time: float) -> float | None:
        """Map output timeline timestamp ``output_time`` back to source-clip time, or None."""
        if not self._kept_intervals or not math.isfinite(output_time):
            return None

        t = float(output_time)
        if t < -_BOUNDARY_EPS_SEC or t > self._output_duration + _BOUNDARY_EPS_SEC:
            return None

        clamped = min(self._output_duration, max(0.0, t))
        idx = bisect_right(self._offsets, clamped) - 1
        idx = max(0, min(idx, len(self._kept_intervals) - 1))

        local_offset = clamped - self._offsets[idx]
        source_time = min(self._ends[idx], self._starts[idx] + local_offset)
        return round(max(0.0, source_time), 9)


__all__ = ["TimelineMapper"]
