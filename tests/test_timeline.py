"""Tests for jump-cut silence/filler detection and deterministic TimelineMapper."""

from __future__ import annotations

import math

import pytest

from src.contracts import BRollCue, KeepInterval, LayoutKeyframe, LayoutPlan, WordToken
from src.jumpcut import (
    DEFAULT_BREATH_BUFFER_SEC,
    DEFAULT_FILLER_WORDS,
    DEFAULT_MIN_SILENCE_SEC,
    detect_keep_intervals,
    filter_filler_words,
    is_filler_word,
)
from src.reframer import TimelineMapperProtocol, serialize_sendcmd
from src.timeline import TimelineMapper


def _word(text: str, start: float, end: float, prob: float | None = 0.95) -> WordToken:
    return WordToken(word=text, start=start, end=end, probability=prob)


class TestFillerWordHelpers:
    """Tests for punctuation/case-insensitive filler word matching and filtering."""

    def test_default_filler_words_and_normalization(self) -> None:
        assert DEFAULT_FILLER_WORDS == frozenset({"um", "uh", "uhh", "umm"})
        for variant in (
            "um",
            "UM",
            "Uh,",
            "...uhh?!",
            '"umm."',
            "(Um)",
            "—UHH—",
            "“um,”",
            " umm... ",
        ):
            assert is_filler_word(variant) is True
            assert is_filler_word(_word(variant, 1.0, 1.2)) is True

        for non_filler in ("umbrella", "uh-uh", "human", "humming", "", "...", "hello!"):
            assert is_filler_word(non_filler) is False
            assert is_filler_word(_word(non_filler, 1.0, 1.2)) is False

    def test_custom_and_empty_filler_word_sets(self) -> None:
        assert is_filler_word("like,", filler_words={"LIKE", "actually"}) is True
        assert is_filler_word("um", filler_words={"like"}) is False
        assert is_filler_word("um", filler_words=frozenset()) is False
        assert is_filler_word("um", filler_words=None) is True

    def test_filter_filler_words_preserves_order_and_metadata(self) -> None:
        tokens = [
            _word("So", 0.5, 0.8, 0.99),
            _word("Um,", 0.9, 1.1, 0.40),
            _word("we", 1.15, 1.35, 0.98),
            _word("uhh...", 1.4, 1.65, 0.50),
            _word("shipped", 1.7, 2.1, 0.97),
        ]
        kept = filter_filler_words(tokens)
        assert [t.word for t in kept] == ["So", "we", "shipped"]
        assert kept[0] == tokens[0]
        assert kept[2] == tokens[4]


class TestDetectKeepIntervals:
    """Tests for dead-air detection, filler splitting, breath buffers, and clamping."""

    def test_dead_air_threshold_and_breath_buffer(self) -> None:
        assert DEFAULT_MIN_SILENCE_SEC == 0.55
        assert DEFAULT_BREATH_BUFFER_SEC == 0.10

        words = [
            _word("First", 1.00, 1.40),
            # Exact 0.55s boundary gap (tests float stability: 1.95 - 1.40) -> stay together
            _word("pair", 1.95, 2.30),
            # 0.56s gap (> 0.55s) -> split into a new KeepInterval
            _word("second", 2.86, 3.20),
        ]
        keeps = detect_keep_intervals(words, clip_start=0.0, clip_end=5.0)
        assert keeps == [
            KeepInterval(start=0.90, end=2.40),
            KeepInterval(start=2.76, end=3.30),
        ]

    def test_breath_buffer_clamped_to_clip_bounds(self) -> None:
        words = [
            _word("Start", 0.04, 0.50),
            _word("End", 1.50, 1.96),
        ]
        keeps = detect_keep_intervals(words, clip_start=0.0, clip_end=2.0)
        assert keeps == [
            KeepInterval(start=0.0, end=0.60),
            KeepInterval(start=1.40, end=2.0),
        ]

    def test_filler_between_close_words_splits_run_and_bounds_breath_buffer(self) -> None:
        # Raw gap between "So" (end=1.20) and "basically" (start=1.50) is 0.30s <= 0.55s,
        # yet "Um," sits between them and MUST split the speech run and stay excluded.
        words = [
            _word("So", 1.00, 1.20),
            _word("Um,", 1.25, 1.45),
            _word("basically", 1.50, 1.90),
        ]
        keeps = detect_keep_intervals(words, clip_start=0.0, clip_end=3.0)
        assert keeps == [
            KeepInterval(start=0.90, end=1.25),
            KeepInterval(start=1.45, end=2.00),
        ]
        # Verify filler interval [1.25, 1.45] is strictly excluded even with larger breath buffer.
        large_pad_keeps = detect_keep_intervals(
            words,
            clip_start=0.0,
            clip_end=3.0,
            breath_buffer_sec=0.50,
        )
        assert large_pad_keeps == [
            KeepInterval(start=0.50, end=1.25),
            KeepInterval(start=1.45, end=2.40),
        ]

    def test_leading_trailing_and_consecutive_fillers(self) -> None:
        words = [
            _word("Uhh...", 0.10, 0.40),
            _word("Watch", 0.45, 0.80),
            _word("um", 0.85, 1.00),
            _word("uh", 1.05, 1.20),
            _word("this", 1.25, 1.60),
            _word("umm!", 1.62, 1.90),
        ]
        keeps = detect_keep_intervals(words, clip_start=0.0, clip_end=2.0)
        assert keeps == [
            KeepInterval(start=0.40, end=0.85),
            KeepInterval(start=1.20, end=1.62),
        ]

    def test_overlapping_breath_buffers_merge_when_no_filler_between(self) -> None:
        words = [
            _word("One", 1.00, 1.20),
            _word("two", 1.80, 2.00),  # gap 0.60s > 0.55s, separate runs
        ]
        # With breath_buffer_sec=0.35: [0.65, 1.55] and [1.45, 2.35] overlap -> merge.
        keeps = detect_keep_intervals(
            words,
            clip_start=0.0,
            clip_end=3.0,
            min_silence_sec=0.55,
            breath_buffer_sec=0.35,
        )
        assert keeps == [KeepInterval(start=0.65, end=2.35)]

    def test_clip_window_filters_outside_words_and_clips_boundary_words(self) -> None:
        words = [
            _word("after", 20.0, 21.0),
            _word("um", 11.0, 11.3),
            _word("inside", 9.9, 10.4),
            _word("before", 1.0, 2.0),
        ]
        keeps = detect_keep_intervals(words, clip_start=10.0, clip_end=15.0)
        assert keeps == [KeepInterval(start=10.0, end=10.5)]

    def test_unbounded_clip_end_preserves_trailing_breath_buffer(self) -> None:
        words = [
            _word("world", 1.60, 2.00),
            _word("Hello", 1.00, 1.40),
        ]
        keeps = detect_keep_intervals(words)
        assert keeps == [KeepInterval(start=0.90, end=2.10)]

    def test_empty_and_all_filler_edge_cases(self) -> None:
        assert detect_keep_intervals([]) == []
        assert detect_keep_intervals([], clip_start=1.0, clip_end=5.0) == [
            KeepInterval(start=1.0, end=5.0)
        ]
        assert detect_keep_intervals([], clip_start=5.0, clip_end=5.0) == []
        assert detect_keep_intervals([], clip_start=6.0, clip_end=4.0) == []

        all_fillers = [_word("um", 1.0, 1.3), _word("Uhh?", 1.5, 1.8)]
        assert detect_keep_intervals(all_fillers) == []
        assert detect_keep_intervals(all_fillers, clip_start=0.0, clip_end=4.0) == [
            KeepInterval(start=0.0, end=4.0)
        ]

    def test_invalid_parameters_raise(self) -> None:
        with pytest.raises(ValueError):
            detect_keep_intervals([], min_silence_sec=-0.1)
        with pytest.raises(ValueError):
            detect_keep_intervals([], breath_buffer_sec=math.nan)
        with pytest.raises(ValueError):
            detect_keep_intervals([], clip_start=-1.0, clip_end=2.0)


class TestTimelineMapper:
    """Tests for TimelineMapper normalization, mapping, unmapping, and contract integration."""

    def test_normalization_sorting_merging_and_validation(self) -> None:
        mapper = TimelineMapper(
            [
                (5.0, 7.0),
                KeepInterval(start=1.0, end=2.5),
                (2.5, 3.0),  # adjacent -> merges with (1.0, 2.5)
                (2.0, 2.8),  # overlapping -> merges into (1.0, 3.0)
            ]
        )
        assert isinstance(mapper, TimelineMapperProtocol)
        assert mapper.kept_intervals == (
            KeepInterval(start=1.0, end=3.0),
            KeepInterval(start=5.0, end=7.0),
        )
        assert mapper.output_duration == pytest.approx(4.0)

        empty_mapper = TimelineMapper([])
        assert isinstance(empty_mapper, TimelineMapperProtocol)
        assert empty_mapper.kept_intervals == ()
        assert empty_mapper.output_duration == 0.0
        assert empty_mapper.map_time(1.0) is None
        assert empty_mapper.unmap_time(0.0) is None
        assert empty_mapper.clamp_time(1.0) == 0.0

        for bad_intervals in (
            [(2.0, 2.0)],
            [(3.0, 1.0)],
            [(-0.5, 1.0)],
            [(0.0, math.inf)],
        ):
            with pytest.raises(ValueError):
                TimelineMapper(bad_intervals)
        with pytest.raises(TypeError):
            TimelineMapper(["bad"])  # type: ignore[list-item]

    def test_map_time_cuts_and_epsilon_boundaries(self) -> None:
        mapper = TimelineMapper([(1.0, 3.0), (5.0, 8.0)])
        assert mapper.output_duration == pytest.approx(5.0)

        assert mapper.map_time(0.5) is None
        assert mapper.map_time(1.0 - 2e-6) is None
        assert mapper.map_time(1.0 - 5e-7) == pytest.approx(0.0)
        assert mapper.map_time(1.0) == pytest.approx(0.0)
        assert mapper.map_time(2.25) == pytest.approx(1.25)
        assert mapper.map_time(3.0) == pytest.approx(2.0)
        assert mapper.map_time(3.0 + 5e-7) == pytest.approx(2.0)
        assert mapper.map_time(3.0 + 2e-6) is None
        assert mapper.map_time(4.0) is None
        assert mapper.map_time(5.0 - 5e-7) == pytest.approx(2.0)
        assert mapper.map_time(5.0) == pytest.approx(2.0)
        assert mapper.map_time(8.0) == pytest.approx(5.0)
        assert mapper.map_time(8.0 + 5e-7) == pytest.approx(5.0)
        assert mapper.map_time(8.5) is None
        assert mapper.map_time(math.nan) is None

    def test_map_interval_and_map_intervals(self) -> None:
        mapper = TimelineMapper([(1.0, 3.0), (5.0, 8.0), (10.0, 12.0)])
        assert mapper.map_intervals(3.1, 4.9) == []
        assert mapper.map_interval(3.1, 4.9) is None
        assert mapper.map_interval(3.0, 5.0) is None
        assert mapper.map_interval(2.0, 2.0) is None

        # Partially overlapping first interval
        assert mapper.map_intervals(0.0, 2.0) == [(0.0, 1.0)]
        assert mapper.map_interval(0.0, 2.0) == (0.0, 1.0)

        # Spanning across two cuts
        assert mapper.map_intervals(2.0, 11.0) == [
            (1.0, 2.0),
            (2.0, 5.0),
            (5.0, 6.0),
        ]
        assert mapper.map_interval(2.0, 11.0) == (1.0, 6.0)

    def test_map_words_and_map_broll_cues(self) -> None:
        mapper = TimelineMapper([(1.0, 3.0), (5.0, 8.0)])
        words = [
            _word("pre_cut", 0.2, 0.8),
            _word("clipped_head", 0.8, 1.4),
            _word("inside", 1.5, 2.5),
            _word("um", 3.2, 4.8),
            _word("clipped_tail", 7.6, 8.5),
            _word("post_cut", 8.5, 9.5),
        ]
        mapped_words = mapper.map_words(words)
        assert [w.word for w in mapped_words] == ["clipped_head", "inside", "clipped_tail"]
        assert (mapped_words[0].start, mapped_words[0].end) == pytest.approx((0.0, 0.4))
        assert (mapped_words[1].start, mapped_words[1].end) == pytest.approx((0.5, 1.5))
        assert (mapped_words[2].start, mapped_words[2].end) == pytest.approx((4.6, 5.0))
        # Original frozen inputs remain untouched
        assert words[1].start == 0.8

        cues = [
            BRollCue(start=3.5, end=4.5, query="dropped", asset_path="a.mp4", opacity=0.8),
            BRollCue(
                start=2.5,
                end=6.0,
                query="rocket launch",
                asset_path="rocket.mp4",
                asset_url="https://example.com/rocket.mp4",
                opacity=0.9,
            ),
        ]
        mapped_cues = mapper.map_broll_cues(cues)
        assert len(mapped_cues) == 1
        assert (mapped_cues[0].start, mapped_cues[0].end) == pytest.approx((1.5, 3.0))
        assert mapped_cues[0].query == "rocket launch"
        assert mapped_cues[0].asset_path == "rocket.mp4"
        assert mapped_cues[0].opacity == 0.9

    def test_clamp_time_and_unmap_time(self) -> None:
        mapper = TimelineMapper([(1.0, 3.0), (5.0, 8.0)])
        assert mapper.clamp_time(0.2) == pytest.approx(0.0)
        assert mapper.clamp_time(1.5) == pytest.approx(0.5)
        assert mapper.clamp_time(4.0) == pytest.approx(2.0)
        assert mapper.clamp_time(6.5) == pytest.approx(3.5)
        assert mapper.clamp_time(12.0) == pytest.approx(5.0)

        assert mapper.unmap_time(-0.1) is None
        assert mapper.unmap_time(5.1) is None
        assert mapper.unmap_time(-5e-7) == pytest.approx(1.0)
        assert mapper.unmap_time(0.0) == pytest.approx(1.0)
        assert mapper.unmap_time(1.5) == pytest.approx(2.5)
        assert mapper.unmap_time(2.0) == pytest.approx(5.0)
        assert mapper.unmap_time(3.5) == pytest.approx(6.5)
        assert mapper.unmap_time(5.0) == pytest.approx(8.0)
        assert mapper.unmap_time(5.0 + 5e-7) == pytest.approx(8.0)

        for t_source in (1.0, 1.75, 2.9, 5.2, 7.9, 8.0):
            t_out = mapper.map_time(t_source)
            assert t_out is not None
            assert mapper.map_time(mapper.unmap_time(t_out)) == pytest.approx(t_out)  # type: ignore[arg-type]

    def test_integration_with_reframer_serialize_sendcmd(self) -> None:
        # Speech with a close filler ("um") and a >0.55s dead-air silence gap.
        words = [
            _word("Hey", 0.50, 0.80),
            _word("um,", 0.90, 1.15),
            _word("look", 1.25, 1.60),
            _word("now", 2.50, 2.90),  # 0.90s gap after "look" -> split
        ]
        keeps = detect_keep_intervals(words, clip_start=0.0, clip_end=3.2)
        assert keeps == [
            KeepInterval(start=0.40, end=0.90),
            KeepInterval(start=1.15, end=1.70),
            KeepInterval(start=2.40, end=3.00),
        ]

        mapper = TimelineMapper(keeps)
        assert mapper.output_duration == pytest.approx(1.65)

        plan = LayoutPlan(
            clip_id="jumpcut-sendcmd",
            source_width=1920,
            source_height=1080,
            target_width=1080,
            target_height=1920,
            keyframes=[
                LayoutKeyframe(timestamp=0.20, center_x=0.10),  # cut (leading silence)
                LayoutKeyframe(timestamp=0.60, center_x=0.25),  # kept -> output 0.200
                LayoutKeyframe(timestamp=1.00, center_x=0.50),  # cut (filler "um,")
                LayoutKeyframe(timestamp=1.40, center_x=0.75),  # kept -> output 0.750
                LayoutKeyframe(timestamp=2.00, center_x=0.40),  # cut (dead-air silence)
                LayoutKeyframe(timestamp=2.70, center_x=0.90),  # kept -> output 1.350
            ],
        )
        script = serialize_sendcmd(plan, timeline_mapper=mapper)
        lines = script.strip().splitlines()
        assert len(lines) == 3
        assert lines[0].startswith("0.200 [enter] crop@cam x ")
        assert lines[1].startswith("0.750 [enter] crop@cam x ")
        assert lines[2].startswith("1.350 [enter] crop@cam x ")
        for line in lines:
            assert "crop@cam w " not in line
            assert "crop@cam h " not in line
