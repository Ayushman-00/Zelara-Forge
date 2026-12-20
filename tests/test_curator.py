"""Tests for semantic story-arc highlight curation, chunking, and strict schemas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from src.config import AppSettings, HighlightConfig, load_settings
from src.contracts import (
    ClipCandidate,
    HeatmapPeak,
    Transcript,
    ViralityBreakdown,
    VocalPeak,
    WordToken,
)
from src.curator import (
    LLMBRollCue,
    LLMClipArc,
    LLMHighlightBatch,
    chunk_transcript,
    compute_chunk_clip_quotas,
    compute_target_clip_count,
    curate_highlights,
    format_chunk_prompt,
)
from src.llm.base import LLMProviderError, build_strict_json_schema, estimate_messages_tokens

T = TypeVar("T", bound=BaseModel)


@dataclass
class RecordedCall:
    system_prompt: str
    user_prompt: str
    response_model: type[BaseModel]
    temperature: float | None
    max_completion_tokens: int | None


class FakeLLMProvider:
    """Deterministic fake LLMProvider recording all chunk calls."""

    def __init__(self, responses: list[LLMHighlightBatch] | Any) -> None:
        self._responses = responses
        self.calls: list[RecordedCall] = []

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-model"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
    ) -> T:
        call = RecordedCall(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
        self.calls.append(call)
        if callable(self._responses):
            result = self._responses(len(self.calls) - 1, call)
        else:
            idx = len(self.calls) - 1
            result = (
                self._responses[idx]
                if idx < len(self._responses)
                else LLMHighlightBatch(clips=[])
            )
        return response_model.model_validate(result.model_dump())


def _make_words(count: int, *, step_sec: float = 0.5, word_dur: float = 0.45) -> list[WordToken]:
    return [
        WordToken(
            word=f"word{i}",
            start=round(i * step_sec, 6),
            end=round(i * step_sec + word_dur, 6),
        )
        for i in range(count)
    ]


def _make_arc(
    start_idx: int,
    end_idx: int,
    *,
    virality_score: int = 88,
    hook: int = 23,
    flow: int = 22,
    emotion: int = 21,
    shareability: int = 22,
    rationale: str = "Strong contrarian hook with clear payoff.",
    hook_banner: str = "Why Pricing Fails",
    emphasis_words: list[str] | None = None,
    broll_cues: list[LLMBRollCue] | None = None,
    title: str = "Why Your Pricing Model Is Broken",
    description: str = "A breakdown of SaaS pricing mistakes.",
    hashtags: list[str] | None = None,
) -> LLMClipArc:
    mid = (start_idx + end_idx) // 2
    return LLMClipArc(
        start_word_idx=start_idx,
        end_word_idx=end_idx,
        virality_score=virality_score,
        hook=hook,
        flow=flow,
        emotion=emotion,
        shareability=shareability,
        rationale=rationale,
        hook_banner=hook_banner,
        emphasis_words=emphasis_words if emphasis_words is not None else ["pricing", "mistake"],
        broll_cues=(
            broll_cues
            if broll_cues is not None
            else [
                LLMBRollCue(
                    start_word_idx=start_idx + 2,
                    end_word_idx=min(end_idx, start_idx + 8),
                    query="saas pricing dashboard",
                ),
                LLMBRollCue(
                    start_word_idx=mid,
                    end_word_idx=min(end_idx, mid + 6),
                    query="team meeting debate",
                ),
            ]
        ),
        title=title,
        description=description,
        hashtags=hashtags if hashtags is not None else ["#pricing", "#saas", "#startups"],
    )


def test_contracts_and_config_extensions() -> None:
    legacy = ViralityBreakdown(
        hook=85, flow=80, engagement=90, value=75, trend=70, composite=81.5, rationale="Legacy"
    )
    assert legacy.emotion == 0
    assert legacy.shareability == 0

    modern = ViralityBreakdown(
        hook=23, flow=22, emotion=21, shareability=24, composite=90.0, rationale="4-dim"
    )
    assert modern.engagement == 0
    assert modern.value == 0
    assert modern.trend == 0

    cand = ClipCandidate(
        clip_id="clip-01",
        start=10.0,
        end=45.0,
        start_word_idx=20,
        end_word_idx=90,
        hook_banner="Stop Raising Prices",
        emphasis_words=["prices", "margin"],
        description="Pricing breakdown",
        hashtags=["#saas", "#pricing"],
    )
    assert cand.hook_banner == "Stop Raising Prices"
    assert cand.hashtags == ["#saas", "#pricing"]

    with pytest.raises(ValidationError):
        ClipCandidate(clip_id="bad-idx", start=1.0, end=25.0, start_word_idx=10, end_word_idx=5)

    settings = load_settings()
    assert settings.highlight.min_duration_sec == 20.0
    assert settings.highlight.max_duration_sec == 75.0


def test_chunk_transcript_two_hour_podcast_token_budget_and_overlap() -> None:
    words = [
        WordToken(word=f"token{i % 250}", start=round(i * 0.4, 3), end=round(i * 0.4 + 0.35, 3))
        for i in range(18_000)
    ]
    heatmaps = [
        HeatmapPeak(start=k * 120.0 + 10.0, end=k * 120.0 + 18.0, intensity=0.85)
        for k in range(55)
    ]
    vocals = [
        VocalPeak(start=k * 90.0 + 3.0, end=k * 90.0 + 6.0, energy=0.90)
        for k in range(75)
    ]
    transcript = Transcript(source_id="pod-2h", duration_sec=7200.0, words=words)

    chunks = chunk_transcript(
        transcript,
        heatmap_peaks=heatmaps,
        vocal_peaks=vocals,
        custom_prompt="only debates about pricing",
    )

    assert len(chunks) >= 20
    assert chunks[0].start_word_idx == 0
    assert chunks[-1].end_word_idx == 17_999

    for idx, chunk in enumerate(chunks):
        actual_tokens = estimate_messages_tokens(
            [
                {"role": "system", "content": chunk.system_prompt},
                {"role": "user", "content": chunk.user_prompt},
            ]
        )
        assert chunk.estimated_tokens == actual_tokens
        assert actual_tokens <= 2800
        assert chunk.end_sec - chunk.start_sec <= 720.0 + 1e-6

        if idx > 0:
            prev = chunks[idx - 1]
            assert chunk.start_word_idx > prev.start_word_idx
            assert chunk.start_word_idx <= prev.end_word_idx + 1
            overlap_sec = prev.end_sec - chunk.start_sec
            assert overlap_sec >= 60.0


def test_chunk_transcript_sparse_720s_window_and_60s_overlap() -> None:
    # 900 words spaced 2.0s apart -> 1800s total; 720s window fits easily under 2800 tokens.
    words = _make_words(900, step_sec=2.0, word_dur=0.5)
    transcript = Transcript(source_id="sparse", duration_sec=1800.0, words=words)

    chunks = chunk_transcript(transcript)
    assert len(chunks) == 3
    assert chunks[0].end_sec - chunks[0].start_sec <= 720.0
    assert chunks[0].end_sec - chunks[1].start_sec >= 60.0
    assert chunks[1].end_sec - chunks[2].start_sec >= 60.0
    assert chunks[-1].end_word_idx == 899


def test_inline_signal_injection_high_replay_and_vocal_peak() -> None:
    words = _make_words(40, step_sec=0.5, word_dur=0.45)
    # Chunk covers words [10, 30] -> [5.0s, 15.45s]
    heatmaps = [
        HeatmapPeak(start=1.0, end=5.0, intensity=0.95),  # Ends right at chunk start -> excluded
        HeatmapPeak(start=6.0, end=9.0, intensity=0.90),  # Starts inside word 12 [6.0, 6.45]
    ]
    vocals = [
        VocalPeak(start=10.1, end=12.0, energy=0.88),  # Starts inside word 20 [10.0, 10.45]
        VocalPeak(start=16.0, end=18.0, energy=0.80),  # After chunk end -> excluded
    ]

    prompt = format_chunk_prompt(
        words,
        10,
        30,
        heatmap_peaks=heatmaps,
        vocal_peaks=vocals,
    )

    assert prompt.count("[HIGH_REPLAY]") == 1
    assert prompt.count("[VOCAL_PEAK]") == 1
    assert "[HIGH_REPLAY] 12:word12" in prompt
    assert "[VOCAL_PEAK] 20:word20" in prompt


def test_custom_prompt_forwarding_and_empty_filter_match() -> None:
    words = _make_words(120, step_sec=0.5, word_dur=0.45)
    transcript = Transcript(source_id="filter-test", duration_sec=60.0, words=words)

    provider = FakeLLMProvider([LLMHighlightBatch(clips=[])])
    clips = curate_highlights(
        transcript,
        custom_prompt="only debates about pricing",
        provider=provider,
    )

    assert clips == []
    assert len(provider.calls) == 1
    assert "only debates about pricing" in provider.calls[0].user_prompt
    assert "FILTER FOCUS" in provider.calls[0].system_prompt


def test_word_boundary_snapping_and_duration_filtering() -> None:
    # Words start at 0.1s with 0.5s spacing to verify tricky float edges (31.1 - 11.1 == 20.0)
    words = [
        WordToken(word=f"w{i}", start=round(0.1 + i * 0.5, 4), end=round(0.1 + i * 0.5 + 0.45, 4))
        for i in range(260)
    ]
    # Exact 20.0s boundary: w22.start = 11.1, w61.end = 31.1 -> 20.0s
    words[22] = WordToken(word="exact_start", start=11.1, end=11.4)
    words[61] = WordToken(word="exact_end", start=30.7, end=31.1)
    # Exact 75.0s boundary: w100.start = 50.1, w249.end = 125.1 -> 75.0s
    words[249] = WordToken(word="max_end", start=124.7, end=125.1)
    transcript = Transcript(source_id="snap", duration_sec=130.5, words=words)

    too_short = _make_arc(0, 35, virality_score=95)  # 0.1 -> 18.05 = 17.95s < 20s
    too_long = _make_arc(0, 160, virality_score=96)  # 0.1 -> 80.55 = 80.45s > 75s
    inverted = LLMClipArc.model_construct(
        start_word_idx=50,
        end_word_idx=40,
        virality_score=97,
        hook=24,
        flow=24,
        emotion=24,
        shareability=25,
        rationale="bad",
        hook_banner="Bad Arc",
        emphasis_words=[],
        broll_cues=[],
        title="Bad",
        description="Bad",
        hashtags=[],
    )
    valid_min = _make_arc(22, 61, virality_score=84, hook_banner="Exact Twenty Seconds")
    valid_max = _make_arc(100, 249, virality_score=91, hook_banner="Exact Seventy Five")

    provider = FakeLLMProvider(
        [LLMHighlightBatch(clips=[too_short, too_long, inverted, valid_min, valid_max])]
    )
    clips = curate_highlights(transcript, provider=provider)

    assert len(clips) == 2
    assert clips[0].virality_score == 91.0
    assert clips[0].start == words[100].start
    assert clips[0].end == words[249].end
    assert clips[0].words == transcript.words[100:250]
    assert clips[0].start_word_idx == 100
    assert clips[0].end_word_idx == 249
    assert clips[0].resolved_curation_mode == "speech_groq"

    assert clips[1].virality_score == 84.0
    assert clips[1].start == words[22].start
    assert clips[1].end == words[61].end
    assert clips[1].words == transcript.words[22:62]
    assert clips[1].transcript_text.startswith("exact_start ")
    assert clips[1].transcript_text.endswith(" exact_end")


def test_metadata_breakdown_and_broll_cue_clamping() -> None:
    words = _make_words(120, step_sec=0.5, word_dur=0.45)
    transcript = Transcript(source_id="meta", duration_sec=60.0, words=words)

    arc = _make_arc(
        20,
        90,  # 10.0s -> 45.45s (35.45s)
        virality_score=92,
        hook=24,
        flow=23,
        emotion=22,
        shareability=23,
        rationale="Sharp hook with emotional founder confession.",
        hook_banner="Founder Admits Mistake",
        emphasis_words=["founder", "mistake", "revenue"],
        broll_cues=[
            LLMBRollCue(start_word_idx=5, end_word_idx=30, query="startup office"),
            LLMBRollCue(start_word_idx=60, end_word_idx=115, query="revenue chart"),
            LLMBRollCue(start_word_idx=70, end_word_idx=75, query="ignored third cue"),
        ],
        title="The Mistake That Cost Us $1M",
        description="Why we changed our enterprise pricing overnight.",
        hashtags=["#startups", "#founder", "#pricing"],
    )

    provider = FakeLLMProvider([LLMHighlightBatch(clips=[arc])])
    clips = curate_highlights(transcript, provider=provider)

    assert len(clips) == 1
    clip = clips[0]
    assert clip.virality_score == 92.0
    assert clip.breakdown is not None
    assert clip.breakdown.hook == 24
    assert clip.breakdown.flow == 23
    assert clip.breakdown.emotion == 22
    assert clip.breakdown.shareability == 23
    assert clip.breakdown.composite == 92.0
    assert clip.breakdown.rationale == "Sharp hook with emotional founder confession."
    assert clip.hook_banner == "Founder Admits Mistake"
    assert clip.hook_line == "Founder Admits Mistake"
    assert clip.emphasis_words == ["founder", "mistake", "revenue"]
    assert clip.title == "The Mistake That Cost Us $1M"
    assert clip.description == "Why we changed our enterprise pricing overnight."
    assert clip.hashtags == ["#startups", "#founder", "#pricing"]

    assert len(clip.broll_cues) == 2
    assert clip.broll_cues[0].query == "startup office"
    assert clip.broll_cues[0].start == words[20].start
    assert clip.broll_cues[0].end == words[30].end
    assert clip.broll_cues[1].query == "revenue chart"
    assert clip.broll_cues[1].start == words[60].start
    assert clip.broll_cues[1].end == words[90].end
    assert clip.start <= clip.broll_cues[0].start < clip.broll_cues[1].end <= clip.end


def test_cross_chunk_overlap_dedup_and_top_n_sorting() -> None:
    # 1,600 words * 1.0s = 1,600s -> splits across overlapping chunks.
    words = _make_words(1600, step_sec=1.0, word_dur=0.8)
    transcript = Transcript(source_id="multi", duration_sec=1600.0, words=words)
    planned_chunks = chunk_transcript(transcript)
    assert len(planned_chunks) >= 2

    ov_start = planned_chunks[1].start_word_idx
    ov_end = planned_chunks[0].end_word_idx
    assert ov_end - ov_start >= 40  # >= 40s overlap across chunk 0 and chunk 1

    def _responder(_call_idx: int, call: RecordedCall) -> LLMHighlightBatch:
        first_line = call.user_prompt.splitlines()[0]
        words_part = first_line.split("Words:")[1].split("|")[0].strip()
        c_start, c_end = (int(v) for v in words_part.split("-"))

        arcs: list[LLMClipArc] = []
        if c_start == 0:
            # 11 non-overlapping 25s arcs before the overlap region
            for idx in range(11):
                s = idx * 35
                if s + 25 < ov_start:
                    arcs.append(_make_arc(s, s + 25, virality_score=70 + idx))
            # Lower-scoring duplicate arc inside the chunk 0 / chunk 1 overlap
            arcs.append(
                _make_arc(ov_start, ov_start + 35, virality_score=75, title="Lower Overlap")
            )
        elif c_start == ov_start:
            # Higher-scoring overlapping arc for the same story span in chunk 1
            arcs.append(
                _make_arc(ov_start + 5, ov_start + 40, virality_score=96, title="Winner Overlap")
            )
            if ov_start + 90 <= c_end:
                arcs.append(_make_arc(ov_start + 60, ov_start + 85, virality_score=89))
        return LLMHighlightBatch(clips=arcs)

    provider = FakeLLMProvider(_responder)
    clips = curate_highlights(transcript, provider=provider, max_candidates=10)

    assert len(clips) == 10
    scores = [c.virality_score for c in clips]
    assert scores == sorted(scores, reverse=True)
    assert clips[0].virality_score == 96.0
    assert clips[0].title == "Winner Overlap"
    assert clips[0].clip_id == "clip-01"
    assert clips[-1].clip_id == "clip-10"
    assert all(c.title != "Lower Overlap" for c in clips)


def test_empty_transcript_and_loud_provider_failure() -> None:
    empty = Transcript(source_id="empty", duration_sec=0.0, words=[])
    provider = FakeLLMProvider([])
    assert curate_highlights(empty, provider=provider) == []
    assert provider.calls == []

    class FailingProvider(FakeLLMProvider):
        def generate_structured(self, **kwargs: Any) -> Any:
            raise LLMProviderError("Groq 429 exhausted")

    non_empty = Transcript(source_id="fail", duration_sec=40.0, words=_make_words(80))
    with pytest.raises(LLMProviderError, match="Groq 429 exhausted"):
        curate_highlights(non_empty, provider=FailingProvider([]))


def test_strict_json_schema_compliance_for_curator_model() -> None:
    schema = build_strict_json_schema(LLMHighlightBatch)
    assert "$defs" not in schema
    assert "definitions" not in schema

    def _assert_strict_objects(node: Any) -> None:
        if isinstance(node, dict):
            assert "$ref" not in node
            if node.get("type") == "object" or "properties" in node:
                assert node.get("additionalProperties") is False
                props = node.get("properties", {})
                assert set(node.get("required", [])) == set(props.keys())
                for prop_schema in props.values():
                    _assert_strict_objects(prop_schema)
            if "items" in node:
                _assert_strict_objects(node["items"])
        elif isinstance(node, list):
            for item in node:
                _assert_strict_objects(item)

    _assert_strict_objects(schema)


def test_curate_highlights_end_to_end_with_groq_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from src.llm.groq_provider import GroqProvider, TokenBucket

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    now = [0.0]

    def _sleep(sec: float) -> None:
        now[0] += sec

    bucket = TokenBucket(
        tpm_limit=8000,
        safety_ceiling=7500,
        time_fn=lambda: now[0],
        sleep_fn=_sleep,
    )

    words = _make_words(100, step_sec=0.5, word_dur=0.45)
    transcript = Transcript(source_id="groq-e2e", duration_sec=50.0, words=words)
    arc = _make_arc(10, 70, virality_score=89, hook_banner="Groq Story Arc")
    payload_json = LLMHighlightBatch(clips=[arc]).model_dump_json()

    recorded_kwargs: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            recorded_kwargs.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload_json))],
                usage=SimpleNamespace(total_tokens=900),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    groq_provider = GroqProvider(
        api_key="gsk_test_key",
        client=fake_client,
        rate_limiter=bucket,
    )

    clips = curate_highlights(
        transcript,
        heatmap_peaks=[HeatmapPeak(start=6.0, end=12.0, intensity=0.92)],
        vocal_peaks=[VocalPeak(start=20.0, end=23.0, energy=0.87)],
        provider=groq_provider,
    )

    assert len(clips) == 1
    assert clips[0].start == words[10].start
    assert clips[0].end == words[70].end
    assert clips[0].virality_score == 89.0
    assert clips[0].resolved_curation_mode == "speech_groq"
    assert "heatmap" in clips[0].signals_used
    assert "vocal_peak" in clips[0].signals_used
    assert clips[0].signal_evidence is not None and "@" in clips[0].signal_evidence
    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0]["model"] == "openai/gpt-oss-120b"
    assert recorded_kwargs[0]["reasoning_effort"] == "low"
    assert "tools" not in recorded_kwargs[0]
    assert recorded_kwargs[0]["response_format"]["json_schema"]["strict"] is True


def test_compute_target_clip_count_scaling_and_overrides() -> None:
    # <= 5 min -> (2, 1)
    assert compute_target_clip_count(0.0) == (2, 1)
    assert compute_target_clip_count(300.0) == (2, 1)

    # 5-15 min (e.g. 10m = 600s) -> 3..5, preselect 2
    max_10m, pre_10m = compute_target_clip_count(600.0)
    assert 3 <= max_10m <= 5
    assert pre_10m == 2
    assert compute_target_clip_count(900.0) == (5, 2)

    # 15-30 min (e.g. 25m = 1500s) -> 6..12, preselect 3
    max_25m, pre_25m = compute_target_clip_count(1500.0)
    assert 6 <= max_25m <= 12
    assert pre_25m == 3
    assert compute_target_clip_count(1800.0) == (12, 3)

    # 30-60 min (60m = 3600s) -> 12..22, preselect 5
    max_60m, pre_60m = compute_target_clip_count(3600.0)
    assert 12 <= max_60m <= 22
    assert max_60m == 22
    assert pre_60m == 5

    # > 60 min (120m = 7200s, 180m = 10800s) -> 22..35 capped at 35, preselect 6
    max_120m, pre_120m = compute_target_clip_count(7200.0)
    assert 22 <= max_120m <= 35
    assert max_120m == 35
    assert pre_120m == 6
    assert compute_target_clip_count(10_800.0) == (35, 6)

    # Explicit overrides clamp preselect to min(default_preselect, override) >= 1
    assert compute_target_clip_count(3600.0, override=12) == (12, 5)
    assert compute_target_clip_count(3600.0, override=3) == (3, 3)
    assert compute_target_clip_count(3600.0, override=1) == (1, 1)

    for bad_override in (0, -4, True):
        with pytest.raises(ValueError):
            compute_target_clip_count(600.0, override=bad_override)  # type: ignore[arg-type]

    for bad_dur in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            compute_target_clip_count(bad_dur)  # type: ignore[arg-type]


def test_curate_highlights_60min_podcast_surfaces_15_to_22_non_overlapping_arcs() -> None:
    import re

    # 60 minutes = 3600s (7,200 words spaced 0.5s apart)
    words = _make_words(7200, step_sec=0.5, word_dur=0.45)
    transcript = Transcript(source_id="pod-60m", duration_sec=3600.0, words=words)

    def _responder(_call_idx: int, call: RecordedCall) -> LLMHighlightBatch:
        quota_match = re.search(r"Return up to top (\d+) distinct", call.system_prompt)
        assert quota_match is not None
        quota = int(quota_match.group(1))
        assert estimate_messages_tokens(
            [
                {"role": "system", "content": call.system_prompt},
                {"role": "user", "content": call.user_prompt},
            ]
        ) <= 2800

        first_line = call.user_prompt.splitlines()[0]
        words_part = first_line.split("Words:")[1].split("|")[0].strip()
        c_start, c_end = (int(v) for v in words_part.split("-"))

        arcs: list[LLMClipArc] = []
        # Emit up to `quota` non-overlapping ~30s (60-word) arcs inside this chunk.
        cursor = c_start + 5
        for idx in range(quota):
            arc_end = cursor + 60
            if arc_end > c_end - 5:
                break
            score = 97 - ((_call_idx * 3 + idx) % 25)
            arcs.append(
                _make_arc(
                    cursor,
                    arc_end,
                    virality_score=score,
                    title=f"Podcast Story {cursor}-{arc_end}",
                )
            )
            cursor = arc_end + 20
        return LLMHighlightBatch(clips=arcs)

    provider = FakeLLMProvider(_responder)
    clips = curate_highlights(transcript, provider=provider)

    assert len(provider.calls) >= 5
    assert 15 <= len(clips) <= 22
    assert len(clips) == 22
    assert [c.clip_id for c in clips] == [f"clip-{i:02d}" for i in range(1, 23)]
    for i in range(len(clips)):
        for j in range(i + 1, len(clips)):
            inter = max(0.0, min(clips[i].end, clips[j].end) - max(clips[i].start, clips[j].start))
            min_dur = min(clips[i].duration, clips[j].duration)
            assert inter / min_dur < 0.40

    # Explicit max_clips override caps output cleanly
    provider_override = FakeLLMProvider(_responder)
    capped = curate_highlights(transcript, provider=provider_override, max_clips=7)
    assert len(capped) == 7

    with pytest.raises(ValueError):
        curate_highlights(transcript, provider=provider_override, max_clips=0)


def test_curate_highlights_trimmed_transcript_scales_by_analyzed_span() -> None:
    # 5-minute trimmed window [3600.0, 3900.0] from a 2-hour (7200s) source
    words = [
        WordToken(
            word=f"w{i}",
            start=round(3600.0 + i * 0.5, 3),
            end=round(3600.0 + i * 0.5 + 0.45, 3),
        )
        for i in range(600)
    ]
    transcript = Transcript(source_id="trimmed-2h", duration_sec=3900.0, words=words)

    provider = FakeLLMProvider(
        [
            LLMHighlightBatch(
                clips=[
                    _make_arc(10, 70, virality_score=91, title="Arc 1"),
                    _make_arc(100, 160, virality_score=88, title="Arc 2"),
                    _make_arc(200, 260, virality_score=84, title="Arc 3"),
                    _make_arc(300, 360, virality_score=80, title="Arc 4"),
                ]
            )
        ]
    )
    auto_settings = AppSettings(
        _env_file=None,
        groq_api_key="test",
        highlight=HighlightConfig(max_candidates="auto"),
    )
    clips = curate_highlights(
        transcript,
        settings=auto_settings,
        provider=provider,
        analyzed_duration_sec=300.0,
    )
    # 300s analyzed span -> <= 5 min -> max 2 clips, timestamps preserved at >= 3600.0
    assert len(clips) == 2
    assert all(c.start >= 3600.0 and c.end <= 3900.0 for c in clips)

    # Also test compute_chunk_clip_quotas directly for single and multi-chunk cases
    single_chunk = chunk_transcript(Transcript(duration_sec=300.0, words=_make_words(600)))
    assert compute_chunk_clip_quotas(single_chunk, 2) == [2]
    assert compute_chunk_clip_quotas([], 5) == []


def test_curate_highlights_strips_numeric_schema_bounds_and_clamps_subscore_overshoot() -> None:
    """Groq strict schema must omit maximum/minimum and clamp sub-scores > 25 safely."""
    import json
    from types import SimpleNamespace

    from src.llm.groq_provider import GroqProvider, TokenBucket

    schema = build_strict_json_schema(LLMHighlightBatch)
    clip_props = schema["properties"]["clips"]["items"]["properties"]
    for score_field in ("virality_score", "hook", "flow", "emotion", "shareability"):
        assert "minimum" not in clip_props[score_field]
        assert "maximum" not in clip_props[score_field]
    assert "minimum" not in clip_props["start_word_idx"]
    assert "minimum" not in clip_props["end_word_idx"]

    # Reproduce the real-world Groq overshoot payload (shareability=27, virality_score=100).
    overshoot_payload = json.dumps(
        {
            "clips": [
                {
                    "start_word_idx": 0,
                    "end_word_idx": 49,
                    "virality_score": 100,
                    "hook": 23,
                    "flow": 20,
                    "emotion": 18,
                    "shareability": 27,
                    "rationale": "Visual hook followed by surprising twist.",
                    "hook_banner": "Two Cells, One Deadly Secret",
                    "emphasis_words": ["cells", "mirror"],
                    "broll_cues": [
                        {"start_word_idx": 0, "end_word_idx": 7, "query": "cells split"}
                    ],
                    "title": "The Scariest Cell You Have Never Seen",
                    "description": "Why mirror molecules matter.",
                    "hashtags": ["#MirrorLife", "#Science"],
                }
            ]
        }
    )

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            clip_schema = kwargs["response_format"]["json_schema"]["schema"]["properties"]["clips"][
                "items"
            ]["properties"]
            assert "maximum" not in clip_schema["shareability"]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=overshoot_payload))],
                usage=SimpleNamespace(total_tokens=700),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    provider = GroqProvider(
        api_key="gsk-test-key",
        client=fake_client,
        rate_limiter=TokenBucket(time_fn=lambda: 0.0, sleep_fn=lambda _: None),
    )

    words = _make_words(60, step_sec=0.5, word_dur=0.45)
    transcript = Transcript(source_id="overshoot", duration_sec=30.0, words=words)
    clips = curate_highlights(transcript, provider=provider)

    assert len(clips) == 1
    assert clips[0].virality_score == 99.0
    assert clips[0].breakdown is not None
    assert clips[0].breakdown.shareability == 25
    assert clips[0].breakdown.hook == 23


def test_pipeline_analyze_voiceless_multimodal_modes_and_imported_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import patch

    from src.config import PathsConfig
    from src.pipeline import analyze

    local_video = tmp_path / "silent_screen.mp4"
    local_video.write_bytes(b"video-only-bytes")
    silent_mp3 = tmp_path / "silent_16k.mp3"
    silent_mp3.write_bytes(b"mp3-silent-bytes")
    imported_wav = tmp_path / "voiceover.wav"
    imported_wav.write_bytes(b"wav-bytes")

    settings = AppSettings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="test-gemini",
        paths=PathsConfig(
            downloads=tmp_path / "dl",
            final=tmp_path / "final",
            raw=tmp_path / "raw",
        ),
    )

    ingest_voiceless = SimpleNamespace(
        source_id="silent_screen",
        source_url="",
        source_path=str(local_video),
        audio_path=silent_mp3,
        title="Silent Demo",
        duration_sec=45.0,
        analysis_start_sec=0.0,
        analysis_end_sec=None,
        analyzed_duration_sec=45.0,
        heatmap_peaks=[],
        vocal_peaks=[],
        has_audio=False,
    )
    empty_transcript = Transcript(source_id="silent_screen", duration_sec=45.0, words=[])

    vision_calls: list[dict[str, Any]] = []
    fake_vision_clip = ClipCandidate(
        clip_id="clip-01",
        start=5.0,
        end=30.0,
        hook_banner="WATCH THIS DEMO",
        title="Silent Product Reveal",
        virality_score=87.0,
        curation_mode="multimodal_vision",
    )

    def fake_curate_visual_shorts(
        media_path: Path,
        duration_sec: float,
        *,
        analyze_start_sec: float = 0.0,
        analyze_end_sec: float | None = None,
        custom_prompt: str | None = None,
        max_clips: int | None = None,
        imported_transcript: Transcript | None = None,
        settings: AppSettings | None = None,
        multimodal_client: Any | None = None,
    ) -> tuple[list[ClipCandidate], str]:
        vision_calls.append(
            {
                "media_path": media_path,
                "duration_sec": duration_sec,
                "analyze_start_sec": analyze_start_sec,
                "analyze_end_sec": analyze_end_sec,
                "custom_prompt": custom_prompt,
                "max_clips": max_clips,
                "imported_transcript": imported_transcript,
                "settings": settings,
                "multimodal_client": multimodal_client,
            }
        )
        return [fake_vision_clip], "multimodal_vision"

    fake_mm_module = ModuleType("src.multimodal_vision")
    fake_mm_module.curate_visual_shorts = fake_curate_visual_shorts  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.multimodal_vision", fake_mm_module)

    imported_words = [
        WordToken(word="Look", start=0.4, end=0.8),
        WordToken(word="at", start=0.9, end=1.1),
        WordToken(word="this", start=1.2, end=1.6),
        WordToken(word="feature", start=1.7, end=2.3),
        WordToken(word="live", start=2.4, end=2.9),
    ]
    imported_tr = Transcript(source_id="voiceover", duration_sec=20.0, words=imported_words)
    mock_mm_client = object()

    # 1. Voiceless auto mode + imported_audio_path -> calls curate_visual_shorts + aligns words
    with (
        patch("src.pipeline.fetch_audio_and_signals", return_value=ingest_voiceless),
        patch("src.pipeline.transcribe_audio", return_value=empty_transcript) as m_transcribe,
        patch(
            "src.pipeline.transcribe_imported_audio",
            return_value=(imported_tr, 20.0),
        ) as m_imp,
        patch("src.pipeline.fetch_visual_analysis_proxy", return_value=local_video) as m_proxy,
        patch("src.pipeline.curate_highlights") as m_curate_speech,
    ):
        res = analyze(
            str(local_video),
            custom_prompt="product demo",
            settings=settings,
            job_id="job-voiceless",
            work_dir=tmp_path / "w1",
            max_clips=3,
            imported_audio_path=imported_wav,
            custom_audio_mode="mix",
            custom_audio_volume=1.2,
            multimodal_client=mock_mm_client,
        )

    m_transcribe.assert_not_called()
    assert m_imp.call_count == 1
    assert m_proxy.call_count == 1
    m_curate_speech.assert_not_called()
    assert len(vision_calls) == 1
    assert vision_calls[0]["media_path"] == local_video
    assert vision_calls[0]["duration_sec"] == 45.0
    assert vision_calls[0]["max_clips"] == 3
    assert vision_calls[0]["imported_transcript"] == imported_tr
    assert vision_calls[0]["multimodal_client"] is mock_mm_client

    assert res.has_voice is False
    assert res.curation_mode == "multimodal_vision"
    assert res.imported_audio_path == str(imported_wav.resolve())
    assert res.imported_audio_duration_sec == 20.0
    assert len(res.candidates) == 1
    cand = res.candidates[0]
    assert cand.curation_mode == "multimodal_vision"
    assert cand.custom_audio_path == str(imported_wav.resolve())
    assert cand.custom_audio_name == "voiceover.wav"
    assert cand.custom_audio_mode == "mix"
    assert cand.custom_audio_volume == 1.2
    assert cand.custom_audio_words == imported_words
    assert cand.words[0].start == pytest.approx(5.4)
    assert cand.words[-1].end == pytest.approx(7.9)

    # 2. Voiceless + multimodal_mode="off" -> skips proxy & vision, returns empty candidates cleanly
    vision_calls.clear()
    with (
        patch("src.pipeline.fetch_audio_and_signals", return_value=ingest_voiceless),
        patch("src.pipeline.transcribe_audio", return_value=empty_transcript),
        patch("src.pipeline.fetch_visual_analysis_proxy") as m_proxy_off,
    ):
        res_off = analyze(
            str(local_video),
            settings=settings,
            job_id="job-off",
            work_dir=tmp_path / "w2",
            multimodal_mode="off",
        )
    m_proxy_off.assert_not_called()
    assert vision_calls == []
    assert res_off.has_voice is False
    assert res_off.candidates == []

    # 3. Voiced video + multimodal_mode="always" -> routes to curate_visual_shorts instead of speech
    ingest_voiced = SimpleNamespace(
        source_id="voiced",
        source_url="https://youtube.com/watch?v=voiced1",
        source_path="",
        audio_path=silent_mp3,
        title="Voiced Clip",
        duration_sec=60.0,
        analysis_start_sec=10.0,
        analysis_end_sec=40.0,
        analyzed_duration_sec=30.0,
        heatmap_peaks=[],
        vocal_peaks=[],
        has_audio=True,
    )
    voiced_words = [WordToken(word=f"w{i}", start=10.0 + i, end=10.5 + i) for i in range(6)]
    voiced_tr = Transcript(source_id="voiced", duration_sec=40.0, words=voiced_words)
    proxy_360 = tmp_path / "proxy360.mp4"
    proxy_360.write_bytes(b"360p")

    with (
        patch("src.pipeline.fetch_audio_and_signals", return_value=ingest_voiced),
        patch("src.pipeline.transcribe_audio", return_value=voiced_tr),
        patch("src.pipeline.fetch_visual_analysis_proxy", return_value=proxy_360) as m_proxy_always,
        patch("src.pipeline.curate_highlights") as m_curate_never,
    ):
        res_always = analyze(
            "https://youtube.com/watch?v=voiced1",
            settings=settings,
            job_id="job-always",
            work_dir=tmp_path / "w3",
            analyze_start_sec=10.0,
            analyze_end_sec=40.0,
            multimodal_mode="always",
        )
    m_curate_never.assert_not_called()
    assert m_proxy_always.call_args.kwargs["start_sec"] == 10.0
    assert m_proxy_always.call_args.kwargs["end_sec"] == 40.0
    assert len(vision_calls) == 1
    assert vision_calls[0]["analyze_start_sec"] == 10.0
    assert vision_calls[0]["analyze_end_sec"] == 40.0
    assert res_always.has_voice is True
    assert res_always.curation_mode == "multimodal_vision"

    # 4. Short video (< 6s) with 2 spoken words counts as has_voice=True in auto mode
    ingest_short = SimpleNamespace(
        source_id="short",
        source_url="",
        source_path=str(local_video),
        audio_path=silent_mp3,
        title="Short",
        duration_sec=4.0,
        analysis_start_sec=0.0,
        analysis_end_sec=None,
        analyzed_duration_sec=4.0,
        heatmap_peaks=[],
        vocal_peaks=[],
        has_audio=True,
    )
    short_tr = Transcript(
        source_id="short",
        duration_sec=4.0,
        words=[
            WordToken(word="Hi", start=0.2, end=0.5),
            WordToken(word="there", start=0.6, end=1.0),
        ],
    )
    with (
        patch("src.pipeline.fetch_audio_and_signals", return_value=ingest_short),
        patch("src.pipeline.transcribe_audio", return_value=short_tr),
        patch("src.pipeline.curate_highlights", return_value=[]) as m_curate_short,
        patch("src.pipeline.fetch_visual_analysis_proxy") as m_proxy_short,
    ):
        res_short = analyze(
            str(local_video),
            settings=settings,
            job_id="job-short",
            work_dir=tmp_path / "w4",
            llm_provider=FakeLLMProvider([]),
        )
    m_proxy_short.assert_not_called()
    m_curate_short.assert_called_once()
    assert res_short.has_voice is True
    assert res_short.curation_mode == "speech"

    # 5. Long video (>= 6s) with < min_speech_words (3 < 4) routes to multimodal vision
    vision_calls.clear()
    sparse_tr = Transcript(
        source_id="silent_screen",
        duration_sec=45.0,
        words=[
            WordToken(word="um", start=10.0, end=10.3),
            WordToken(word="thanks", start=22.0, end=22.4),
            WordToken(word="music", start=35.0, end=35.4),
        ],
    )
    ingest_sparse = SimpleNamespace(
        source_id="silent_screen",
        source_url="",
        source_path=str(local_video),
        audio_path=silent_mp3,
        title="Sparse Hallucination Demo",
        duration_sec=45.0,
        analysis_start_sec=0.0,
        analysis_end_sec=None,
        analyzed_duration_sec=45.0,
        heatmap_peaks=[],
        vocal_peaks=[],
        has_audio=True,
    )
    with (
        patch("src.pipeline.fetch_audio_and_signals", return_value=ingest_sparse),
        patch("src.pipeline.transcribe_audio", return_value=sparse_tr),
        patch("src.pipeline.fetch_visual_analysis_proxy", return_value=local_video),
        patch("src.pipeline.curate_highlights") as m_curate_sparse,
    ):
        res_sparse = analyze(
            str(local_video),
            settings=settings,
            job_id="job-sparse",
            work_dir=tmp_path / "w5",
            multimodal_client=mock_mm_client,
        )
    m_curate_sparse.assert_not_called()
    assert len(vision_calls) == 1
    assert res_sparse.has_voice is False
    assert res_sparse.curation_mode == "multimodal_vision"


def test_anti_garbage_dangling_connectors_dead_silence_and_token_dedup() -> None:
    from src.curator import deduplicate_candidates

    # 1. Dangling connectors get trimmed; all-connector boundary span is rejected.
    words = [
        WordToken(word=f"topic{i}", start=round(i * 0.5, 3), end=round(i * 0.5 + 0.45, 3))
        for i in range(120)
    ]
    words[10] = WordToken(word="and", start=5.0, end=5.45)
    words[11] = WordToken(word="but", start=5.5, end=5.95)
    words[12] = WordToken(word="Pricing", start=6.0, end=6.45)
    words[60] = WordToken(word="wins", start=30.0, end=30.45)
    words[61] = WordToken(word="because", start=30.5, end=30.95)

    # All-dangling start run (4+ consecutive connectors) -> rejected.
    for idx in range(70, 75):
        words[idx] = WordToken(word="so", start=round(idx * 0.5, 3), end=round(idx * 0.5 + 0.45, 3))

    transcript = Transcript(source_id="guards", duration_sec=60.0, words=words)
    arc_trim = _make_arc(10, 61, virality_score=90, hook_banner="Clean Hook")
    arc_bad = _make_arc(70, 118, virality_score=95, hook_banner="Bad Start")

    provider = FakeLLMProvider([LLMHighlightBatch(clips=[arc_trim, arc_bad])])
    clips = curate_highlights(transcript, provider=provider)
    assert len(clips) == 1
    assert clips[0].start_word_idx == 12
    assert clips[0].end_word_idx == 60
    assert clips[0].transcript_text.startswith("Pricing ")
    assert clips[0].transcript_text.endswith(" wins")
    assert clips[0].resolved_curation_mode == "speech_groq"

    # 2. Dead silence at clip boundary rejected when vocal_rms_buckets shows zero energy.
    rms_buckets = [0.5] * 120
    rms_buckets[12] = 0.0  # 6.0s dead silence
    provider_sil = FakeLLMProvider([LLMHighlightBatch(clips=[arc_trim])])
    clips_sil = curate_highlights(transcript, provider=provider_sil, vocal_rms_buckets=rms_buckets)
    assert clips_sil == []

    # 3. Token similarity deduplicates non-overlapping identical transcript pitches.
    c1 = ClipCandidate(
        clip_id="a",
        start=0.0,
        end=25.0,
        virality_score=92.0,
        transcript_text="pricing strategy enterprise saas margins growth revenue retention",
    )
    c2 = ClipCandidate(
        clip_id="b",
        start=100.0,
        end=125.0,
        virality_score=80.0,
        transcript_text="pricing strategy enterprise saas margins growth revenue retention",
    )
    c3 = ClipCandidate(
        clip_id="c",
        start=200.0,
        end=225.0,
        virality_score=85.0,
        transcript_text="hiring engineers culture onboarding velocity roadmap shipping",
    )
    deduped = deduplicate_candidates([c1, c2, c3], max_candidates=5)
    assert [c.title for c in deduped] == [c1.title, c3.title]
    assert [c.start for c in deduped] == [0.0, 200.0]



