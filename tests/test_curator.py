"""Tests for semantic story-arc highlight curation, chunking, and strict schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from src.config import load_settings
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
    assert clip.broll_cues[0].start == clip.start
    assert clip.broll_cues[0].end == words[30].end
    assert clip.broll_cues[1].query == "revenue chart"
    assert clip.broll_cues[1].start == words[60].start
    assert clip.broll_cues[1].end == clip.end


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
    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0]["model"] == "openai/gpt-oss-120b"
    assert recorded_kwargs[0]["reasoning_effort"] == "low"
    assert "tools" not in recorded_kwargs[0]
    assert recorded_kwargs[0]["response_format"]["json_schema"]["strict"] is True

