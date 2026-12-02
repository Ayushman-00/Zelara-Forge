"""Phase 2 adversarial verification tests — Groq strict schema, 2h podcast, and BYOK dormancy.

Covers:
  1. Groq strict ``json_schema`` tree validation on ``curator.LLMHighlightBatch`` and
     ``GroqProvider`` wire payload (``additionalProperties: false``, full ``required`` lists,
     zero ``$defs``/``$ref``, zero ``tools``/``tool_choice``).
  2. Zero banned libraries/models/paths and zero cross-provider fallback chains across ``src/``.
  3. 2-hour 18,000-word podcast simulation:
     - Every chunk <= 2,800 input tokens (system + user) with >= 60s overlap and full coverage.
     - Inline ``[HIGH_REPLAY]`` and ``[VOCAL_PEAK]`` marker injection + ``custom_prompt`` filter.
     - ``TokenBucket`` rolling 60s window strictly <= 7,500 TPM across all chunks + HTTP 429
       ``Retry-After`` exponential backoff.
     - Exact ``WordToken`` boundary snapping, 20s-75s duration filtering, 1-2 clamped
       ``BRollCue``s in source-clip time, 4 sub-scores (0-25), ``virality_score`` (0-99),
       ``hook_banner``, ``emphasis_words``, ``title``/``description``/``hashtags``,
       cross-chunk overlap deduplication, and top-10 sorting.
  4. Isolated subprocess verification with ``GEMINI_API_KEY`` unset and ``google.genai`` blocked.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest

from src.config import AppSettings, LLMConfig
from src.contracts import HeatmapPeak, Transcript, VocalPeak, WordToken
from src.curator import (
    LLMBRollCue,
    LLMClipArc,
    LLMHighlightBatch,
    chunk_transcript,
    curate_highlights,
)
from src.llm import (
    GROQ_MODEL,
    GroqProvider,
    LLMConfigError,
    TokenBucket,
    build_strict_json_schema,
    estimate_messages_tokens,
    get_llm_provider,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_BANNED_TERMS = (
    "faster_whisper",
    "faster-whisper",
    "openai-whisper",
    "openai_whisper",
    "ctranslate2",
    "torch",
    "ollama",
    "youtube_transcript_api",
    "youtube-transcript-api",
    "webvtt-py",
    "webvtt",
    "streamlit",
    "customtkinter",
    "videowriter",
    "llama-3.3-70b",
    "gemini-2.5-flash",
)

_PODCAST_VOCAB = (
    "monetization",
    "subscription",
    "enterprise",
    "conversion",
    "retention",
    "onboarding",
    "experiment",
    "benchmark",
    "architecture",
    "distribution",
    "storytelling",
    "positioning",
    "acquisition",
    "profitability",
    "pricing",
    "customers",
    "founders",
    "audience",
    "algorithm",
    "momentum",
)


def _assert_strict_json_schema_tree(node: Any, path: str = "$") -> None:
    """Recursively verify every node obeys Groq strict json_schema requirements."""
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_strict_json_schema_tree(item, f"{path}[{idx}]")
        return

    if not isinstance(node, dict):
        return

    for forbidden in ("$defs", "definitions", "$ref", "$schema", "title", "default"):
        assert forbidden not in node, f"Forbidden key {forbidden!r} at {path}"

    if node.get("type") == "object" or "properties" in node:
        assert node.get("type") == "object", f"Expected type='object' at {path}"
        assert node.get("additionalProperties") is False, (
            f"Expected additionalProperties=False at {path}"
        )
        props = node.get("properties")
        assert isinstance(props, dict), f"Expected dict properties at {path}"
        required = node.get("required")
        assert isinstance(required, list), f"Expected list required at {path}"
        assert set(required) == set(props.keys()), (
            f"required keys {required!r} != properties keys {list(props.keys())!r} at {path}"
        )
        for prop_name, prop_schema in props.items():
            _assert_strict_json_schema_tree(prop_schema, f"{path}.properties.{prop_name}")

    if "items" in node:
        _assert_strict_json_schema_tree(node["items"], f"{path}.items")
    if "prefixItems" in node:
        _assert_strict_json_schema_tree(node["prefixItems"], f"{path}.prefixItems")
    for combiner in ("anyOf", "oneOf", "allOf"):
        if combiner in node:
            _assert_strict_json_schema_tree(node[combiner], f"{path}.{combiner}")
    if "not" in node:
        _assert_strict_json_schema_tree(node["not"], f"{path}.not")


def _synthesize_two_hour_podcast() -> tuple[Transcript, list[HeatmapPeak], list[VocalPeak]]:
    """Build a realistic 18,000-word / 7,200s podcast with heatmap and vocal peaks."""
    words = [
        WordToken(
            word=_PODCAST_VOCAB[i % len(_PODCAST_VOCAB)],
            start=round(i * 0.4, 3),
            end=round(i * 0.4 + 0.35, 3),
        )
        for i in range(18_000)
    ]
    heatmap_peaks = [
        HeatmapPeak(
            start=round(idx * 115.0 + 12.0, 3),
            end=round(idx * 115.0 + 22.0, 3),
            intensity=0.82 + (idx % 4) * 0.04,
        )
        for idx in range(60)
    ]
    vocal_peaks = [
        VocalPeak(
            start=round(idx * 85.0 + 5.0, 3),
            end=round(idx * 85.0 + 9.0, 3),
            energy=0.78 + (idx % 5) * 0.04,
        )
        for idx in range(80)
    ]
    transcript = Transcript(
        source_id="pod-2h-adversarial",
        language="en",
        duration_sec=7200.0,
        words=words,
        text=" ".join(w.word for w in words),
    )
    return transcript, heatmap_peaks, vocal_peaks


def _parse_chunk_word_bounds(user_prompt: str) -> tuple[int, int]:
    first_line = user_prompt.splitlines()[0]
    words_part = first_line.split("Words:")[1].split("|")[0].strip()
    lo_str, hi_str = words_part.split("-")
    return int(lo_str), int(hi_str)


def _make_arc_payload(
    start_idx: int,
    end_idx: int,
    *,
    virality_score: int,
    title: str,
    broll_cues: list[LLMBRollCue] | None = None,
) -> LLMClipArc:
    mid = (start_idx + end_idx) // 2
    return LLMClipArc(
        start_word_idx=start_idx,
        end_word_idx=end_idx,
        virality_score=virality_score,
        hook=min(25, max(1, virality_score // 4)),
        flow=min(25, max(1, (virality_score - 2) // 4)),
        emotion=min(25, max(1, (virality_score - 1) // 4)),
        shareability=min(25, max(1, (virality_score + 1) // 4)),
        rationale=f"Complete Hook-Context-Payoff arc for {title}.",
        hook_banner="Pricing Changes Everything Now",
        emphasis_words=["pricing", "enterprise", "retention"],
        broll_cues=(
            broll_cues
            if broll_cues is not None
            else [
                LLMBRollCue(
                    start_word_idx=start_idx + 3,
                    end_word_idx=min(end_idx, start_idx + 12),
                    query="saas pricing screen",
                ),
                LLMBRollCue(
                    start_word_idx=mid,
                    end_word_idx=min(end_idx, mid + 8),
                    query="podcast studio debate",
                ),
            ]
        ),
        title=title,
        description=f"Clip breakdown: {title}",
        hashtags=["#pricing", "#saas", "#podcast", "#founders"],
    )


class TestGroqStrictSchemaAndZeroBansAudit:
    """Adversarial checks for strict json_schema, banned references, and zero fallbacks."""

    def test_curator_schema_strict_compliance_and_no_tools(self) -> None:
        schema = build_strict_json_schema(LLMHighlightBatch)
        _assert_strict_json_schema_tree(schema)

        clip_schema = schema["properties"]["clips"]["items"]
        clip_props = clip_schema["properties"]
        assert "title" in clip_props
        assert "description" in clip_props
        assert set(clip_schema["required"]) == {
            "start_word_idx",
            "end_word_idx",
            "virality_score",
            "hook",
            "flow",
            "emotion",
            "shareability",
            "rationale",
            "hook_banner",
            "emphasis_words",
            "broll_cues",
            "title",
            "description",
            "hashtags",
        }
        cue_schema = clip_props["broll_cues"]["items"]
        assert cue_schema["additionalProperties"] is False
        assert set(cue_schema["required"]) == {"start_word_idx", "end_word_idx", "query"}

        recorded_kwargs: list[dict[str, Any]] = []
        valid_json = LLMHighlightBatch(clips=[]).model_dump_json()

        class _FakeCompletions:
            def create(self, **kwargs: Any) -> Any:
                recorded_kwargs.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=valid_json))],
                    usage=SimpleNamespace(total_tokens=450),
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        provider = GroqProvider(
            api_key="gsk-audit-key",
            client=fake_client,
            rate_limiter=TokenBucket(time_fn=lambda: 0.0, sleep_fn=lambda _: None),
        )
        out = provider.generate_structured(
            system_prompt="Curate highlights",
            user_prompt="0:hello 1:world",
            response_model=LLMHighlightBatch,
        )
        assert out.clips == []
        assert len(recorded_kwargs) == 1
        wire = recorded_kwargs[0]
        assert wire["model"] == GROQ_MODEL == "openai/gpt-oss-120b"
        assert wire["reasoning_effort"] == "low"
        assert "tools" not in wire
        assert "tool_choice" not in wire
        assert wire["response_format"]["type"] == "json_schema"
        assert wire["response_format"]["json_schema"]["strict"] is True
        _assert_strict_json_schema_tree(wire["response_format"]["json_schema"]["schema"])

    def test_zero_banned_libraries_models_or_fallback_chains_in_src(self) -> None:
        src_files = sorted((PROJECT_ROOT / "src").rglob("*.py"))
        assert len(src_files) >= 8

        for py_file in src_files:
            content_lower = py_file.read_text(encoding="utf-8").lower()
            for banned in _BANNED_TERMS:
                assert banned not in content_lower, (
                    f"Banned reference {banned!r} found in {py_file}"
                )

        with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
            get_llm_provider(
                AppSettings(
                    _env_file=None,
                    groq_api_key="",
                    gemini_api_key="gem-should-never-fallback",
                    llm=LLMConfig(provider="groq", model="openai/gpt-oss-120b"),
                )
            )

        with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
            get_llm_provider(
                AppSettings(
                    _env_file=None,
                    groq_api_key="gsk-should-never-fallback",
                    gemini_api_key="",
                    llm=LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
                )
            )

        with pytest.raises(LLMConfigError, match="openai/gpt-oss-120b"):
            GroqProvider(
                api_key="gsk-test",
                model="some-other-model",
                client=SimpleNamespace(),
            )

    def test_src_llm_and_curator_import_and_run_without_google_genai_or_key(self) -> None:
        script = (
            "import sys\n"
            "import importlib.abc\n"
            "class _BlockGoogleGenAI(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'google.genai' or fullname.startswith('google.genai.'):\n"
            "            raise ModuleNotFoundError('blocked google.genai')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockGoogleGenAI())\n"
            "sys.modules['google.genai'] = None\n"
            "from types import SimpleNamespace\n"
            "import src.llm\n"
            "from src.contracts import Transcript, WordToken\n"
            "from src.curator import LLMHighlightBatch, curate_highlights\n"
            "from src.llm import GroqProvider, TokenBucket, get_llm_provider\n"
            "assert 'src.llm.gemini_byok' not in sys.modules\n"
            "from src.config import AppSettings, LLMConfig\n"
            "cfg = AppSettings(\n"
            "    _env_file=None,\n"
            "    groq_api_key='gsk-isolated',\n"
            "    gemini_api_key='',\n"
            "    llm=LLMConfig(provider='groq', model='openai/gpt-oss-120b'),\n"
            ")\n"
            "factory_provider = get_llm_provider(cfg)\n"
            "assert isinstance(factory_provider, GroqProvider)\n"
            "assert 'src.llm.gemini_byok' not in sys.modules\n"
            "import src.llm.gemini_byok\n"
            "words = [WordToken(word=f'w{i}', start=i*0.5, end=i*0.5+0.4) for i in range(60)]\n"
            "tr = Transcript(source_id='iso', duration_sec=30.0, words=words)\n"
            "payload = LLMHighlightBatch(clips=[]).model_dump_json()\n"
            "fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(\n"
            "    create=lambda **kw: SimpleNamespace(\n"
            "        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],\n"
            "        usage=SimpleNamespace(total_tokens=400),\n"
            "    )\n"
            ")))\n"
            "gp = GroqProvider(\n"
            "    api_key='gsk-isolated',\n"
            "    client=fake_client,\n"
            "    rate_limiter=TokenBucket(time_fn=lambda: 0.0, sleep_fn=lambda _: None),\n"
            ")\n"
            "assert curate_highlights(tr, settings=cfg, provider=gp) == []\n"
        )
        env = dict(os.environ)
        env.pop("GEMINI_API_KEY", None)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        )


class TestTwoHourPodcastAdversarialPipeline:
    """End-to-end adversarial verification on a 2-hour 18,000-word podcast."""

    def test_two_hour_podcast_chunk_token_cap_signals_and_overlap(self) -> None:
        transcript, heatmap_peaks, vocal_peaks = _synthesize_two_hour_podcast()
        chunks = chunk_transcript(
            transcript,
            heatmap_peaks=heatmap_peaks,
            vocal_peaks=vocal_peaks,
            custom_prompt="only debates about pricing",
        )

        assert 20 <= len(chunks) <= 80
        assert chunks[0].start_word_idx == 0
        assert chunks[-1].end_word_idx == 17_999

        saw_high_replay = False
        saw_vocal_peak = False
        for idx, chunk in enumerate(chunks):
            computed_tokens = estimate_messages_tokens(
                [
                    {"role": "system", "content": chunk.system_prompt},
                    {"role": "user", "content": chunk.user_prompt},
                ]
            )
            assert chunk.estimated_tokens == computed_tokens
            assert computed_tokens <= 2800, (
                f"Chunk {idx} exceeded 2,800 input tokens: {computed_tokens}"
            )
            assert chunk.end_sec - chunk.start_sec <= 720.0 + 1e-6
            assert "FILTER FOCUS: only debates about pricing" in chunk.user_prompt
            if "[HIGH_REPLAY]" in chunk.user_prompt:
                saw_high_replay = True
            if "[VOCAL_PEAK]" in chunk.user_prompt:
                saw_vocal_peak = True

            if idx > 0:
                prev = chunks[idx - 1]
                assert chunk.start_word_idx > prev.start_word_idx
                assert chunk.start_word_idx <= prev.end_word_idx
                assert prev.end_sec - chunk.start_sec >= 60.0

        assert saw_high_replay
        assert saw_vocal_peak

    def test_two_hour_podcast_end_to_end_token_bucket_429_snapping_and_dedup(self) -> None:
        transcript, heatmap_peaks, vocal_peaks = _synthesize_two_hour_podcast()
        planned_chunks = chunk_transcript(
            transcript,
            heatmap_peaks=heatmap_peaks,
            vocal_peaks=vocal_peaks,
            custom_prompt="only debates about pricing",
        )
        assert len(planned_chunks) >= 20

        now = [1000.0]
        sleeps: list[float] = []

        def fake_time() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        bucket = TokenBucket(
            tpm_limit=8000,
            safety_ceiling=7500,
            time_fn=fake_time,
            sleep_fn=fake_sleep,
        )

        # Pick chunk 0/1 overlap region for cross-chunk duplicate adversarial check.
        ov_start = planned_chunks[1].start_word_idx
        ov_end = planned_chunks[0].end_word_idx
        assert ov_end - ov_start >= 100

        # Pick 14 disjoint chunks spread across the 2h podcast to emit 14 valid story arcs (>10).
        stride = max(1, (len(planned_chunks) - 2) // 14)
        candidate_chunk_indices = [
            2 + k * stride for k in range(14) if 2 + k * stride < len(planned_chunks)
        ]
        assert len(candidate_chunk_indices) >= 12

        api_events: list[tuple[float, int, int]] = []
        chunk_idx_cursor = 0
        injected_429_on_chunk_2 = False
        injected_429_no_hdr_on_chunk_5 = False

        class _AdversarialGroqCompletions:
            def create(self, **kwargs: Any) -> Any:
                nonlocal chunk_idx_cursor, injected_429_on_chunk_2, injected_429_no_hdr_on_chunk_5

                assert kwargs["model"] == "openai/gpt-oss-120b"
                assert kwargs["reasoning_effort"] == "low"
                assert "tools" not in kwargs
                assert "tool_choice" not in kwargs
                assert kwargs["response_format"]["json_schema"]["strict"] is True

                sys_msg, user_msg = kwargs["messages"]
                input_tokens = estimate_messages_tokens([sys_msg, user_msg])
                assert input_tokens <= 2800

                c_lo, c_hi = _parse_chunk_word_bounds(user_msg["content"])

                # Simulate HTTP 429 with Retry-After on chunk 2 and without Retry-After on chunk 5.
                if chunk_idx_cursor == 2 and not injected_429_on_chunk_2:
                    injected_429_on_chunk_2 = True
                    raise groq.RateLimitError(
                        message="Rate limit exceeded",
                        response=httpx.Response(
                            429,
                            headers={"retry-after": "3.5"},
                            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat"),
                        ),
                        body={"error": {"message": "rate_limit_exceeded"}},
                    )
                if chunk_idx_cursor == 5 and not injected_429_no_hdr_on_chunk_5:
                    injected_429_no_hdr_on_chunk_5 = True
                    raise groq.RateLimitError(
                        message="Rate limit exceeded",
                        response=httpx.Response(
                            429,
                            headers={},
                            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat"),
                        ),
                        body={"error": {"message": "rate_limit_exceeded"}},
                    )

                current_chunk = chunk_idx_cursor
                chunk_idx_cursor += 1

                # Verify rolling 60s window BEFORE completing call never exceeds 7,500 tokens.
                pre_call_used = bucket.used_tokens()
                assert pre_call_used <= 7500

                arcs: list[LLMClipArc] = []
                if current_chunk == 0:
                    # Include adversarial invalid arcs alongside a lower-scoring overlap arc.
                    arcs.extend(
                        [
                            _make_arc_payload(
                                c_lo,
                                c_lo + 30,  # ~12.35s -> too short (<20s), must be dropped
                                virality_score=99,
                                title="Too Short Should Drop",
                            ),
                            _make_arc_payload(
                                c_lo,
                                min(c_hi, c_lo + 220),  # ~88.35s -> too long (>75s), must drop
                                virality_score=98,
                                title="Too Long Should Drop",
                            ),
                            _make_arc_payload(
                                ov_start,
                                min(ov_end, ov_start + 80),  # ~32.35s overlap arc
                                virality_score=74,
                                title="Overlap Loser",
                            ),
                        ]
                    )
                    arcs.append(
                        LLMClipArc.model_construct(
                            start_word_idx=c_lo + 40,
                            end_word_idx=c_lo + 20,  # inverted -> must drop
                            virality_score=99,
                            hook=25,
                            flow=25,
                            emotion=25,
                            shareability=24,
                            rationale="invalid",
                            hook_banner="Invalid Inverted",
                            emphasis_words=[],
                            broll_cues=[],
                            title="Inverted",
                            description="Invalid",
                            hashtags=[],
                        )
                    )
                elif current_chunk == 1:
                    # Higher-scoring duplicate overlapping the chunk 0 arc + out-of-chunk arc.
                    arcs.extend(
                        [
                            _make_arc_payload(
                                ov_start + 10,
                                ov_start + 90,  # ~32.35s, overlaps chunk 0 arc heavily
                                virality_score=96,
                                title="Overlap Winner",
                                broll_cues=[
                                    # Intentionally extend outside clip indices to test clamping!
                                    LLMBRollCue(
                                        start_word_idx=max(0, ov_start - 20),
                                        end_word_idx=ov_start + 30,
                                        query="pricing chart",
                                    ),
                                    LLMBRollCue(
                                        start_word_idx=ov_start + 50,
                                        end_word_idx=ov_start + 200,
                                        query="founder whiteboard",
                                    ),
                                    LLMBRollCue(
                                        start_word_idx=ov_start + 60,
                                        end_word_idx=ov_start + 70,
                                        query="ignored third cue",
                                    ),
                                ],
                            ),
                            _make_arc_payload(
                                0,  # outside chunk 1 -> must be rejected!
                                80,
                                virality_score=99,
                                title="Out Of Chunk Bounds",
                            ),
                        ]
                    )
                elif current_chunk in candidate_chunk_indices:
                    pos = candidate_chunk_indices.index(current_chunk)
                    # Alternate between exact ~20s, ~45s, and ~75s clips inside chunk interior.
                    span_words = [50, 110, 187][pos % 3]
                    arc_start = c_lo + 10
                    arc_end = min(c_hi - 5, arc_start + span_words)
                    if transcript.words[arc_end].end - transcript.words[arc_start].start >= 20.0:
                        arcs.append(
                            _make_arc_payload(
                                arc_start,
                                arc_end,
                                virality_score=80 + (pos % 15),
                                title=f"Podcast Arc {pos + 1}",
                            )
                        )

                payload_json = LLMHighlightBatch(clips=arcs).model_dump_json()
                completion_tokens = min(1800, max(120, len(payload_json) // 4))
                actual_total_tokens = input_tokens + completion_tokens
                api_events.append((now[0], pre_call_used, actual_total_tokens))
                now[0] += 0.25  # small simulated API latency

                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=payload_json))],
                    usage=SimpleNamespace(total_tokens=actual_total_tokens),
                )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=_AdversarialGroqCompletions())
        )
        provider = GroqProvider(
            api_key="gsk-2h-test",
            client=fake_client,
            rate_limiter=bucket,
            max_retries=3,
            base_backoff_sec=1.0,
            max_backoff_sec=30.0,
            sleep_fn=fake_sleep,
        )
        settings = AppSettings(
            _env_file=None,
            groq_api_key="gsk-2h-test",
            llm=LLMConfig(provider="groq", model="openai/gpt-oss-120b", max_completion_tokens=2048),
        )

        clips = curate_highlights(
            transcript,
            heatmap_peaks=heatmap_peaks,
            vocal_peaks=vocal_peaks,
            custom_prompt="only debates about pricing",
            settings=settings,
            provider=provider,
        )

        # Every chunk processed, both 429 retries occurred and recovered cleanly.
        assert chunk_idx_cursor == len(planned_chunks)
        assert injected_429_on_chunk_2
        assert injected_429_no_hdr_on_chunk_5
        assert any(dt == pytest.approx(3.5) for dt in sleeps)  # Retry-After honored
        assert any(dt == pytest.approx(1.0) for dt in sleeps)  # Exponential backoff attempt 0
        assert now[0] - 1000.0 > 120.0  # Rate limiter actually spaced calls across minutes

        # Verify strict rolling 60-second 7,500 TPM ceiling across ALL ~30+ calls!
        for idx, (ts, _pre_used, _tok) in enumerate(api_events):
            rolling_sum = sum(
                tok
                for j, (ts_j, _pre_j, tok) in enumerate(api_events[: idx + 1])
                if ts_j > ts - 60.0
            )
            assert rolling_sum <= 7500, (
                f"Rolling 60s window exceeded 7,500 TPM at call {idx} (t={ts}): {rolling_sum}"
            )

        # Verify top-10 deduplicated results and strict source-clip WordToken snapping.
        assert len(clips) == 10
        assert [c.clip_id for c in clips] == [f"clip-{i:02d}" for i in range(1, 11)]
        scores = [c.virality_score for c in clips]
        assert scores == sorted(scores, reverse=True)
        assert clips[0].title == "Overlap Winner"
        assert clips[0].virality_score == 96.0
        assert all(c.title != "Overlap Loser" for c in clips)
        assert all(
            c.title not in {"Too Short Should Drop", "Too Long Should Drop", "Out Of Chunk Bounds"}
            for c in clips
        )

        for clip in clips:
            assert clip.start_word_idx is not None
            assert clip.end_word_idx is not None
            assert clip.start == transcript.words[clip.start_word_idx].start
            assert clip.end == transcript.words[clip.end_word_idx].end
            assert clip.words == transcript.words[clip.start_word_idx : clip.end_word_idx + 1]
            assert clip.transcript_text == " ".join(w.word for w in clip.words)
            assert 20.0 <= clip.duration <= 75.0
            assert 0.0 <= clip.virality_score <= 99.0
            assert clip.breakdown is not None
            assert 0 <= clip.breakdown.hook <= 25
            assert 0 <= clip.breakdown.flow <= 25
            assert 0 <= clip.breakdown.emotion <= 25
            assert 0 <= clip.breakdown.shareability <= 25
            assert clip.breakdown.rationale
            assert clip.hook_banner
            assert clip.hook_line == clip.hook_banner
            assert len(clip.emphasis_words) >= 1
            assert clip.title
            assert clip.description
            assert len(clip.hashtags) >= 1
            assert 1 <= len(clip.broll_cues) <= 2
            for cue in clip.broll_cues:
                assert clip.start <= cue.start <= cue.end <= clip.end

        for i in range(len(clips)):
            for j in range(i + 1, len(clips)):
                inter = max(
                    0.0,
                    min(clips[i].end, clips[j].end) - max(clips[i].start, clips[j].start),
                )
                min_dur = min(clips[i].duration, clips[j].duration)
                assert inter / min_dur < 0.40

    def test_token_bucket_overshoot_and_exact_60s_expiry_boundary(self) -> None:
        now = [0.0]
        sleeps: list[float] = []

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        bucket = TokenBucket(time_fn=lambda: now[0], sleep_fn=fake_sleep)
        with pytest.raises(ValueError, match="exceeds"):
            bucket.acquire(7501)
        assert sleeps == []

        bucket.acquire(4000)
        now[0] = 30.0
        bucket.acquire(3500)
        assert bucket.used_tokens() == 7500

        # At t=59.999, oldest (t=0.0) has NOT expired yet -> must sleep.
        now[0] = 59.999
        bucket.acquire(1000)
        assert len(sleeps) == 1
        assert sleeps[0] == pytest.approx(0.051, abs=1e-6)
        assert bucket.used_tokens() == 4500
