"""Standalone live Groq API smoke test (Whisper + strict json_schema LLM).

Never auto-collected by pytest. Loads ``.env`` via ``src.config.load_settings()``,
prints only masked boolean key presence, pass/fail status, and timings (never
prints raw API keys), and verifies:
  1. Groq ``whisper-large-v3-turbo`` (``verbose_json`` + ``word``/``segment``).
  2. Groq ``openai/gpt-oss-120b`` (``reasoning_effort="low"`` + strict
     ``LLMHighlightBatch`` JSON schema).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings  # noqa: E402
from src.contracts import HeatmapPeak, Transcript, VocalPeak, WordToken  # noqa: E402
from src.curator import (  # noqa: E402
    LLMHighlightBatch,
    build_system_prompt,
    format_chunk_prompt,
)
from src.ffmpeg_utils import resolve_ffmpeg_binary  # noqa: E402
from src.llm.groq_provider import GroqProvider  # noqa: E402
from src.transcribe import transcribe_audio  # noqa: E402


def _redact(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _is_usable_key(raw: str) -> bool:
    cleaned = raw.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not (
        lowered.startswith("gsk_your_")
        or lowered.startswith("your_")
        or "placeholder" in lowered
    )


def _generate_4s_speech_like_mp3(out_path: Path) -> Path:
    """Generate a tiny 4.0s 16kHz mono 32kbps speech-like synthetic MP3 via FFmpeg."""
    ffmpeg = resolve_ffmpeg_binary()
    filter_complex = (
        "sine=f=185:r=16000:d=0.90[t0];"
        "anullsrc=r=16000:cl=mono:d=0.25[s0];"
        "sine=f=240:r=16000:d=1.10[t1];"
        "anullsrc=r=16000:cl=mono:d=0.25[s1];"
        "sine=f=195:r=16000:d=1.25[t2];"
        "anullsrc=r=16000:cl=mono:d=0.25[s2];"
        "[t0][s0][t1][s1][t2][s2]concat=n=6:v=0:a=1[out0]"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        filter_complex,
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "32k",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg synthetic MP3 generation failed: {proc.stderr.strip()}")
    return out_path


def _build_realistic_short_transcript() -> (
    tuple[list[WordToken], list[HeatmapPeak], list[VocalPeak]]
):
    """Build a realistic ~30s word-indexed transcript for strict LLM schema smoke testing."""
    script = (
        "Most creators spend four hours editing a single video and still lose viewers in the "
        "first three seconds. Here is the exact three-step hook formula that doubled our "
        "retention overnight. First, never start with a warm hello or channel intro; open on "
        "the sharpest outcome or surprising contrast. Second, cut every silent pause over half "
        "a second so the pacing never stalls. Third, land one clear visual payoff right before "
        "the thirty second mark so viewers rewatch and share it with a friend."
    )
    raw_words = script.split()
    tokens: list[WordToken] = []
    cursor = 0.20
    step = 0.36
    for word in raw_words:
        tokens.append(WordToken(word=word, start=round(cursor, 2), end=round(cursor + 0.30, 2)))
        cursor += step

    heatmap_peaks = [HeatmapPeak(start=1.5, end=8.0, intensity=0.92)]
    vocal_peaks = [VocalPeak(start=6.0, end=12.0, energy=0.88, rms_db=-9.5)]
    return tokens, heatmap_peaks, vocal_peaks


def main() -> int:
    cfg = load_settings()
    groq_key = cfg.groq_api_key.strip()
    key_present = _is_usable_key(groq_key)
    print(f"GROQ_API_KEY present: {key_present}")
    if not key_present:
        print(
            "GROQ_API_KEY is not configured in .env or environment; "
            "skipping live Groq API smoke test."
        )
        return 0

    all_passed = True

    with tempfile.TemporaryDirectory(prefix="smoke_live_groq_") as tmp_dir_str:
        mp3_path = _generate_4s_speech_like_mp3(Path(tmp_dir_str) / "speech_4s.mp3")

        # 1. Live Whisper call: whisper-large-v3-turbo (verbose_json + word & segment)
        t0 = time.perf_counter()
        try:
            transcript = transcribe_audio(
                mp3_path,
                groq_key,
                source_id="smoke-4s",
                settings=cfg,
            )
            whisper_sec = time.perf_counter() - t0
            assert isinstance(transcript, Transcript)
            print(
                f"[PASS] whisper-large-v3-turbo ({whisper_sec:.2f}s) | "
                f"duration={transcript.duration_sec:.2f}s | "
                f"words={len(transcript.words)} | segments={len(transcript.segments)}"
            )
        except Exception as exc:
            whisper_sec = time.perf_counter() - t0
            all_passed = False
            detail = _redact(f"{type(exc).__name__}: {exc}", groq_key)
            print(f"[FAIL] whisper-large-v3-turbo ({whisper_sec:.2f}s) | error={detail}")

    # 2. Live LLM call: openai/gpt-oss-120b with strict LLMHighlightBatch json_schema
    words, heatmap_peaks, vocal_peaks = _build_realistic_short_transcript()
    system_prompt = build_system_prompt(min_duration_sec=20.0, max_duration_sec=75.0)
    user_prompt = format_chunk_prompt(
        words,
        0,
        len(words) - 1,
        heatmap_peaks=heatmap_peaks,
        vocal_peaks=vocal_peaks,
        min_duration_sec=20.0,
        max_duration_sec=75.0,
        source_title="Creator Retention Hook Breakdown",
    )

    t1 = time.perf_counter()
    try:
        provider = GroqProvider(
            api_key=groq_key,
            model=cfg.llm.model,
            reasoning_effort=cfg.llm.reasoning_effort,
            temperature=cfg.llm.temperature,
            max_completion_tokens=cfg.llm.max_completion_tokens,
            tpm_limit=cfg.llm.tpm_limit,
            max_retries=1,
        )
        batch = provider.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=LLMHighlightBatch,
        )
        llm_sec = time.perf_counter() - t1
        assert isinstance(batch, LLMHighlightBatch)
        print(
            f"[PASS] {cfg.llm.model} strict json_schema ({llm_sec:.2f}s) | "
            f"clips_returned={len(batch.clips)}"
        )
    except Exception as exc:
        llm_sec = time.perf_counter() - t1
        all_passed = False
        detail = _redact(f"{type(exc).__name__}: {exc}", groq_key)
        print(f"[FAIL] {cfg.llm.model} strict json_schema ({llm_sec:.2f}s) | error={detail}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
