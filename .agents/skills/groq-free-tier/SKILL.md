---
name: groq-free-tier
description: >-
  Use when implementing audio chunking, Groq whisper-large-v3-turbo transcription,
  or Groq openai/gpt-oss-120b highlight/virality scoring under free-tier limits.
---

# Groq Free-Tier Transcription & Scoring

## 1. Audio-First Ingestion & 25MB Silence Chunking

- Always extract **16kHz mono 32kbps MP3** (`-vn -ar 16000 -ac 1 -b:a 32k`). At 32kbps (~4 KB/s), 25MB holds ~104 minutes, so target a conservative **22MB** (or **~90 min**) cap per upload chunk to leave multipart overhead margin.
- If the MP3 exceeds the byte budget, detect silence boundaries with FFmpeg `silencedetect`:
  ```text
  ffmpeg -i audio.mp3 -af silencedetect=noise=-30dB:d=0.4 -f null -
  ```
- Pick the `silence_start`/`silence_end` midpoint closest to each target split boundary (never exceeding 25MB), and slice losslessly via `-c copy -ss <start> -to <end>` (or `-t <dur>`).
- Record each chunk's exact `offset_sec` in **source-clip time**.

## 2. Whisper Transcription & Word Offset Merging

- Model: **`whisper-large-v3-turbo`** ONLY (no local fallback).
- Required API parameters:
  - `response_format="verbose_json"`
  - `timestamp_granularities=["word", "segment"]`
- When merging multi-chunk responses:
  - Add `chunk.offset_sec` to every word's `start` and `end` and every segment's `start` and `end`.
  - Concatenate words and segments in chunk order; verify monotonic timestamps (`word.start >= prev_word.start` clamped if boundary jitter occurs).
  - Never alter timestamps to post-jump-cut time here — all outputs stay in **source-clip time**.

## 3. `openai/gpt-oss-120b` 8,000 TPM Sliding-Window Token Bucket

- Free-tier Groq `openai/gpt-oss-120b` enforces an **8,000 TPM** (tokens per minute) ceiling.
- Maintain a 60-second sliding-window ledger of `(monotonic_ts, total_tokens)`:
  1. Prune entries older than `now - 60.0`.
  2. Estimate `needed_tokens = estimate_tokens(messages) + max_completion_tokens` (using ~4 chars/token + safety margin).
  3. While `sum(window_tokens) + needed_tokens > 8000`, sleep until the oldest entry expires (`oldest_ts + 60.05 - now`).
  4. Record actual `usage.total_tokens` (replacing the pre-reservation) upon response; on HTTP `429`, honor `Retry-After` with bounded exponential backoff, **never** silently switching models/providers.

## 4. Strict `json_schema` Rules

- Call `openai/gpt-oss-120b` with:
  - `reasoning_effort="low"`
  - `response_format={"type": "json_schema", "json_schema": {"name": "...", "strict": True, "schema": ...}}`
- Every object node in the JSON schema **MUST** set `"additionalProperties": false` and list all fields in `"required"`.
- Parse directly into a Pydantic model and validate clip bounds against source audio duration.
