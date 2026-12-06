---
trigger: always_on
---

# Architecture Guardrails (Non-Negotiable)

These rules govern all application code, tests, and tooling in this repository. Do not drift, improvise alternatives, or re-introduce fallback chains.

## 1. One Path Only (Zero Fallback Chains)

- **Transcription**: Groq `whisper-large-v3-turbo` **ONLY** (`response_format="verbose_json"`, `timestamp_granularities=["word", "segment"]`).
- **Default Highlight / Virality LLM**: 100% Free Groq `openai/gpt-oss-120b` (`reasoning_effort="low"`, strict `json_schema` with `additionalProperties: false`).
- **Optional BYOK LLM**: `GeminiProvider` sits behind an `LLMProvider` protocol **ONLY** when a user explicitly configures `llm.provider: "gemini"` + `GEMINI_API_KEY`. **NEVER** silently fallback between providers (or from one model to another). Fail loudly on provider errors.
- **BANNED Libraries, Models & Paths** (never import, depend on, configure, or reference as fallbacks):
  - `faster-whisper` (`faster_whisper`)
  - `openai-whisper`
  - `ctranslate2`
  - `torch`
  - `ollama`
  - `youtube-transcript-api` (`youtube_transcript_api`)
  - `webvtt-py`
  - `streamlit`
  - `customtkinter`
  - `cv2.VideoWriter` (`VideoWriter`)
  - `llama-3.3-70b-versatile` (`llama-3.3-70b`)
  - `gemini-2.5-flash`

## 2. Low-CPU & Single-Pass FFmpeg Invariant

- **Audio-First Ingestion ONLY**:
  - Extract/ingest **16kHz mono 32kbps MP3** (`-ar 16000 -ac 1 -b:a 32k`) for transcription and highlight scoring.
  - **NEVER** download the full 1080p source video before highlight scoring.
  - Download winning clip sections **only** via `yt-dlp --download-sections` using DASH (`bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]`).
- **No 1080p Python Frame Decoding**:
  - **NEVER** decode 1080p video frames in Python (no `cv2.VideoCapture` at full resolution, no `cv2.VideoWriter`).
  - Face / active-speaker tracking **MUST** read a **320px-wide @ 2.5 FPS** FFmpeg raw RGB pipe into **MediaPipe Face Landmarker** and emit FFmpeg `sendcmd` coordinates.
- **Single-Pass FFmpeg Render**:
  - Collapse jump-cuts, dynamic crop/split layouts, B-roll overlay, `.ass` word-pop captions, hook banner, broadcast audio filter, and music ducking into **ONE single-pass FFmpeg `filter_complex`**.
  - Auto-detect hardware H.264 encoder in priority order via 1-frame null-mux probe:
    `h264_nvenc` -> `h264_qsv` -> `h264_amf` -> `h264_videotoolbox` -> `libx264 -preset veryfast -crf 21 -threads 4`.

## 3. Shared Timeline Contract

- All upstream modules (transcription, silence/jump-cut detection, highlight scoring, face tracking, B-roll selection, hook banner) **MUST** emit timestamps in **source-clip time**.
- `TimelineMapper` deterministically maps `source time -> post-jump-cut output time` inside the renderer (for `.ass` captions, `sendcmd` keyframes, B-roll, and overlays).

## 4. Windows Environment & Tooling Invocation

- Always invoke Python, pytest, and ruff via `.venv/Scripts/python.exe`, `.venv/Scripts/pytest.exe`, and `.venv/Scripts/ruff.exe` (never rely on global `python`, `pytest`, or `ruff` on `PATH` inside Windows Antigravity subshells).
