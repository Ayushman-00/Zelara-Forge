# Media Downloader & Shorts Automation Pipeline

An audio-first, single-pass FFmpeg pipeline for turning long-form videos into vertical 9:16 Shorts alongside the Media Downloader desktop application.

## Architecture Overview

- **Audio-First Ingestion**: Extracts `16kHz` mono `32kbps` MP3 (`-ar 16000 -ac 1 -b:a 32k`) with silence-boundary chunking (`22 MB` ceiling, `-30 dB` / `0.4s`) before highlight scoring. Full 1080p video is downloaded only for winning clip sections via `yt-dlp --download-sections`.
- **Cloud Transcription**: Groq `whisper-large-v3-turbo` (`verbose_json`, word + segment timestamps in source-clip time).
- **Highlight & Virality Scoring**: Free Groq `openai/gpt-oss-120b` (`reasoning_effort="low"`, strict JSON schema) with an 8,000 TPM sliding-window token bucket, or optional BYOK Gemini (`llm.provider: "gemini"` + `GEMINI_API_KEY`).
- **Low-CPU Face & Speaker Tracking**: `320px @ 2.5 FPS` FFmpeg raw RGB pipe into MediaPipe Face Landmarker emitting `sendcmd` crop coordinates.
- **Single-Pass FFmpeg Rendering**: Collapses jump-cuts, dynamic framing, B-roll overlays, `.ass` word-pop captions + 2.5s hook banner, voice mastering, and `sidechaincompress` music ducking into one FFmpeg `filter_complex` pass with automatic hardware H.264 encoder probing (`h264_nvenc` -> `h264_qsv` -> `h264_amf` -> `h264_videotoolbox` -> `libx264`).
- **Web API & YouTube Upload**: FastAPI service (`uvicorn`) and resumable OAuth 2.0 YouTube Data API v3 uploader (`src/uploader.py`).

## Project Structure

```text
├── config/config.yaml        # Pipeline configuration
├── .env.example              # Environment variable template
├── pyproject.toml            # Consolidated dependencies and tool config
├── src/
│   ├── contracts.py          # Immutable Pydantic v2 domain schemas (source-clip time)
│   ├── config.py             # Pydantic Settings + YAML configuration loader
│   └── uploader.py           # YouTube Data API v3 OAuth 2.0 resumable uploader
├── main.py                   # Desktop Media Downloader GUI entry point
├── core/                     # Desktop downloader core utilities
└── ui/                       # Desktop downloader UI tabs
```

## Setup

1. Install FFmpeg and ensure `ffmpeg` / `ffprobe` are on your `PATH`.
2. Create and activate the virtual environment, then install dependencies:
   ```bash
   .venv/Scripts/python.exe -m pip install -e ".[dev]"
   ```
   For optional BYOK Gemini support:
   ```bash
   .venv/Scripts/python.exe -m pip install -e ".[gemini,dev]"
   ```
3. Copy `.env.example` to `.env` and add your `GROQ_API_KEY` (and optional `PEXELS_API_KEY`).
4. For YouTube uploads, place your Google OAuth 2.0 Desktop client JSON at `credentials/client_secret.json`.

## Verification

```bash
.venv/Scripts/ruff.exe check src tests
.venv/Scripts/pytest.exe
```
