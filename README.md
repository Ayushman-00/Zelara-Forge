# Zelara Forge

**Free, local-first vertical video studio & single-pass FFmpeg automation engine.**

[![CI](https://github.com/Ayushman-00/Zelara-Forge/actions/workflows/ci.yml/badge.svg)](https://github.com/Ayushman-00/Zelara-Forge/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](LICENSE)
[![Groq Free Tier](https://img.shields.io/badge/AI-100%25%20Free%20Groq%20Default-f59e0b)](config/config.yaml)

Zelara Forge is an independent open-source project by [Ayushman-00](https://github.com/Ayushman-00) that turns long-form YouTube videos or local recordings (speech or voiceless) into multi-aspect (`9:16`, `1:1`, `4:5`) clips up to `1080p60` / `4K30` via an **audio-first / 320px vision-first, zero-fallback** AI pipeline and **single-pass hardware-accelerated FFmpeg**—paired with the **Zelara Forge Web Studio** NLE, headless batch CLI, and a 13-tool stdio MCP server.

![Zelara Forge Studio — 3-Pane NLE Workspace](docs/images/studio-workspace.png)

---

## Architecture Overview (Zero-Fallback Audio-First Pipeline)

Every stage follows a single deterministic path with shared **source-clip timestamps** mapped cleanly at render time:

1. **Audio-First & Voiceless Ingestion (`src/ingest.py`)**
   - Extracts `16 kHz` mono `32 kbps` MP3 (`-ar 16000 -ac 1 -b:a 32k`) with silence-boundary chunking (`22 MB` max / `90 min` ceiling, `-30 dB` / `0.4s` silence splits). For voiceless clips (`probe_has_audio_stream == False`), synthesizes a valid silent 16 kHz MP3 and fetches a lightweight `360p` visual proxy (`fetch_visual_analysis_proxy`) without downloading 1080p source files.
   - Optional **Timeframe Trimmer** (`analyze_start_sec`, `analyze_end_sec`) extracts/downloads only the chosen audio range while preserving original source-clip timestamps.
   - **Never** downloads full 1080p video before highlight curation. Winning clip spans are fetched lazily via `yt-dlp --download-sections` (`bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]`).
2. **Groq Transcription, Imported Audio Alignment & Multimodal Curation (`src/transcribe.py`, `src/curator.py`, `src/multimodal_vision.py`, `src/llm/`)**
   - **Transcription & Imported Audio**: Groq `whisper-large-v3-turbo` (`verbose_json`, `word` + `segment` timestamps) with optional **Custom Whisper Vocabulary** (`custom_vocabulary` prompt terms). Skips Groq upload automatically on voiceless media (`has_audio=False`), and supports transcribing/aligning imported audio tracks (`.mp3`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.flac`) via `transcribe_imported_audio(...)`.
   - **Duration-Scaled Highlight Scoring**: Free Groq `openai/gpt-oss-120b` (`reasoning_effort="low"`, strict `json_schema` with `additionalProperties: false`, 8,000 TPM sliding-window rate limiter). Curates 20–75s self-contained story arcs across 4 dimensions (`Hook`, `Flow`, `Emotion`, `Shareability`, 0–25 each) blended with YouTube Most-Replayed heatmaps and 16 kHz vocal energy peaks, automatically scaling clip targets by analyzed duration (`2` up to 5 min, `3–5` for 5–15 min, `6–12` for 15–30 min, `12–22` for 30–60 min, `22–35` for >60 min, or explicit `max_clips` override) with per-chunk quotas across multi-chunk podcasts.
   - **Voiceless / Visual-First Multimodal Curation (`src/multimodal_vision.py`)**: Samples up to 16 `320px`-wide keyframes and shot/motion signals via FFmpeg; when `GEMINI_API_KEY` is configured, curates visual Shorts via Gemini `gemini-3.5-flash` (`curation_mode="multimodal_vision"`, failing loudly via `MultimodalVisionError` on API/schema errors), or runs offline `320px` FFmpeg motion + shot-cut scoring (`curation_mode="visual_motion"`) when no Gemini key is set.
   - **Zero Fallback Chains**: Errors fail loudly rather than silently switching models or providers.
3. **Low-CPU Face, Speaker & Motion Tracking (`src/vision_probe.py`, `src/reframer.py`)**
   - Decodes a `320px @ 2.5 FPS` FFmpeg raw RGB pipe into MediaPipe Face Landmarker (`assets/models/face_landmarker.task`) plus pure-NumPy RGB frame-diff motion-centroid telemetry for non-face footage—zero 1080p Python frame decoding.
   - Classifies shots into `single_crop`, `active_speaker_cut`, `split_vertical_2speaker`, `screenshare_pip`, or `retention_split` across `9:16`, `1:1`, and `4:5`, emitting clamped FFmpeg `sendcmd` pan/cut keyframes.
4. **Single-Pass FFmpeg Render, Imported Audio Mixing & NLE Exports (`src/renderer.py`, `src/sfx_synth.py`, `src/ass_builder.py`, `src/hw_encoder.py`, `src/timeline.py`, `src/fcpxml_export.py`, `src/cover_extractor.py`, `src/hook_variants.py`)**
   - `TimelineMapper` deterministically converts source-clip timestamps (captions, `sendcmd` coordinates, punch zooms, profanity bleeps, micro-SFX triggers, B-roll cues, `.fcpxml` markers) into post-jump-cut output time.
   - Collapses jump-cuts (`trim`/`atrim` + `concat`), optional **Seamless Loop** tail tightening (`<= 0.06s` + `25ms` audio fade-in/out), **Studio Color Polish** (`eq` + `unsharp`), dynamic framing or looping `retention_split` background stacking, `1.07x` emphasis punch-in zooms, optional Pixabay B-roll overlays, multi-aspect `.ass` word-pop captions + 2.5s Hook Banner (scaled cleanly to `1080p30`, `1080p60`, or `4k30` with Devanagari/non-Latin font fallback), top-edge amber **Retention Progress Bar** (`4px` @ 1080p / `8px` @ 4K), broadcast voice mastering, optional **Imported Audio Attachment** (`custom_audio_mode="replace"` or `"mix"` with `custom_audio_volume`, 48 kHz stereo resampling/padding, continuous `[clip.start, clip.end]` A/V sync lock, and `0.0s`-anchored `.ass` captions), exact-token `1 kHz` profanity bleeping, **Procedural Micro-SFX** (`src/sfx_synth.py` pure-NumPy `pop.wav`, `whoosh.wav`, `tick_zoom.wav` mixed cleanly via `adelay` + `amix=normalize=0` with zero voice-drop), `sidechaincompress` music ducking, and optional Brand Kit intro/outro stitching into **one `-filter_complex_script` pass**.
   - Auto-probes hardware H.264 encoders via 1-frame null-mux test (`h264_nvenc` -> `h264_qsv` -> `h264_amf` -> `h264_videotoolbox` -> `libx264 -preset veryfast -crf 21 -threads 4`), caps software filter threads (`render.filter_threads: 2`) when GPU encoding is active, and runs **Simultaneous GPU Batch Rendering** (`render.max_parallel_jobs: "auto"` -> `2` concurrent clip workers on hardware GPU encoders or `1` on CPU `libx264`).

---

## Zelara Forge Web Studio

Launch the FastAPI + SSE studio (`python cli.py serve`) for an obsidian 3-pane NLE workspace (`src/web/`):

- **Advanced Intake & Parallel Batch Studio**: In `+ New Video`, expand **Advanced Analysis** to set **Clip Count** (`Auto | 2 | 5 | 10 | 20`), optional **Start–End Timeframe Trimmer**, **Custom Vocabulary** terms, and optional **Attach Audio Track** (`audio_file`, `.mp3/.wav/.m4a/.aac/.ogg/.flac`) for voiceless or voiceover-driven videos. Clips curated visually or with attached audio display crisp monochrome `Visual AI` / `Audio` badges. During batch renders, the top bar displays live simultaneous worker status and activates **`Download All (.ZIP)`** (`GET /api/jobs/{job_id}/export-zip`) once multiple clips are rendered.
- **Word-Level Transcript & 1-Click Translation**: Flow-prose word timing, double-click inline typo corrections, `[`/`]` playhead trim shortcuts, `Seek` / `Set Start` / `Set End` / `Highlight Word` modes, and 1-click **Translate ▾** (`English`, `Hinglish`, `Hindi`, `Spanish`, `French`, `German`, `Portuguese`) with instant **Revert Original**.
- **Visual Style, Imported Audio & Pro Finishing**: Live Brand Kit swatches (`spotlight`, `pillbox`, `minimal`, `neon`, plus custom Brand Kit CRUD with optional `intro_clip` / `outro_clip`), **Aspect Ratio** pills (`9:16`, `1:1`, `4:5`), **Export Quality** pills (`1080p30`, `1080p60`, `4K`), 5 wireframe reframe cards (`Auto`, `Single`, `2-Up Split`, `Screen + Cam`, `Retention Split` with `backgrounds/` clip uploader), 2.5s Hook Banner editor, 9 pipeline switches (**Jump-Cuts**, **Pixabay B-Roll**, **Burn Captions**, **Punch-In Zooms**, **Profanity Bleep**, **Micro-SFX**, **Color Polish**, **Progress Bar**, **Seamless Loop**), per-clip Background Music selector & volume control, and **Imported Audio & Subtitles** (`Import Audio` -> Groq `whisper-large-v3-turbo` subtitle sync, `Replace | Mix` mode toggle, `Track Gain` slider, and `Remove` to restore original words).
- **Live Darkroom Stage**: Dynamic `9:16 | 1:1 | 4:5` stage (`1080p` and `4K` spec readouts) with synchronized video playback, synchronized imported `<audio>` draft playback, live HTML Hook Banner + word-pop caption preview, platform safe-zone overlay, and **Live Draft** mode keeping the existing video visible underneath live edits whenever a re-render is pending.
- **Publish, 3x A/B Hooks, NLE Export & Cover Extractor**: 1-click **`Generate 3 A/B Hooks`** (`Contrarian`, `Curiosity Gap`, `Outcome-First` clickable cards applying `hook_banner` + `title`), **Copy Caption + Hashtags**, jump-cut-remapped **Download .SRT** and **Download .ASS** subtitles, pure-Python **Export .FCPXML** (`v1.10` rational timelines for DaVinci Resolve / Final Cut Pro), MediaPipe + Laplacian sharpness **Extract Cover JPG**, and YouTube Data API v3 upload/scheduling.

| Style, Export Quality & Pro Finishing Controls | 3x A/B Hook Variants, Cover JPG & Bulk Export |
| :---: | :---: |
| ![Style & Layout Controls](docs/images/studio-style-layout.png) | ![Publish & A/B Hook Variants](docs/images/studio-publish-hooks.png) |

| Live Draft 9:16 Stage & Safe-Zone Preview |
| :---: |
| ![Live Draft 9:16 Preview](docs/images/studio-live-preview.png) |

---

## 60-Second Quickstart (1-Key 100% Free Groq Setup)

### Prerequisites

- **Python `3.11+`**
- **`ffmpeg` and `ffprobe`** installed and available on your `PATH`

### 1. Clone, Create a Virtual Environment & Install

**Windows (PowerShell):**

```powershell
git clone https://github.com/Ayushman-00/Zelara-Forge.git
cd Zelara-Forge
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

**macOS / Linux:**

```bash
git clone https://github.com/Ayushman-00/Zelara-Forge.git
cd Zelara-Forge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Configure Your Single Free `GROQ_API_KEY`

Copy `.env.example` to `.env` and add one free [Groq Cloud](https://console.groq.com/) API key. No other keys are required to ingest, transcribe, score highlights, track speakers, caption, and render vertical clips:

```env
GROQ_API_KEY="gsk_your_groq_api_key_here"
```

### 3. Launch Web Studio or Run End-to-End CLI

Start Zelara Forge Web Studio at `http://127.0.0.1:8000`:

```bash
python cli.py serve
```

Or generate ranked vertical clips directly from a YouTube URL or local media file:

```bash
python cli.py run --source "https://www.youtube.com/watch?v=VIDEO_ID" --top-k 3 --preset spotlight
```

*(Optional)* Verify your Groq Whisper + strict JSON schema setup live:

```bash
python scripts/smoke_live_groq.py
```

---

## Optional Add-Ons

All add-ons below are strictly optional. Leaving them unconfigured will never block core pipeline execution.

### 1. Optional Free Stock AI B-Roll (`PIXABAY_API_KEY`)

Add an instant, 100% free [Pixabay Video API](https://pixabay.com/api/docs/) key (`100 req/min`, commercial-safe, zero watermarks) to `.env` to enable automatic portrait stock B-roll overlays for visual cues, with 24-hour local caching of both API search responses and MP4 clips under `downloads/broll/`:

```env
PIXABAY_API_KEY="your_pixabay_api_key_here"
```

> This is an optional visual enhancement—**not** a backup or core requirement. When unset, B-roll cues are skipped cleanly with zero HTTP calls.

### 2. Optional Gemini Multimodal Vision & BYOK Highlight LLM (`GEMINI_API_KEY`)

Adding `GEMINI_API_KEY` to `.env` automatically enables **Gemini `gemini-3.5-flash` multimodal visual curation** (`multimodal.mode: "auto"`) for voiceless videos via `320px` FFmpeg keyframes (`src/multimodal_vision.py`); when `GEMINI_API_KEY` is unset, voiceless clips fall back cleanly to offline `320px` FFmpeg motion + shot-cut scoring (`visual_motion`).

Speech highlight curation defaults to 100% free Groq `openai/gpt-oss-120b`. To bring your own Google Gemini key for speech highlight curation as well:

1. Install the optional `gemini` extra:
   ```bash
   pip install -e ".[gemini,dev]"
   ```
2. Add `GEMINI_API_KEY` to `.env`:
   ```env
   GEMINI_API_KEY="your_gemini_api_key_here"
   ```
3. Explicitly set `llm.provider` and `llm.model` in `config/config.yaml`:
   ```yaml
   llm:
     provider: "gemini"
     model: "gemini-2.5-pro"
   ```

> **Zero Fallback Policy**: Transcription always runs on Groq `whisper-large-v3-turbo`, and highlight curation never silently falls back between Groq and Gemini.

### 3. Optional YouTube Browser Cookies & Data API v3 Scheduling

- **Browser Cookies (Age-Gated / Member Videos)**: Set `ingest.cookies_from_browser` (`chrome`, `edge`, `firefox`, `brave`) or `ingest.cookies_file` (`credentials/cookies.txt`) in `config/config.yaml`, or select a browser in the Web Studio **YouTube Cookies** dropdown when submitting a URL.
- **YouTube Data API v3 Upload & Scheduling**: Place your Google Cloud OAuth 2.0 Desktop Client JSON at `credentials/client_secret.json`. First upload completes local OAuth consent and caches `credentials/token.json`. Scheduled publishing (`--publish-at` / Studio Publish & SEO) requires `privacy_status: "private"`.

### 4. Optional Background Music (`music/`) & Retention Backgrounds (`backgrounds/`)

- **Background Music (`music/`)**: Drop `.mp3`, `.wav`, `.m4a`, or `.ogg` tracks into `music/` (or upload tracks directly in Studio `Style & Layout`). Select a track per clip or via `--music` and tune volume (`0%–50%`, default `22%`); FFmpeg automatically ducks music under speech via `sidechaincompress`.
- **Retention Split Backgrounds (`backgrounds/`)**: Drop `.mp4`, `.mov`, `.mkv`, `.webm`, or `.m4v` looping gameplay/B-roll clips into `backgrounds/` (or upload in Studio) for `retention_split` vertical stacking.

---

## Full CLI Reference

Run commands with `.venv\Scripts\python.exe cli.py ...` (Windows) or `python cli.py ...` (activated venv):

| Command | Purpose | Example |
| --- | --- | --- |
| `serve` | Launch Zelara Forge Web Studio (`127.0.0.1:8000`) | `python cli.py serve --host 127.0.0.1 --port 8000` |
| `mcp` | Launch Zelara Forge stdio MCP server for AI agents | `python cli.py mcp` |
| `analyze` | Audio-first ingest, Groq transcription & highlight JSON | `python cli.py analyze --source "URL_OR_FILE" --prompt "founder lessons" -o output/logs/analysis.json` |
| `render` | Lazily download & render clips from `AnalyzeResult` JSON | `python cli.py render --analyze-file output/logs/analysis.json --clips clip-01 --preset spotlight --music track.mp3` |
| `run` | End-to-end `analyze` + `render_selected` | `python cli.py run --source "video.mp4" --top-k 3 --preset pillbox --output-dir output/final` |
| `watch` | Watch a directory for `.json` job specs (`done/` & `failed/`) | `python cli.py watch jobs/ --interval 5` (add `--once` for single pass) |
| `upload` | Upload rendered vertical MP4 to YouTube via OAuth 2.0 | `python cli.py upload --file output/final/job_clip-01.mp4 --title "My Short #Shorts" --tags ai,shorts --privacy private --publish-at "2026-12-10T15:00:00Z"` |

### Render & Watch Options

- **Shared `render` / `run` flags**: `--top-k`, `--preset` (`spotlight`, `pillbox`, `minimal`, `neon`, or JSON path), `--music`, `--no-jump-cuts`, `--no-captions`, `--output-dir`, `--config`.
- **Headless Folder Watcher (`watch <jobs_dir> [--interval 5] [--once]`)**: Drop JSON specs modeled on [`config/job_template.json`](config/job_template.json) into `<jobs_dir>`. Completed specs archive to `<jobs_dir>/done/`; errors archive to `<jobs_dir>/failed/` alongside a `.error.log` traceback.

---

## Agentic MCP Server (`cli.py mcp`)

Zelara Forge exposes a native stdio **Model Context Protocol (MCP)** server (`src/mcp_server.py`) so AI coding agents (Google Antigravity, Claude Desktop, Cursor) can drive the full audio-first pipeline programmatically. All Python logging routes strictly to `stderr` so `stdout` stays pure JSON-RPC 2.0.

### Exposed MCP Tools (13)

| Tool | Purpose |
| --- | --- |
| `zelara_analyze(source, custom_prompt=None, cookies_from_browser=None, max_clips=None, analyze_start_sec=None, analyze_end_sec=None, custom_vocabulary=None, audio_path=None, multimodal_mode=None)` | Ingest 16 kHz audio or 320px visual keyframes (with optional timeframe trimming, custom Whisper vocabulary, imported `audio_path`, and `multimodal_mode`), transcribe via Groq, and return `job_id` plus duration-scaled ranked clips (or `max_clips` override). |
| `zelara_list_jobs()` | List all persisted and active Zelara Forge jobs newest-first. |
| `zelara_get_job(job_id)` | Return full clip states and `word_index`-annotated transcripts for a job. |
| `zelara_update_clip(job_id, clip_id, start_word_idx=None, end_word_idx=None, preset=None, aspect_ratio=None, layout_mode=None, retention_background=None, hook_banner=None, jump_cuts_enabled=None, broll_enabled=None, punch_zoom_enabled=None, profanity_bleep_enabled=None, music_file=None, music_volume=None, micro_sfx_enabled=None, color_polish_enabled=None, progress_bar_enabled=None, seamless_loop_enabled=None, export_quality=None, custom_audio_mode=None, custom_audio_volume=None)` | Update word trim boundaries, Brand Kit preset, aspect ratio (`9:16`, `1:1`, `4:5`), layout mode, retention background, hook banner, pipeline/Pro Finish toggles (`jump_cuts`, `broll`, `punch_zoom`, `profanity_bleep`, `micro_sfx`, `color_polish`, `progress_bar`, `seamless_loop`), `export_quality` (`1080p30`, `1080p60`, `4k30`), imported audio mode/volume (`custom_audio_mode`, `custom_audio_volume`), and background music via `JobManager`. |
| `zelara_import_clip_audio(job_id, clip_id, audio_path, audio_mode="replace", audio_volume=1.0)` | Attach a local audio track to a clip, transcribe via Groq `whisper-large-v3-turbo`, and align `0.0s`-anchored captions. |
| `zelara_remove_clip_audio(job_id, clip_id)` | Detach an imported audio track from a clip and restore preserved original words/subtitles. |
| `zelara_render_clips(job_id, clip_ids)` | Trigger parallel single-pass FFmpeg rendering for selected clips and return `.mp4` paths, durations, encoder used, file sizes, and auto-extracted cover paths. |
| `zelara_export_subtitles(job_id, clip_id, fmt="srt")` | Export jump-cut-remapped `.srt` or `.ass` subtitles to `output/final/` and return the file path and content. |
| `zelara_export_fcpxml(job_id, clip_id)` | Export an NLE-ready `.fcpxml` (`v1.10`) timeline with rational frame-quantized timestamps and markers for DaVinci Resolve / Final Cut Pro. |
| `zelara_translate_clip(job_id, clip_id, target_language=None, revert=False)` | Translate clip transcript, title, and hook banner into any of the 7 supported languages (or set `revert=True` to restore preserved originals). |
| `zelara_extract_cover(job_id, clip_id, include_hook_banner=True, hook_text=None)` | Score clip frames via MediaPipe expressiveness + NumPy Laplacian sharpness and extract a crisp `.jpg` cover image with optional Hook Banner text. |
| `zelara_generate_hook_variants(job_id, clip_id)` | Generate and persist 3 distinct A/B hook banner & SEO title variants (`Contrarian`, `Curiosity Gap`, `Outcome-First`) via Groq `openai/gpt-oss-120b`. |
| `zelara_schedule_youtube(job_id, clip_id, publish_at=None, privacy="private")` | Upload a rendered clip to YouTube via OAuth 2.0 with optional ISO-8601 `publish_at` scheduling (requires `privacy="private"`). |

### Client Configuration (`mcp_config.json`)

Copy [`.agents/mcp_config.example.json`](.agents/mcp_config.example.json) into Google Antigravity (`~/.gemini/config/mcp_config.json` or `.agents/mcp_config.json`), Claude Desktop, or Cursor, replacing `/path/to/Zelara-Forge` and placeholder API keys (on macOS/Linux use `.venv/bin/python`):

```json
{
  "mcpServers": {
    "zelara-forge": {
      "command": "/path/to/Zelara-Forge/.venv/Scripts/python.exe",
      "args": [
        "/path/to/Zelara-Forge/cli.py",
        "mcp"
      ],
      "env": {
        "GROQ_API_KEY": "gsk_your_groq_api_key_here",
        "PIXABAY_API_KEY": "",
        "GEMINI_API_KEY": ""
      }
    }
  }
}
```

---

## Low-CPU Benchmark Summary

Measured on Windows 11 (`AMD64`, 6 physical / 12 logical CPU cores, 15.31 GB RAM, FFmpeg 8.1) running [`scripts/benchmark_30s.py`](scripts/benchmark_30s.py) on a 30.0s `1920×1080 @ 30fps` H.264/AAC synthetic clip (`spotlight` preset, jump-cuts, `sendcmd` crop, `.ass` word-pop captions + 2.5s hook banner, audio mastering, and `render.filter_threads: 2`). See the full report in [`docs/benchmark.md`](docs/benchmark.md).

- **Auto-Detected Hardware Encoder**: `h264_nvenc` (`is_hardware=True`) with `-filter_threads 2 -filter_complex_threads 2`
- **CPU Impact**: **`34.7%` weighted mean CPU** (down **21.7 percentage points / -38.5% relative** vs. the `56.4%` prior baseline, and **-25.6 percentage points / -42.5% relative** vs. the `60.3%` uncapped baseline)
- **Output Verified (`ffprobe`)**: `1080×1920` `h264` + `aac` @ `48000 Hz`, `27.37s` post-jump-cut duration, **`5.7 ms` A/V sync delta**, `7.75 MB` (`8129004` bytes)

| Stage | Wall Time (s) | Mean CPU (%) | Peak CPU (%) | Peak RSS (MB) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `vision_probe` | `0.860` | `65.1%` | `100.0%` | `268.2` | `320x180 @ 2.5 FPS` pipe + MediaPipe (75 frames) |
| `reframer` | `0.001` | `9.5%` | `9.5%` | `118.8` | `single_crop`, `sendcmd` trajectory |
| `renderer` | `10.895` | `32.4%` | `91.8%` | `982.5` | Single-pass FFmpeg (`h264_nvenc`, `-filter_threads 2`) |
| **Total Pipeline** | **`11.755`** | **`34.7%`** | **`100.0%`** | **`982.5`** | **`2.55x realtime`** (30s 1080p clip in 11.76s) |

---

## Project Structure

```text
├── .github/workflows/ci.yml  # CI: architecture & brand hygiene guards, ruff, pytest
├── .agents/
│   └── mcp_config.example.json  # Antigravity / Claude / Cursor MCP config template
├── cli.py                    # Headless CLI (serve, mcp, analyze, render, run, watch, upload)
├── pyproject.toml            # Python 3.11+ package metadata (zelara-forge), Ruff & Pytest config
├── CHANGELOG.md              # Release summary for GitHub Releases
├── .env.example              # Environment template (GROQ_API_KEY + optional keys)
├── config/
│   ├── config.yaml           # Single-path pipeline configuration
│   └── job_template.json     # Batch job spec template for `cli.py watch`
├── presets/                  # Brand Kits (spotlight, pillbox, minimal, neon)
├── assets/
│   ├── fonts/                # SIL-OFL caption fonts (with system font fallback)
│   ├── models/               # MediaPipe face_landmarker.task
│   └── sfx/                  # Procedural 48kHz stereo micro-SFX (pop, whoosh, tick_zoom)
├── music/                    # Local background music tracks (.mp3/.wav/.m4a/.ogg)
├── backgrounds/              # Looping retention-split background videos (.mp4/.mov/.mkv/.webm)
├── credentials/              # Local YouTube OAuth client_secret.json / token.json / cookies
├── scripts/
│   ├── benchmark_30s.py      # 30s 1080p single-pass CPU/RSS/encoder benchmark
│   └── smoke_live_groq.py    # Live Groq Whisper + strict json_schema smoke check
├── docs/
│   ├── benchmark.md          # Full benchmark & ffprobe verification report
│   └── images/               # Tracked Zelara Forge Web Studio screenshots
├── src/
│   ├── contracts.py          # Immutable Pydantic v2 schemas (source-clip timestamps)
│   ├── config.py             # Pydantic Settings + YAML config loader
│   ├── ingest.py             # 16kHz MP3 ingest, voiceless probe & 360p proxy, lazy download
│   ├── transcribe.py         # Groq whisper-large-v3-turbo & imported-audio transcription
│   ├── llm/                  # Groq openai/gpt-oss-120b (default) + optional Gemini BYOK
│   ├── curator.py            # Story-arc highlight extraction & virality scoring
│   ├── multimodal_vision.py  # 320px Gemini multimodal vision & FFmpeg motion Shorts curator
│   ├── vision_probe.py       # 320px @ 2.5 FPS FFmpeg pipe + MediaPipe + NumPy motion centroid
│   ├── reframer.py           # 5-mode multi-aspect framing, motion tracking & sendcmd generator
│   ├── jumpcut.py            # Silence & filler-word jump-cut detection
│   ├── timeline.py           # Deterministic source -> post-jump-cut TimelineMapper
│   ├── ass_builder.py        # Multi-aspect .ass word-pop subtitles, Devanagari fallback & SRT export
│   ├── broll.py              # Optional Pixabay Video API B-roll search & 24h cache
│   ├── fcpxml_export.py      # Pure-Python FCPXML v1.10 rational timeline exporter
│   ├── translator.py         # 7-language clip caption translation & revert via strict LLM schema
│   ├── cover_extractor.py    # MediaPipe + Laplacian sharpness cover .jpg scoring & extraction
│   ├── hook_variants.py      # 3x A/B hook banner & SEO title variant generator
│   ├── sfx_synth.py          # Pure-NumPy procedural micro-SFX WAV synthesizer
│   ├── hw_encoder.py         # 1-frame null-mux hardware H.264 encoder probe
│   ├── ffmpeg_utils.py       # Path escaping & FFmpeg binary resolution
│   ├── renderer.py           # Single-pass FFmpeg -filter_complex_script renderer
│   ├── pipeline.py           # End-to-end analyze & render_selected orchestration
│   ├── uploader.py           # YouTube Data API v3 OAuth 2.0 resumable uploader
│   ├── mcp_server.py         # Stdio MCP server exposing 13 zelara_* agent tools
│   └── web/                  # FastAPI + SSE backend & Zelara Forge Web Studio frontend
└── tests/                    # Unit, E2E FFprobe, CLI watch, and Web Studio API tests
```

---

## Verification

```powershell
.venv\Scripts\ruff.exe check --no-cache src tests cli.py scripts
.venv\Scripts\pytest.exe -p no:cacheprovider -q
```
