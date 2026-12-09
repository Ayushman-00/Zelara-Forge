# Changelog

## v2.2.0

### Highlights
- **Multi-Aspect Framing & Retention Split (`src/reframer.py`, `src/ass_builder.py`, `src/renderer.py`)**: Export clips in `9:16` (`1080×1920`), `1:1` (`1080×1080`), or `4:5` (`1080×1350`) with aspect-aware `.ass` captions, plus a new `retention_split` layout that stacks speaker footage over looping background clips from `backgrounds/` (with Web Studio uploader support).
- **Non-Face Motion Tracking (`src/vision_probe.py`, `src/reframer.py`)**: Added pure-NumPy RGB frame-diff motion-centroid tracking on the `320px @ 2.5 FPS` pipe so screen recordings and B-roll footage stay centered without full-res decoding.
- **Single-Pass Render Upgrades (`src/renderer.py`, `src/ass_builder.py`)**: Added optional `1.07x` emphasis punch-in zooms, exact-token `1 kHz` profanity bleeping, Brand Kit `intro_clip` / `outro_clip` stitching, and Devanagari / non-Latin Unicode caption font fallback.
- **FCPXML v1.10 NLE Export (`src/fcpxml_export.py`)**: Pure-Python rational `Fraction` timeline exporter with post-jump-cut spine clips and Hook Banner / B-Roll / caption markers for DaVinci Resolve and Final Cut Pro.
- **1-Click Clip Translation & Revert (`src/translator.py`)**: Translate clip transcripts, titles, and Hook Banners into 7 languages (`English`, `Hinglish`, `Hindi`, `Spanish`, `French`, `German`, `Portuguese`) via strict structured LLM output, with instant revert to preserved originals.
- **Viral Cover Frame Extractor (`src/cover_extractor.py`)**: Scores `320px` sampled frames via MediaPipe face expressiveness and NumPy Laplacian sharpness to extract a crisp `.jpg` cover image with optional Hook Banner overlay.
- **10-Tool Stdio MCP Server (`src/mcp_server.py`, `cli.py mcp`)**: Added `zelara_export_fcpxml`, `zelara_translate_clip`, and `zelara_extract_cover`, expanded `zelara_update_clip` for all v2.2 controls, and added `.agents/mcp_config.example.json`.

### Stock B-Roll, CI & Hygiene
- **Pixabay Video API B-Roll (`src/broll.py`)**: Replaced stock B-roll integration with free Pixabay Video API search, 24-hour local response/MP4 caching, and `httpx`/`httpcore` query-key redaction in logs and exceptions.
- **CI & Repo Hygiene (`.github/workflows/ci.yml`)**: Split GitHub Actions into `fast-checks` and `media-e2e` jobs with architecture guardrails and brand hygiene checks; tracked `music/.gitkeep` and `backgrounds/.gitkeep`.
