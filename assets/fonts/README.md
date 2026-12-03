# Bundled Font Directory (`assets/fonts/`)

Place SIL-OFL caption fonts here for deterministic `libass` rendering:

- `Montserrat-Black.ttf` (SIL Open Font License 1.1)
- `Anton-Regular.ttf` (SIL Open Font License 1.1)

When online, `src.ass_builder.ensure_fonts()` downloads missing SIL-OFL `.ttf`
files into this directory atomically via `httpx`. When running offline or when
a font file is not present here, `src.ass_builder.resolve_font_config()`
gracefully falls back to available bold system sans-serif fonts (`Arial Black`,
`Impact`, `Segoe UI Black`, `DejaVu Sans`) so caption generation and FFmpeg
`libass` burning never fail offline.
