---
name: ass-word-pop
description: >-
  Use when generating .ass subtitles with PlayRes 1080x1920, platform safe zones (MarginV=420),
  2-4 word chunked per-word scale-pop animations, and 2.5s Hook Title Banners.
---

# `.ass` Word-Pop Captions & Hook Banner

## 1. Canvas & Platform Safe Zone

- `[Script Info]` header **MUST** declare:
  - `ScriptType: v4.00+`
  - `PlayResX: 1080`
  - `PlayResY: 1920`
  - `WrapStyle: 2`
  - `ScaledBorderAndShadow: yes`
- Caption style (`Default` / `WordPop`):
  - `Alignment: 2` (bottom-center)
  - `MarginV: 420` (keeps captions above Shorts/Reels/TikTok descriptions, buttons, and progress bars)
  - `MarginL: 60`, `MarginR: 60`
  - Bold sans-serif font bundled in `assets/fonts` (e.g., `Montserrat-ExtraBold` / `Inter-Bold`), `Fontsize: 74`, thick `Outline: 5`, `Shadow: 2`, high-contrast primary (`&H00FFFFFF`) and highlight (`&H0000E5FF` or `&H0000FFFF` in BGR hex).

## 2. 2–4 Word Chunking & Per-Word Scale-Pop (`\t`)

- Map all word timestamps from **source-clip time** -> **post-jump-cut output time** via `TimelineMapper` before building events.
- Group words into **2–4 word chunks** (break early on sentence-ending punctuation `.?!`, long pauses `> 0.35s`, or character width > ~24 chars).
- **Do NOT use basic `\k` karaoke tags.** Instead, emit per-word `Dialogue` lines spanning each word's active interval `[word.start, word.end]` where the active word uses inline override tags for color highlight + scale-pop:
  ```ass
  {\c&H0000FFFF&\fscx100\fscy100\t(0,80,\fscx115\fscy115)\t(80,150,\fscx100\fscy100)}WORD{\r}
  ```
  and the surrounding words in the 2–4 word chunk render in the base style (`\c&H00FFFFFF&`).
- Ensure adjacent word `Dialogue` intervals within a chunk have zero gaps (clamp `word_i.end == word_{i+1}.start` when gap `< 0.12s`) so the phrase stays visually steady without flicker.

## 3. 2.5-Second Hook Title Banner

- Emit a `HookBanner` style in `[V4+ Styles]`:
  - `Alignment: 8` (top-center), `MarginV: 220`, `MarginL: 70`, `MarginR: 70`
  - `Fontsize: 64`, bold font, `BorderStyle: 3` (opaque box) or heavy `Outline: 6` + `BackColour: &H80000000` for instant legibility over video.
- Display from `0:00:00.00` to `0:00:02.50` in output time with a crisp entry pop:
  ```ass
  Dialogue: 1,0:00:00.00,0:00:02.50,HookBanner,,0,0,0,,{\fad(0,200)\t(0,100,\fscx108\fscy108)\t(100,180,\fscx100\fscy100)}<HOOK TEXT>
  ```
- Keep `<HOOK TEXT>` concise (max ~6–8 words, uppercase or title-cased) and sanitized for ASS special characters (`{`, `}`, `\N`).
