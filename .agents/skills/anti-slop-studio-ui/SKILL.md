---
name: anti-slop-studio-ui
description: >-
  Enforce the Pro NLE Anti-AI-Slop design system (OpusClip x Descript x Linear Carbon Craft)
  for ClipForge Studio UI: pure neutral obsidian tokens, 100vh 3-pane NLE layout, flow-prose
  word-level transcript editor, visual BrandKit/reframe cards, interactive mini timeline,
  custom 9:16 darkroom stage with live caption preview, additive dirty/silence backend contract,
  and strict anti-slop delivery gates.
---

# Anti-Slop Studio UI Specification (OpusClip x Descript x Linear Carbon Craft)

This skill is the binding design and integration contract for `src/web/static/*` and the additive API contract in `src/web/jobs.py` / `src/web/server.py`.

---

## 1. Banned Visual Cliches (Zero Tolerance)

Every item below is strictly forbidden in `src/web/static/index.html`, `src/web/static/styles.css`, and `src/web/static/app.js`:

- **NO purple, indigo, violet, or fuchsia anywhere**:
  - Zero `from-indigo-*`, `from-purple-*`, `via-violet-*`, `to-fuchsia-*`, `indigo`, `violet`, `purple`, or `fuchsia` classes/names.
  - Zero hexes `#6366f1`, `#818cf8`, `#8b5cf6`, `#a5b4fc`, `#d946ef`, or purple/indigo glowing neon rings (`shadow-indigo-*`, `box-shadow: 0 0 ...`).
- **NO blue-navy dark backgrounds or Tailwind slate tints**:
  - Zero `#0b0f19`, `#0B0E14`, `#131822`, `#181F2C`, `#0f172a`, `#1e293b`, or `slate-*` grays. Pure neutral zinc/carbon obsidian grays keep video color grading accurate.
- **NO Tailwind CDN script (`cdn.tailwindcss.com`)**:
  - Author all layout and component styles deterministically in `src/web/static/styles.css` using CSS custom properties so the app loads offline/deterministically and never pulls utility bloat.
- **NO glassmorphism or glowing box-shadows**:
  - Zero `backdrop-filter: blur(...)` / `backdrop-blur-*` anywhere. Keep surfaces crisp, flat, and separated by `1px` hairlines.
- **NO "boxitis" (cards inside cards inside cards)**:
  - Do not wrap panels inside nested `rounded-2xl` bordered cards with thick margins. Use edge-to-edge panes separated by `1px solid var(--border-hairline)`.
- **NO bordered pill chips around individual transcript words**:
  - Transcript words MUST flow as clean document prose (`18px`, `line-height: 1.9`), never individual boxes with borders/backgrounds or chunky `START`/`END` pill badges inside words.
- **NO truncated button labels**:
  - Zero `Split 2-S...`, `Screensh...`, or `text-overflow: ellipsis` clipping on interactive buttons or layout mode cards.
- **NO rainbow button salad**:
  - Never display multiple competing primary button colors (e.g., indigo + emerald + violet buttons). One primary CTA style only.
- **NO native browser `<video controls>` overlapping the 9:16 stage**:
  - `<video id="clipVideo">` MUST NOT have a `controls` attribute. Playback is driven by the custom Pro Transport Bar strictly below the 9:16 frame.

---

## 2. Color & Surface Ladder (Pure Neutral Obsidian / Linear Carbon)

Declare and consume these exact CSS variables in `:root` inside `src/web/static/styles.css`:

```css
:root {
  --bg-stage: #060607;          /* Right 9:16 video darkroom */
  --bg-canvas: #09090b;         /* Main center workspace */
  --bg-panel: #111113;          /* Top bar, left rail, elevated surfaces */
  --bg-elevated: #18181b;       /* Inputs, hover states, active row, secondary buttons */

  --border-hairline: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.16);

  --text-primary: #fafafa;
  --text-secondary: #a1a1aa;
  --text-muted: #63636e;

  --cta-primary-bg: #fafafa;
  --cta-primary-hover: #e4e4e7;
  --cta-primary-text: #09090b;

  --accent-amber: #f59e0b;      /* STRICTLY playhead, active spoken word, dirty/modified */
  --status-rendered: #22c55e;   /* STRICTLY 6px rendered status dots & quiet "Up to date" dot */
  --status-danger: #ef4444;     /* STRICTLY destructive / failed / error states */
}
```

### Strict Accent & Button Discipline
- **Primary CTA ONLY**: solid `#fafafa` background with `#09090b` text (hover `#e4e4e7`). Used for the primary action (`Export Selected (N)`, `Render Clip` / `Re-render Clip`, modal submit).
- **Secondary actions**: `#18181b` background + `1px solid var(--border-hairline)`, `#fafafa` or `#a1a1aa` text, hover `--border-strong`.
- **`#f59e0b` (Studio Amber)**: strictly reserved for:
  1. Active video playhead needle & transport scrub progress fill.
  2. Active spoken word highlight (and subtle emphasis underline in transcript).
  3. Dirty / `needs_rerender` modified indicator (`6px` dot + `Modified · Re-render needed`).
- **`#22c55e` (Emerald)**: strictly reserved for `6px` rendered status dots (and quiet inline status indicator). Never used on buttons or glowing borders.
- **`#ef4444` (Red)**: strictly reserved for failed/error/destructive states.
- **Active Clip Row Left Accent**: use a crisp `2px solid #fafafa` left border on `#18181b` row fill (not amber, not purple).

---

## 3. Typography & Tabular Numerics

Load Google Fonts cleanly in `<head>` (with system fallbacks so offline rendering remains instant):
- **UI Sans**: `Plus Jakarta Sans` (weights `400`, `500`, `600`, `700`).
  - Apply tight negative tracking on headings (`letter-spacing: -0.02em` to `-0.025em`).
- **Studio Mono**: `JetBrains Mono` (weights `400`, `500`, `600`).
  - Apply `font-family: var(--font-mono); font-variant-numeric: tabular-nums;` to **ALL** timestamps, timecodes, Virality Scores, 4-metric sub-scores, clip durations, word bounds, file sizes, and codec/resolution specs (`1080×1920 · libx264 · 8.4 MB`).

---

## 4. Edge-to-Edge `100vh` Pro NLE Layout

At desktop viewports (`1440×900` and `1280×800`), the workspace locks to `height: 100vh; overflow: hidden;` with **zero outer page scrollbar**. Individual panes scroll internally using thin `4px` neutral scrollbars.

### A. Slim `48px` Top Utility Bar
- `height: 48px; flex-shrink: 0; background: var(--bg-panel); border-bottom: 1px solid var(--border-hairline);`
- **Left group**:
  - Minimal monochrome `ClipForge` mark (clean geometric play/crop SVG in `#fafafa` — zero gradient badge) + `ClipForge` wordmark (no loud `"9:16 AI Director"` badge).
  - Project Switcher dropdown (`<select id="jobSelect">`, styled cleanly on `#18181b` + hairline border).
  - `+ New Video` trigger button (secondary style) — opens the centered **Intake Modal** (`YouTube URL`, local dropzone, `Custom Prompt`, `#fafafa` `Analyze` CTA).
- **Right group**:
  - `Brand Kits` button (opens Brand Kit Studio modal).
  - `?` Keyboard Shortcuts button (opens Keyboard Shortcuts modal).
  - Primary `#fafafa` **`Export Selected (N)`** button (disabled cleanly when `N === 0`; triggers `POST /api/jobs/{job_id}/render`).

### B. Empty Hero View & Slim Collapsible SSE Progress Strip
- **No Project Loaded / Empty State**: render the Intake form (`YouTube URL`, drag-and-drop file picker, `Custom Prompt`, `#fafafa` `Analyze` button) as a clean centered single-card hero directly on `--bg-canvas` (`#09090b`), avoiding a permanently stacked multi-row intake header above the editor.
- **Slim Collapsible SSE Progress Strip**:
  - Docked directly under the `48px` top bar (`height: 36px`), visible **ONLY** while a job's status is `queued`, `running`, or `failed` (or before first clips are ready).
  - Shows compact 4-step pipeline indicator (`Ingest` -> `Groq Whisper` -> `Virality AI` -> `Ready`), live status message, tabular `%` readout, `2px` progress fill (`#fafafa` active, `#ef4444` on fail), and error detail if failed.
  - Collapses completely (`display: none`) once `status === 'ready'` and clips exist so the 3-pane NLE owns `calc(100vh - 48px)`.

### C. 3-Pane Split Workspace (`height: calc(100vh - 48px)`)

#### 1. Left Rail (`276px` at `>=1360px`, `252px` at `1024px–1359px`)
- Surface: `--bg-panel` (`#111113`), `border-right: 1px solid var(--border-hairline)`.
- Top rail bar (`40px`): `Clips` heading + tabular count + compact `All` / `None` selection actions.
- Clip rows separated strictly by `1px solid var(--border-hairline)` (no detached floating card boxes):
  - Batch render checkbox (`e.stopPropagation()`).
  - `#1` rank in `--text-muted` mono + monospace score pill (e.g., `92` in `tabular-nums`, `#18181b` surface + hairline border).
  - 2-line clamped clip title (`-webkit-line-clamp: 2`).
  - Tabular duration (`00:03.2` or `3.2s`) + **`6px` status dot**:
    - `#22c55e`: Rendered & up-to-date (`render_status === 'rendered' && !needs_rerender`)
    - `#f59e0b`: Modified / Needs Re-render (`needs_rerender || dirty`) or `queued`
    - `#ef4444`: Failed (`render_status === 'failed'`)
    - `#52525b`: Draft (`render_status === 'idle'`)
    - Thin `2px` bottom progress line on row while `render_status === 'rendering'`.
  - **Active Selected Row Expansion**: highlights with `#18181b` bg + `2px solid #fafafa` left bar, and expands inline **ONLY on the active row** to show:
    - Sleek 4-metric bar strip (`Hook` / `Flow` / `Emotion` / `Shareability`) with crisp `#fafafa` / `#a1a1aa` `2px` progress tracks and tabular numeric readouts.
    - 1-line AI rationale (`clip.breakdown?.rationale`).

#### 2. Center Workspace (`flex: 1; min-width: 0; background: var(--bg-canvas);`)
Structured vertically as `Header -> Underline Sub-Tabs -> Scrollable Tab Body -> Anchored 56px Mini Timeline Strip`:

- **Compact Clip Header**:
  - Inline-editable clip title (`<input id="clipTitleInput">`, transparent/borderless until hover/focus, tight negative tracking, persists via `PATCH`).
  - Score breakdown pill (`91 · Hook 24 · Flow 22 · Emo 23 · Share 22` in `JetBrains Mono`).
  - Tabular trim window (`00:00.0 – 00:03.2 · 5 words`).
  - Honest render state indicator:
    - `render_status === 'rendered' && !needs_rerender`: `6px #22c55e dot` + `Up to date`
    - `needs_rerender || dirty`: `6px #f59e0b dot` + `Modified · Re-render needed`
    - `render_status === 'rendering'` / `'queued'` / `'failed'` / `'idle'`: truthful concise state label (`Rendering 25%`, `Queued`, `Render failed`, `Draft`)
  - Inline save state (`Synced` / `Saving...` / `Error`).

- **Clean Underline Sub-Tabs** (`border-bottom: 1px solid var(--border-hairline)`):
  - `Transcript` | `Style & Layout` | `Publish & SEO`
  - Active tab uses `#fafafa` text + `2px solid #fafafa` bottom underline.

- **Tab 1 — `Transcript` (Descript / OpusClip Pro Feel)**:
  - Compact pinned toolbar:
    - Click-mode segmented switcher: `Seek` | `Set Start` | `Set End` | `Highlight Word`.
      - `Seek`: clicking any word seeks the stage playhead directly to that word's post-jump-cut output time (or source time in Live Preview).
      - `Set Start`: clicking any word updates `start_word_idx` via `PATCH`.
      - `Set End`: clicking any word updates `end_word_idx` via `PATCH`.
      - `Highlight Word`: clicking any word toggles its normalized token in `clip.emphasis_words` via `PATCH { emphasis_words }`.
    - `Focus around clip` / `Show all (N words)` toggle when transcript exceeds 260 words.
    - Subtle hint: `Double-click word to fix typo · [ / ] trim`.
  - Document prose container:
    - `font-size: 18px; line-height: 1.9; max-width: 68ch;` on flat `--bg-canvas`.
    - **ZERO boxes, borders, or pill chips around individual words.** Words flow inline with normal word spacing.
    - Words outside `[start_word_idx, end_word_idx]` dim cleanly to `opacity: 0.35`.
    - Clean subtle hairline `[` and `]` trim bracket handles mark `start_word_idx` and `end_word_idx` boundaries in `JetBrains Mono`.
    - Active spoken word (at current playhead source timestamp) highlights crisply in `#f59e0b` (studio amber).
    - Emphasized words (`emphasis_words`) display a subtle `#f59e0b` underline (`text-decoration: underline; text-decoration-color: #f59e0b; text-decoration-thickness: 2px; text-underline-offset: 4px`) — never a yellow box.
    - Double-clicking any word opens a clean inline `<input>` directly in the prose line; `Enter` or `blur` commits `PATCH { word_index, word_text }`, `Escape` cancels.

- **Tab 2 — `Style & Layout`**:
  - **2x2 Visual Caption Style Cards** (replacing plain `<select>`):
    - Displays `Hormozi`, `Pillbox`, `Minimal`, `Neon`, plus all saved custom Brand Kits from `/api/brand-kits` (plus a `+ New Kit` action button).
    - Each card renders a miniature `#060607` live preview swatch dynamically styled from the kit's real properties (`font_name`, `primary_color`, `highlight_color`, `border_style`, `uppercase`, `outline_color`, `back_color` converted from ASS `&HAABBGGRR` to CSS colors) showing sample words (`THIS` `CHANGES` `NOW`).
    - Active card shows `1px solid #fafafa` border + subtle active badge; clicking calls `PATCH { preset: kit.name }`.
  - **4 Visual Reframe Layout Cards** (`Auto`, `Single`, `2-Up Split`, `Screen + Cam`):
    - Mapped to exact backend `layout_mode` values: `"auto"`, `"single"`, `"split"`, `"screenshare"`.
    - Each card renders a crisp miniature 9:16 SVG wireframe schematic showing the framing geometry + full readable label with **ZERO text truncation** (wrap 2x2 if container narrows below 520px, 4-up when wider).
  - **2.5s Hook Banner Input**: updates stage live preview immediately on `input`, persists `PATCH { hook_banner }` on `change`.
  - **Crisp Switch Rows** (flat `--bg-panel` rows separated by `1px solid var(--border-hairline)`):
    - `Jump-Cuts` (`jump_cuts_enabled`)
    - `Pexels B-Roll` (`broll_enabled`)
    - `Burn Captions` (`captions_enabled`)
  - **B-Roll Cue List**: clean tabular timestamp + query rows (`00:00.5 – 00:02.0 · futuristic ai`), clickable to seek playhead to `cue.start`.

- **Tab 3 — `Publish & SEO`**:
  - Shorts Title (`title`), Description (`description`), Hashtags (`hashtags`) inputs persisted via `PATCH`.
  - 1-click **`Copy Caption + Tags`** secondary button (copies formatted title, blank line, description, and hashtags with clipboard confirmation toast).
  - Inline **YouTube Schedule Panel**:
    - Privacy status (`private`, `unlisted`, `public`).
    - `publishAt` `datetime-local` input (auto-sets privacy to `private` when populated, matching `POST /api/jobs/{job_id}/clips/{clip_id}/upload` validation).
    - Primary `#fafafa` `Upload / Schedule to YouTube` button (enabled when clip has a rendered MP4; displays clean inline warning if unrendered or `needs_rerender`, plus upload result link/error).

- **Anchored Bottom Mini Timeline Strip (`56px` tall across Center Workspace)**:
  - `height: 56px; flex-shrink: 0; border-top: 1px solid var(--border-hairline); background: var(--bg-panel);`
  - Interactive track representing the clip's source window (`[trackStart, trackEnd]` encompassing initial/context clip bounds and current `[clip.start, clip.end]`):
    - **Dimmed trimmed-off tails** for intervals outside `[clip.start, clip.end]`.
    - **Silence jump-cut gap ticks/segments** derived from `clip.silence_gaps` (shaded cut spans when `jump_cuts_enabled` is true; subtle tick marks when disabled).
    - **B-roll cue markers** derived from `clip.broll_cues` along the top edge with hover tooltip (`cue.query`).
    - **`#f59e0b` amber playhead needle** (`2px` vertical line + top cap) updated smoothly via `requestAnimationFrame`.
    - Click or pointer-drag scrubs playhead position immediately (mapping source time <-> output time via `keep_intervals` when playing rendered MP4).

#### 3. Right Darkroom Stage (`390px` at `>=1360px`, `352px` at `1024px–1359px`)
- Surface: `--bg-stage` (`#060607`), `border-left: 1px solid var(--border-hairline)`, `display: flex; flex-direction: column;`.
- **Top Micro-Bar** (`40px`):
  - Mono spec readout (`1080×1920 · libx264 · 8.4 MB` when rendered, or `1080×1920 · 9:16 · Draft` when unrendered).
  - Subtle `Safe Zone` toggle (`S`).
  - `Live Preview` / `Rendered` segmented switch (auto-selects `Live Preview` when unrendered OR when `needs_rerender` / `dirty` is true so caption, word-edit, preset, and hook-banner edits preview instantaneously; switches cleanly to `Rendered` when clean rendered MP4 is ready or manually toggled).
- **9:16 Video Frame (`#phoneStage`)**:
  - Container uses `flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; padding: 10px 16px;`.
  - `#phoneStage` MUST size dynamically so `1280×800` NEVER clips the transport bar or action buttons:
    `height: 100%; max-height: 100%; width: auto; max-width: 100%; aspect-ratio: 9 / 16;` (with fallback `max-width: min(100%, calc((100vh - 224px) * 9 / 16))`).
  - `<video id="clipVideo" playsinline preload="metadata">` — **NO `controls` attribute**.
  - **Live HTML Caption & Hook-Banner Preview Layer**:
    - Synced in real time to playback (`<video>.currentTime` when `<video>` is loaded, or a `requestAnimationFrame` virtual stage clock when unrendered so users can play/scrub Live Preview even before FFmpeg runs!).
    - Mirrors `ass-word-pop` rules:
      - `HookBanner` centered at `top: 11.46%` (`MarginV=220 / 1920`) visible during `[0.0s, hook_duration_sec]` (`2.5s`) when `hook_banner_enabled` and `hook_banner` is non-empty.
      - `WordPop` captions centered at `bottom: 21.875%` (`MarginV=420 / 1920`) visible when `captions_enabled !== false`, chunked into **2–4 word groups** (breaking on `.?!`, pause `> 0.35s`, or `> 18` chars), highlighting the active spoken word with the active BrandKit's `highlight_color` and subtle scale pop (`scale(1.12)`), plus optional `watermark_text`.
  - **Crisp Hairline Translucent Safe-Zone Overlay**:
    - Subtle `1px dashed rgba(255, 255, 255, 0.22)` guides for Top UI (`9.5%`), Hook Banner (`top: 11.46%`), Caption Safe Floor (`bottom: 21.875%`), and minimal monochrome right-rail icons (Like/Comment/Share/Remix). Zero bright neon green or rose blocks.
- **Custom Pro Transport Bar** (strictly below `#phoneStage`):
  - Interactive scrub bar (`2px` track, `#f59e0b` progress fill).
  - Controls: Play/Pause (`Space`), `-5s`, `+5s`, speed toggle (`1x` / `1.5x`), mute toggle, and `JetBrains Mono` timecode (`00:01.4 / 00:04.2`).
- **Clean Action Row**:
  - ONE crisp `#fafafa` primary button: `Render Clip` (or `Re-render Clip` when rendered/dirty; shows `Rendering...` + `%` while queued/rendering).
  - Two quiet secondary buttons (`#18181b` + hairline): `Download` (MP4 download link) and `Schedule` (activates `Publish & SEO` tab and focuses schedule controls).
- **Keyboard Shortcuts** (ignored whenever `INPUT`, `TEXTAREA`, `SELECT`, or `contentEditable` has focus):
  - `Space`: Play / Pause
  - `J` / `L`: Seek `-2s` / `+2s`
  - `K`: Pause
  - `S`: Toggle Safe-Zone Overlay
  - `[` / `]`: Set trim `start_word_idx` / `end_word_idx` to the active word at playhead time
  - `?`: Toggle Keyboard Shortcuts modal
  - `Escape`: Close open modals

---

## 5. Additive Backend Contract (`src/web/jobs.py` & `src/web/server.py`)

Keep **100% backward compatibility** with all existing Phase 1–5 API routes and tests (`tests/test_api.py`). Add the following fields strictly additively on serialized clips in `JobRecord.clip_to_dict()` (used by `GET /api/jobs/{job_id}`, `PATCH /api/jobs/{job_id}/clips/{clip_id}`, `POST /api/jobs/{job_id}/render`, and SSE events):

### A. Dirty / Re-render Tracking (`needs_rerender` and `dirty`)
- Add `needs_rerender: bool = False` to `ClipUIState` in `src/web/jobs.py`.
- Serialize **both** `"needs_rerender": state.needs_rerender` and `"dirty": state.needs_rerender` in `JobRecord.clip_to_dict()`.
- Hydrate cleanly in `JobRecord.from_disk_dict()` via `bool(raw_clip.get("needs_rerender", raw_clip.get("dirty", False)))` so dirty state persists across restarts.
- **Transition rules**:
  1. Initial / unrendered clip (`render_status == "idle"` and `render_result is None`): `needs_rerender = False` (`dirty = False`).
  2. On `PATCH /api/jobs/{job_id}/clips/{clip_id}`:
     - Render-affecting fields: `start_word_idx`, `end_word_idx`, `word_index`/`word_text`, `word_edits`, `emphasis_words`, `hook_banner`, `preset`, `layout_mode`, `jump_cuts_enabled`, `broll_enabled`, `captions_enabled`.
     - If the clip has already been rendered (`state.render_status == "rendered"` or `state.render_result is not None`) and any render-affecting field is modified, set `needs_rerender = True`.
     - When `word_edits` alters transcript word `idx`, also mark any *other* already-rendered clip in the same job whose `[start_word_idx, end_word_idx]` covers `idx` with `needs_rerender = True`.
     - Metadata-only patches (`selected`, `title`, `description`, `hashtags`) MUST NOT trigger `needs_rerender = True`.
  3. On render completion in `_run_render_batch` (`render_status = "rendered"`): clear `needs_rerender = False`. (Do not clear on `queued`, `rendering`, or `failed` so an existing stale MP4 stays flagged if re-render fails.)

### B. `keep_intervals` and Derived `silence_gaps`
- On every serialized clip in `JobRecord.clip_to_dict()`:
  - Resolve `effective_keeps: list[KeepInterval]`:
    1. If `clip.end <= clip.start`: `[]`.
    2. Else if `clip.keep_intervals` is non-empty: clamp and sort `clip.keep_intervals` to `[clip.start, clip.end]`.
    3. Else if `words` is non-empty: compute via `src.jumpcut.detect_keep_intervals(words, clip_start=clip.start, clip_end=clip.end, min_silence_sec=..., breath_buffer_sec=...)` (matching configured `highlight.jump_cut_min_silence_sec` / `highlight.jump_cut_padding_sec`, defaulting to `0.50` / `0.12`).
    4. Else: `[KeepInterval(start=clip.start, end=clip.end)]`.
  - Derive `silence_gaps: list[dict[str, float]]` as the exact complement of `effective_keeps` inside `[clip.start, clip.end]` for every gap `> 0.001` seconds:
    - Leading gap `[clip.start, effective_keeps[0].start]`
    - Inter-segment gaps `[prev.end, curr.start]`
    - Trailing gap `[effective_keeps[-1].end, clip.end]`
  - Emit on each serialized clip dict:
    - `"keep_intervals": [{"start": round(k.start, 6), "end": round(k.end, 6)} for k in effective_keeps]`
    - `"silence_gaps": [{"start": round(g["start"], 6), "end": round(g["end"], 6)} for g in silence_gaps]`
  - Keep `patch_clip()` clearing `keep_intervals = []` on `start_word_idx` / `end_word_idx` trim edits so `clip_to_dict()` immediately recomputes updated `keep_intervals` and `silence_gaps` for the new trim window.

---

## 6. Anti-Slop Delivery Gate (Verification Checklist)

Both `@frontend-craft-worker` and `@verifier` MUST verify every gate below passes:

1. **Banned Slop Static Scan** (`src/web/static/index.html`, `styles.css`, `app.js`):
   - Zero occurrences of `cdn.tailwindcss.com`, `from-indigo-`, `from-purple-`, `via-violet-`, `backdrop-blur`, `backdrop-filter`, `#0b0f19`, `#0B0E14`, `#131822`, `#181F2C`, `#6366f1`, `#818cf8`, `#8b5cf6`, or `<video[^>]*\scontrols`.
2. **Viewport & Layout Geometry Gate** (automated headless Playwright or DOM check at `1440×900` AND `1280×800`):
   - Zero outer page vertical scroll (`document.documentElement.scrollHeight <= window.innerHeight`) and zero horizontal overflow (`scrollWidth <= clientWidth`).
   - Top bar height is `48px`; Left Rail (`~252-276px`), Center Workspace, and Right Darkroom (`~352-390px`) sit side-by-side with `1px` hairline dividers.
   - Zero truncated buttons or layout mode labels (`scrollWidth <= clientWidth` on all `.layout-card` / `.action-btn` elements).
   - Video frame `#phoneStage`, Custom Transport Bar, and `Render Clip / Download / Schedule` footer remain 100% inside the viewport at `1280×800`.
3. **Interactive Functional Gate**:
   - Transcript prose has zero word-chip borders (`borderWidth === '0px'`), non-range words at `0.35` opacity, subtle `[` `]` handles, working `Seek` / `Set Start` / `Set End` / `Highlight Word` modes, and inline double-click word typo edit persisting via `PATCH`.
   - `Style & Layout` renders visual BrandKit swatches (no plain `<select>` dropdown for preset selection) and 4 SVG wireframe layout cards (`Auto`, `Single`, `2-Up Split`, `Screen + Cam`).
   - Live HTML Caption + 2.5s Hook Banner preview animates in sync with stage playback and automatically activates when a rendered clip becomes `needs_rerender` / `dirty`.
   - Bottom `56px` Mini Timeline Strip displays dimmed tails, `silence_gaps`, `broll_cues`, and scrubbing `#f59e0b` playhead.
   - Keyboard shortcuts (`Space`, `J`, `K`, `L`, `S`, `[`, `]`, `?`, `Escape`) function when outside text inputs and are suppressed inside text inputs.
4. **Backend & CI Gate**:
   - `.venv/Scripts/pytest.exe` passes 100% (including all existing `tests/test_api.py` tests plus new assertions for `needs_rerender`, `dirty`, `keep_intervals`, and `silence_gaps`).
   - `.venv/Scripts/ruff.exe check` exits `0`.
