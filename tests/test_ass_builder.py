"""Tests for ASS word-pop caption & hook banner builder, presets, and font resolution."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from src.ass_builder import (
    WordChunk,
    build_ass_document,
    chunk_words,
    ensure_fonts,
    format_ass_timestamp,
    list_brand_presets,
    load_brand_preset,
    resolve_font_config,
    sanitize_ass_text,
    write_ass_file,
)
from src.contracts import BrandKit, ClipCandidate, WordToken
from src.ffmpeg_utils import escape_ffmpeg_filter_path, resolve_ffmpeg_binary


def _parse_style_fields(ass_text: str, style_name: str) -> dict[str, str]:
    format_cols: list[str] = []
    for line in ass_text.splitlines():
        if line.startswith("Format:") and "Fontname" in line:
            format_cols = [part.strip() for part in line.removeprefix("Format:").split(",")]
        elif line.startswith(f"Style: {style_name},"):
            values = [part.strip() for part in line.removeprefix("Style:").split(",")]
            assert len(values) == len(format_cols)
            return dict(zip(format_cols, values, strict=True))
    raise AssertionError(f"Style {style_name!r} not found in ASS document")


def test_presets_load_as_valid_frozen_brand_kits() -> None:
    names = list_brand_presets()
    assert {"spotlight", "minimal", "neon", "pillbox"}.issubset(set(names))

    spotlight = load_brand_preset("spotlight")
    pillbox = load_brand_preset("pillbox")
    minimal = load_brand_preset("minimal")
    neon = load_brand_preset("neon")

    for kit in (spotlight, pillbox, minimal, neon):
        assert isinstance(kit, BrandKit)
        assert kit.margin_v == 420
        with pytest.raises(ValidationError):
            kit.name = "mutated"  # type: ignore[misc]

    assert spotlight.font_name in {"Montserrat-Black", "Montserrat-ExtraBold"}
    assert spotlight.highlight_color == "&H0000FFFF"
    assert spotlight.border_style == 1
    assert spotlight.outline_width == 6
    assert spotlight.shadow == 3

    assert pillbox.border_style == 3
    assert pillbox.outline_width == 12
    assert pillbox.outline_color == "&H00000000"
    assert pillbox.back_color == "&H00000000"

    assert minimal.border_style == 1
    assert minimal.outline_width == 3
    assert minimal.shadow == 1
    assert minimal.uppercase is False
    assert minimal.primary_color == "&H00FFFFFF"
    assert minimal.highlight_color != minimal.primary_color

    assert neon.font_name in {"Anton-Regular", "Montserrat-Black"}
    assert neon.border_style == 1
    assert neon.outline_width == 5
    assert neon.shadow == 4
    assert neon.highlight_color in {"&H00FFFF00", "&H00FF00FF"}

    direct_path = Path("presets") / "spotlight.json"
    assert load_brand_preset(direct_path) == spotlight

    with pytest.raises(FileNotFoundError):
        load_brand_preset("does_not_exist_preset")


def test_timestamp_formatting_and_sanitization() -> None:
    assert format_ass_timestamp(0.0) == "0:00:00.00"
    assert format_ass_timestamp(2.5) == "0:00:02.50"
    assert format_ass_timestamp(59.996) == "0:01:00.00"
    assert format_ass_timestamp(3661.25) == "1:01:01.25"
    assert format_ass_timestamp(-0.1) == "0:00:00.00"

    with pytest.raises(ValueError):
        format_ass_timestamp(float("nan"))

    sanitized = sanitize_ass_text("Wait {for}\\N the \\end\nnow!", uppercase=True)
    assert sanitized == "WAIT FOR THE END NOW!"
    assert "{" not in sanitized
    assert "}" not in sanitized
    assert "\\" not in sanitized
    assert "\\N" not in sanitized


def test_chunk_words_constraints_breaks_and_micro_gaps() -> None:
    # 5 short words in a continuous stream rebalance from [4, 1] -> [3, 2]
    five_words = [
        WordToken(word="one", start=0.00, end=0.18),
        WordToken(word="two", start=0.22, end=0.38),
        WordToken(word="three", start=0.42, end=0.58),
        WordToken(word="four", start=0.62, end=0.78),
        WordToken(word="five", start=0.82, end=1.00),
    ]
    chunks = chunk_words(five_words, uppercase=True)
    assert [len(c.words) for c in chunks] == [3, 2]
    assert all(2 <= len(c.words) <= 4 for c in chunks)
    assert all(len(c.text) <= 18 for c in chunks)
    # Micro-gaps (< 0.12s) closed seamlessly
    assert chunks[0].words[0].end == pytest.approx(chunks[0].words[1].start)
    assert chunks[0].words[1].end == pytest.approx(chunks[0].words[2].start)
    assert chunks[1].words[0].end == pytest.approx(chunks[1].words[1].start)

    # Punctuation (.?!), pause (> 0.35s), >18 char line limit, and solo >18 char word
    tricky = [
        WordToken(word="Stop!", start=0.00, end=0.30),
        WordToken(word="Watch", start=0.35, end=0.60),
        WordToken(word="this", start=0.75, end=1.00),  # 0.15s gap >= 0.12s (not closed)
        WordToken(word="trick", start=1.50, end=1.80),  # 0.50s pause > 0.35s -> new chunk
        WordToken(word="Supercalifragilistic", start=1.85, end=2.40),  # > 18 chars solo
        WordToken(word="today", start=2.45, end=2.80),
    ]
    tricky_chunks = chunk_words(tricky, uppercase=False)
    assert isinstance(tricky_chunks[0], WordChunk)
    assert [c.text for c in tricky_chunks] == [
        "Stop!",
        "Watch this",
        "trick",
        "Supercalifragilistic",
        "today",
    ]
    # Gap of 0.15s (>= 0.12s) must remain unclosed
    assert tricky_chunks[1].words[0].end == pytest.approx(0.60)
    assert tricky_chunks[1].words[1].start == pytest.approx(0.75)


def test_build_ass_document_styles_scale_pop_emphasis_and_hook_banner() -> None:
    spotlight = load_brand_preset("spotlight")
    words = [
        WordToken(word="This", start=0.00, end=0.25),
        WordToken(word="one", start=0.28, end=0.50),
        WordToken(word="million!", start=0.52, end=0.95),
    ]
    ass_text = build_ass_document(
        words,
        brand_kit=spotlight,
        emphasis_words=["MILLION"],
        hook_text="Wait {for} \\N the twist!",
    )

    assert "ScriptType: v4.00+" in ass_text
    assert "PlayResX: 1080" in ass_text
    assert "PlayResY: 1920" in ass_text
    assert "WrapStyle: 2" in ass_text
    assert "ScaledBorderAndShadow: yes" in ass_text
    assert "\\k" not in ass_text

    wordpop_style = _parse_style_fields(ass_text, "WordPop")
    assert wordpop_style["Alignment"] == "2"
    assert wordpop_style["MarginV"] == "420"
    assert wordpop_style["MarginL"] == "60"
    assert wordpop_style["MarginR"] == "60"
    assert wordpop_style["BorderStyle"] == "1"
    assert wordpop_style["Outline"] == "6"
    assert wordpop_style["Shadow"] == "3"

    hook_style = _parse_style_fields(ass_text, "HookBanner")
    assert hook_style["Alignment"] == "8"
    assert hook_style["MarginV"] == "220"
    assert hook_style["MarginL"] == "70"
    assert hook_style["MarginR"] == "70"
    assert hook_style["Fontsize"] == "64"
    assert hook_style["BorderStyle"] == "3"
    assert hook_style["BackColour"] == "&H80000000"
    assert hook_style["Outline"] == "6"

    expected_hook = (
        "Dialogue: 1,0:00:00.00,0:00:02.50,HookBanner,,0,0,0,,"
        r"{\fad(0,200)\t(0,100,\fscx108\fscy108)\t(100,180,\fscx100\fscy100)}"
        "WAIT FOR THE TWIST!"
    )
    assert expected_hook in ass_text

    word_dialogues = [line for line in ass_text.splitlines() if ",WordPop," in line]
    assert len(word_dialogues) == 3

    # Line 0: "THIS" active (scale-pop + highlight), "ONE" primary, "MILLION!" emphasis highlight
    assert (
        r"{\c&H0000FFFF&\fscx100\fscy100\t(0,80,\fscx115\fscy115)\t(80,150,\fscx100\fscy100)}"
        r"THIS{\r}"
    ) in word_dialogues[0]
    assert r"{\c&H00FFFFFF&}ONE" in word_dialogues[0]
    assert r"{\c&H0000FFFF&}MILLION!{\r}" in word_dialogues[0]

    # Line 2: "MILLION!" active
    assert (
        r"{\c&H0000FFFF&\fscx100\fscy100\t(0,80,\fscx115\fscy115)\t(80,150,\fscx100\fscy100)}"
        r"MILLION!{\r}"
    ) in word_dialogues[2]


def test_hook_banner_clamping_and_timeline_mapper_duck_typing() -> None:
    class _MapTimeStub:
        output_duration = 1.35

        def map_time(self, source_time: float) -> float | None:
            if 10.0 <= source_time <= 10.6:
                return source_time - 10.0
            if 11.4 <= source_time <= 12.15:
                return (source_time - 11.4) + 0.6
            return None

    class _MapIntervalStub:
        output_duration = 1.25

        def map_interval(self, start: float, end: float) -> tuple[float, float] | None:
            if end <= 10.6:
                return (start - 10.0, end - 10.0)
            if start >= 11.4:
                return ((start - 11.4) + 0.6, (end - 11.4) + 0.6)
            return None

    class _MapWordsStub:
        output_duration = 0.9

        def map_words(self, tokens: list[WordToken]) -> list[WordToken]:
            return [
                t.model_copy(update={"start": t.start - 10.0, "end": t.end - 10.0})
                for t in tokens
                if t.start >= 10.0 and t.word != "uh"
            ]

    source_words = [
        WordToken(word="Hello", start=10.0, end=10.55),  # maps to 0.00..0.55
        WordToken(word="uh", start=10.8, end=11.1),  # inside cut
        WordToken(word="world", start=11.45, end=12.1),  # maps to 0.65..1.30 (0.10s gap closes)
    ]
    clip = ClipCandidate(
        clip_id="clip-1",
        start=10.0,
        end=12.15,
        hook_banner="Short Clip",
        words=source_words,
    )

    ass_via_map_time = build_ass_document(
        clip=clip,
        timeline_mapper=_MapTimeStub(),
    )
    assert "0:00:00.00,0:00:01.35,HookBanner" in ass_via_map_time
    assert "UH" not in ass_via_map_time
    word_lines = [line for line in ass_via_map_time.splitlines() if ",WordPop," in line]
    assert len(word_lines) == 2
    assert word_lines[0].startswith("Dialogue: 0,0:00:00.00,0:00:00.65,WordPop,")
    assert word_lines[1].startswith("Dialogue: 0,0:00:00.65,0:00:01.30,WordPop,")

    ass_via_map_interval = build_ass_document(
        clip=clip,
        timeline_mapper=_MapIntervalStub(),
    )
    assert "0:00:00.00,0:00:01.25,HookBanner" in ass_via_map_interval
    assert "UH" not in ass_via_map_interval

    ass_via_map_words = build_ass_document(
        source_words,
        clip=clip,
        timeline_mapper=_MapWordsStub(),
    )
    assert "0:00:00.00,0:00:00.90,HookBanner" in ass_via_map_words
    assert "UH" not in ass_via_map_words

    ass_clamped_arg = build_ass_document(
        [WordToken(word="Go", start=0.0, end=0.5)],
        hook_text="Quick Hook",
        clip_duration_sec=1.1,
    )
    assert "0:00:00.00,0:00:01.10,HookBanner" in ass_clamped_arg


def test_offline_font_fallback_and_ensure_fonts(tmp_path: Path) -> None:
    empty_fonts = tmp_path / "empty_fonts"
    empty_fonts.mkdir()

    # Simulate offline HTTP error -> ensure_fonts must not raise
    def _offline_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    with httpx.Client(transport=httpx.MockTransport(_offline_handler)) as offline_client:
        downloaded = ensure_fonts(empty_fonts, client=offline_client)
    assert downloaded == {}

    # Offline fallback resolves a usable system font (or deterministic fallback name)
    cfg = resolve_font_config("Montserrat-Black", font_dir=empty_fonts)
    assert cfg.requested_font == "Montserrat-Black"
    assert cfg.resolved_font in {
        "Arial Black",
        "Impact",
        "Segoe UI Black",
        "DejaVu Sans",
        "Noto Sans",
        "Arial",
    }
    assert cfg.used_fallback is True

    # Even with zero system font dirs, fallback stays non-empty and never crashes
    no_sys_cfg = resolve_font_config("Montserrat-Black", font_dir=empty_fonts, system_font_dirs=[])
    assert no_sys_cfg.resolved_font
    assert no_sys_cfg.used_fallback is True

    # Mock successful download + 2nd-call cache hit
    calls = 0

    def _ok_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=b"\x00\x01\x00\x00" + b"FONT" * 32)

    with httpx.Client(transport=httpx.MockTransport(_ok_handler)) as ok_client:
        first = ensure_fonts(empty_fonts, fonts=["Montserrat-Black.ttf"], client=ok_client)
        second = ensure_fonts(empty_fonts, fonts=["Montserrat-Black.ttf"], client=ok_client)

    assert calls == 1
    assert "Montserrat-Black.ttf" in first
    assert first == second

    local_cfg = resolve_font_config("Montserrat-Black", font_dir=empty_fonts)
    assert local_cfg.resolved_font == "Montserrat-Black"
    assert local_cfg.font_file == empty_fonts / "Montserrat-Black.ttf"
    assert local_cfg.used_fallback is False


def test_ffmpeg_libass_live_smoke_render(tmp_path: Path) -> None:
    ffmpeg_bin = resolve_ffmpeg_binary()
    pillbox = load_brand_preset("pillbox")
    words = [
        WordToken(word="Stop", start=0.05, end=0.35),
        WordToken(word="scrolling", start=0.38, end=0.70),
        WordToken(word="now!", start=0.74, end=1.10),
    ]
    ass_path = write_ass_file(
        tmp_path / "captions.ass",
        words,
        brand_kit=pillbox,
        emphasis_words=["now"],
        hook_text="THIS CHANGES EVERYTHING",
        clip_duration_sec=1.2,
    )
    fonts_dir = tmp_path / "fonts"
    fonts_dir.mkdir()
    out_mp4 = tmp_path / "smoke.mp4"

    vf = (
        f"ass={escape_ffmpeg_filter_path(ass_path)}"
        f":fontsdir={escape_ffmpeg_filter_path(fonts_dir)}"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "info",
        "-f",
        "lavfi",
        "-i",
        "color=c=navy:s=1080x1920:d=1.2:r=15",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    assert "WordPop" in ass_path.read_text(encoding="utf-8")
    assert "Added subtitle file" in proc.stderr


def test_all_presets_render_ass_and_brandkit_new_fields() -> None:
    default_kit = BrandKit()
    assert default_kit.border_style == 1
    assert default_kit.back_color == "&H80000000"
    assert default_kit.bold is True
    assert default_kit.uppercase is True
    assert default_kit.hook_border_style == 3
    assert default_kit.hook_back_color == "&H80000000"
    assert default_kit.watermark_text is None
    assert default_kit.watermark_path is None
    assert default_kit.watermark_opacity == pytest.approx(0.75)

    with pytest.raises(ValidationError):
        BrandKit(border_style=4)
    with pytest.raises(ValidationError):
        BrandKit(watermark_opacity=1.5)

    words = [
        WordToken(word="Hello", start=0.0, end=0.3),
        WordToken(word="World", start=0.0, end=0.3),  # duplicate Whisper timestamp
    ]
    for preset_name in ("spotlight", "pillbox", "minimal", "neon"):
        kit = load_brand_preset(preset_name)
        ass_text = build_ass_document(words, brand_kit=kit, hook_text="Hook Line")
        style = _parse_style_fields(ass_text, "WordPop")
        assert style["MarginV"] == "420"
        assert style["BorderStyle"] == str(kit.border_style)
        assert style["Outline"] == str(kit.outline_width)
        if preset_name == "minimal":
            assert "Hello" in ass_text
            assert "World" in ass_text
        else:
            assert "HELLO" in ass_text
            assert "WORLD" in ass_text

    # Verify duplicate timestamps do not overlap in Dialogue intervals
    doc = build_ass_document(words, brand_kit=default_kit)
    word_lines = [line for line in doc.splitlines() if ",WordPop," in line]
    assert len(word_lines) == 2
    assert "0:00:00.00,0:00:00.15" in word_lines[0]
    assert "0:00:00.15,0:00:00.30" in word_lines[1]
