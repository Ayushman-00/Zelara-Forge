"""ASS (Advanced SubStation Alpha) word-pop subtitle & hook banner generator.

Builds multi-aspect (``9:16`` 1080x1920, ``1:1`` 1080x1080, ``4:5`` 1080x1350,
``16:9`` 1920x1080)
Shorts subtitle scripts with:
- Platform safe zones (``MarginV=420`` for 9:16, ``120`` for 1:1, ``180`` for 4:5,
  ``90`` for 16:9 bottom-center ``WordPop`` captions; non-overlapping top-center
  ``HookBanner``).
- 2-4 word chunked per-word scale-pop animations (``\\t(0,80,...)``) without
  basic ``\\k`` karaoke tags, preserving emphasis highlights and closing
  micro-gaps ``< 0.12s`` between adjacent words in a chunk.
- Devanagari / non-Latin Unicode script detection selecting capable fallback
  fonts (``Noto Sans Devanagari`` / ``Nirmala UI`` / ``DejaVu Sans``) while
  preserving ``Montserrat`` / ``Anton`` for Latin and Hinglish captions.
- Optional source-to-output ``TimelineMapper`` integration (duck-typed
  ``.map_words``, ``.map_interval``, or ``.map_time``).
- Offline-safe font discovery with optional SIL-OFL download via ``ensure_fonts``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import string
import tempfile
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.config import PROJECT_ROOT
from src.contracts import AspectRatio, BrandKit, ClipCandidate, WordToken

logger = logging.getLogger(__name__)

DEFAULT_PLAY_RES_X = 1080
DEFAULT_PLAY_RES_Y = 1920
DEFAULT_PRESETS_DIR = PROJECT_ROOT / "presets"
DEFAULT_FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

DEFAULT_CHUNK_MIN_WORDS = 2
DEFAULT_CHUNK_MAX_WORDS = 4
DEFAULT_MAX_CHARS_PER_LINE = 18
DEFAULT_MAX_PAUSE_SEC = 0.35
DEFAULT_MICRO_GAP_SEC = 0.12

DEFAULT_HOOK_MARGIN_L = 70
DEFAULT_HOOK_MARGIN_R = 70
DEFAULT_HOOK_OUTLINE = 6

ASPECT_RATIO_SPECS: dict[AspectRatio, tuple[int, int, int, int]] = {
    "9:16": (1080, 1920, 420, 220),
    "1:1": (1080, 1080, 120, 80),
    "4:5": (1080, 1350, 180, 110),
    "16:9": (1920, 1080, 90, 70),
}

FONT_DOWNLOAD_URLS: dict[str, str] = {
    "Montserrat-Black.ttf": (
        "https://raw.githubusercontent.com/JulietaUla/Montserrat/master/fonts/ttf/"
        "Montserrat-Black.ttf"
    ),
    "Montserrat-ExtraBold.ttf": (
        "https://raw.githubusercontent.com/JulietaUla/Montserrat/master/fonts/ttf/"
        "Montserrat-ExtraBold.ttf"
    ),
    "Anton-Regular.ttf": (
        "https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf"
    ),
    "NotoSansDevanagari-Bold.ttf": (
        "https://raw.githubusercontent.com/notofonts/devanagari/main/fonts/NotoSansDevanagari/"
        "unhinted/ttf/NotoSansDevanagari-Bold.ttf"
    ),
}
DEFAULT_REQUIRED_FONTS: tuple[str, ...] = ("Montserrat-Black.ttf", "Anton-Regular.ttf")

_SYSTEM_FONT_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Arial Black", ("ariblk.ttf", "arial-black.ttf", "arialblack.ttf")),
    ("Impact", ("impact.ttf",)),
    ("Segoe UI Black", ("seguibl.ttf", "segoe-ui-black.ttf")),
    ("DejaVu Sans", ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf")),
    ("Noto Sans", ("NotoSans-Bold.ttf", "NotoSans-Regular.ttf")),
    ("Arial", ("arialbd.ttf", "arial.ttf")),
)

_DEVANAGARI_FONT_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Noto Sans Devanagari",
        (
            "NotoSansDevanagari-Bold.ttf",
            "NotoSansDevanagari-SemiBold.ttf",
            "NotoSansDevanagari-Regular.ttf",
            "NotoSansDevanagari.ttf",
        ),
    ),
    ("Nirmala UI", ("Nirmala.ttc", "NirmalaB.ttf", "Nirmala.ttf")),
    ("Mangal", ("mangalb.ttf", "mangal.ttf")),
    ("Kohinoor Devanagari", ("KohinoorDevanagari-Bold.otf", "KohinoorDevanagari-Regular.otf")),
    ("Lohit Devanagari", ("Lohit-Devanagari.ttf",)),
    ("FreeSans", ("FreeSansBold.ttf", "FreeSans.ttf")),
    ("DejaVu Sans", ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf")),
)

_NON_LATIN_FONT_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Nirmala UI", ("Nirmala.ttc", "NirmalaB.ttf", "Nirmala.ttf")),
    ("Noto Sans", ("NotoSans-Bold.ttf", "NotoSans-Regular.ttf")),
    ("DejaVu Sans", ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf")),
    (
        "Noto Sans Devanagari",
        (
            "NotoSansDevanagari-Bold.ttf",
            "NotoSansDevanagari-Regular.ttf",
            "NotoSansDevanagari.ttf",
        ),
    ),
    ("Arial", ("arialbd.ttf", "arial.ttf")),
)

_DEVANAGARI_CAPABLE_FONT_KEYS: frozenset[str] = frozenset(
    {
        "notosansdevanagari",
        "notosansdevanagaribold",
        "notosansdevanagarisemibold",
        "notosansdevanagariregular",
        "nirmalaui",
        "mangal",
        "kohinoordevanagari",
        "lohitdevanagari",
        "freesans",
        "dejavusans",
        "arialunicodems",
        "tirodevanagarihindi",
        "aparajita",
        "kokila",
        "utsaah",
    }
)

_UNICODE_CAPABLE_FONT_KEYS: frozenset[str] = _DEVANAGARI_CAPABLE_FONT_KEYS | frozenset(
    {"notosans", "notosansbold", "notosansregular", "segoeui", "arial"}
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF\u1CD0-\u1CFF]")
_CLOSING_QUOTE_CHARS = "\"'”’)]}"
_SENTENCE_END_CHARS = (".", "?", "!", "।", "॥")
_STRIP_PUNCT_CHARS = string.punctuation + "“”‘’—–…¡¿।॥"
_ASS_COLOR_8_RE = re.compile(r"^&H([0-9A-Fa-f]{8})&?$")
_ASS_COLOR_6_RE = re.compile(r"^&H([0-9A-Fa-f]{6})&?$")
_HEX_COLOR_6_RE = re.compile(r"^#([0-9A-Fa-f]{6})$")


class _FrozenAssModel(BaseModel):
    """Immutable base model for ASS builder value objects."""

    model_config = ConfigDict(frozen=True)


class FontConfig(_FrozenAssModel):
    """Resolved font family name and optional fontsdir for ``libass``."""

    requested_font: str
    resolved_font: str
    font_dir: Path | None = None
    font_file: Path | None = None
    used_fallback: bool = False


class WordChunk(_FrozenAssModel):
    """Display chunk of 1-4 words with closed inter-word micro-gaps."""

    words: tuple[WordToken, ...]
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str


def _resolve_dir_path(path: Path | str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _normalize_font_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.casefold())


def _default_system_font_dirs() -> list[Path]:
    dirs: list[Path] = []
    if os.name == "nt":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        dirs.append(windir / "Fonts")
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            dirs.append(Path(local_app_data) / "Microsoft" / "Windows" / "Fonts")
    else:
        dirs.extend(
            [
                Path("/usr/share/fonts"),
                Path("/usr/local/share/fonts"),
                Path.home() / ".local" / "share" / "fonts",
                Path.home() / ".fonts",
                Path("/System/Library/Fonts"),
                Path("/Library/Fonts"),
            ]
        )
    return [d for d in dirs if d.is_dir()]


def contains_devanagari(text: str | None) -> bool:
    """Return True when ``text`` contains Devanagari Unicode characters."""
    if not text:
        return False
    return bool(_DEVANAGARI_RE.search(text))


def contains_non_latin_script(text: str | None) -> bool:
    """Return True when ``text`` contains non-Latin script letters or marks.

    Latin characters, Hinglish text, digits, whitespace, and punctuation return False.
    """
    if not text or text.isascii():
        return False
    if contains_devanagari(text):
        return True
    for ch in text:
        cat = unicodedata.category(ch)
        if cat and cat[0] in {"L", "M"} and "LATIN" not in unicodedata.name(ch, ""):
            return True
    return False


def _scan_font_files(directory: Path) -> dict[str, Path]:
    """Return ``{lowercase_filename: path}`` for non-empty TTF/OTF/TTC files."""
    if not directory.is_dir():
        return {}
    found: dict[str, Path] = {}
    try:
        entries = list(directory.rglob("*"))
    except OSError:
        return {}

    for entry in entries:
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in {".ttf", ".otf", ".ttc"}:
            continue
        try:
            if entry.stat().st_size <= 0:
                continue
        except OSError:
            continue
        found.setdefault(entry.name.lower(), entry)
    return found


def _match_font_in_index(font_name: str, index: dict[str, Path]) -> Path | None:
    target_key = _normalize_font_key(font_name)
    if not target_key:
        return None
    for filename, path in index.items():
        stem_key = _normalize_font_key(Path(filename).stem)
        if stem_key == target_key:
            return path
    return None


def _match_family_in_index(font_name: str, index: dict[str, Path]) -> Path | None:
    family_part = re.split(r"[-_\s]+", font_name.strip())[0]
    family_key = _normalize_font_key(family_part)
    if len(family_key) < 3:
        return None
    for filename in sorted(index):
        stem_key = _normalize_font_key(Path(filename).stem)
        if stem_key.startswith(family_key):
            return index[filename]
    return None


def _normalize_ass_color(color: str) -> str:
    """Normalize color string into ASS style format ``&HAABBGGRR``."""
    raw = color.strip()
    m8 = _ASS_COLOR_8_RE.match(raw)
    if m8:
        return f"&H{m8.group(1).upper()}"
    m6 = _ASS_COLOR_6_RE.match(raw)
    if m6:
        return f"&H00{m6.group(1).upper()}"
    mh = _HEX_COLOR_6_RE.match(raw)
    if mh:
        rgb = mh.group(1).upper()
        rr, gg, bb = rgb[0:2], rgb[2:4], rgb[4:6]
        return f"&H00{bb}{gg}{rr}"
    raise ValueError(f"Invalid ASS color specification: {color!r}")


def _format_inline_color(color: str) -> str:
    return f"{_normalize_ass_color(color)}&"


def _strip_edge_punctuation(word: str) -> str:
    return word.strip(_STRIP_PUNCT_CHARS).casefold()


def _normalize_emphasis_set(emphasis_words: Sequence[str] | None) -> frozenset[str]:
    if not emphasis_words:
        return frozenset()
    tokens: set[str] = set()
    for item in emphasis_words:
        for part in str(item).split():
            cleaned = _strip_edge_punctuation(part)
            if cleaned:
                tokens.add(cleaned)
    return frozenset(tokens)


def _ends_sentence(text: str) -> bool:
    stripped = text.rstrip(_CLOSING_QUOTE_CHARS)
    return stripped.endswith(_SENTENCE_END_CHARS)


def list_brand_presets(presets_dir: Path | str | None = None) -> list[str]:
    """Return sorted preset names available under ``presets_dir``."""
    target_dir = _resolve_dir_path(presets_dir) if presets_dir is not None else DEFAULT_PRESETS_DIR
    if not target_dir.is_dir():
        return []
    return sorted(p.stem for p in target_dir.glob("*.json") if p.is_file())


def load_brand_preset(
    preset_or_path: str | Path,
    *,
    presets_dir: Path | str | None = None,
) -> BrandKit:
    """Load and validate a frozen ``BrandKit`` from a preset name or JSON file path."""
    raw = str(preset_or_path).strip()
    if not raw:
        raise ValueError("Preset name or path must be non-empty.")

    target_dir = _resolve_dir_path(presets_dir) if presets_dir is not None else DEFAULT_PRESETS_DIR
    candidate = Path(preset_or_path)

    resolved_path: Path | None = None
    if candidate.is_file():
        resolved_path = candidate
    elif isinstance(preset_or_path, Path) or "/" in raw or "\\" in raw:
        raise FileNotFoundError(f"Brand preset file not found: {candidate}")
    else:
        stem = raw[:-5] if raw.lower().endswith(".json") else raw
        preset_file = target_dir / f"{stem.lower()}.json"
        if preset_file.is_file():
            resolved_path = preset_file
        elif stem.lower() == "default":
            return BrandKit()
        else:
            available = list_brand_presets(target_dir)
            raise FileNotFoundError(
                f"Unknown brand preset {preset_or_path!r} in {target_dir}; "
                f"available presets: {available}"
            )

    payload = json.loads(resolved_path.read_text(encoding="utf-8"))
    return BrandKit.model_validate(payload)


def ensure_fonts(
    font_dir: Path | str | None = None,
    *,
    fonts: Sequence[str] | None = None,
    download_missing: bool = True,
    timeout_sec: float = 10.0,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Ensure SIL-OFL caption fonts exist in ``font_dir``, falling back gracefully offline.

    Returns a mapping of available font filename -> local ``Path``. Never raises
    on network or HTTP errors when offline.
    """
    target_dir = _resolve_dir_path(font_dir) if font_dir is not None else DEFAULT_FONTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    requested = list(fonts) if fonts is not None else list(DEFAULT_REQUIRED_FONTS)
    normalized_names: list[str] = []
    for name in requested:
        cleaned = str(name).strip()
        if not cleaned:
            continue
        if not cleaned.lower().endswith((".ttf", ".otf")):
            cleaned = f"{cleaned}.ttf"
        normalized_names.append(cleaned)

    available: dict[str, Path] = {}
    missing: list[str] = []
    for filename in normalized_names:
        dest = target_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            available[filename] = dest
        elif filename in FONT_DOWNLOAD_URLS:
            missing.append(filename)

    if not missing or not download_missing:
        return available

    own_client = client is None
    http_client = client or httpx.Client(timeout=timeout_sec, follow_redirects=True)
    try:
        for filename in missing:
            url = FONT_DOWNLOAD_URLS[filename]
            dest = target_dir / filename
            tmp_path: Path | None = None
            try:
                resp = http_client.get(url)
                resp.raise_for_status()
                content = resp.content
                head = content.lstrip()[:16].lower()
                if not content or head.startswith((b"<!doctype", b"<html")):
                    logger.warning("Ignoring invalid font payload from %s", url)
                    continue
                fd, tmp_name = tempfile.mkstemp(prefix=f".{filename}.", dir=target_dir)
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(content)
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
                os.replace(tmp_path, dest)
                available[filename] = dest
            except (httpx.HTTPError, OSError, ValueError) as exc:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                logger.debug("Offline/unavailable font %s (%s): %s", filename, url, exc)
    finally:
        if own_client:
            http_client.close()

    return available


def _find_candidate_font(
    candidates: tuple[tuple[str, tuple[str, ...]], ...],
    local_index: dict[str, Path],
    sys_index: dict[str, Path],
    *,
    requested_font: str,
    local_dir: Path,
    effective_font_dir: Path | None,
) -> FontConfig | None:
    requested_key = _normalize_font_key(requested_font)
    for candidate_name, candidate_files in candidates:
        for cfile in candidate_files:
            local_match = local_index.get(cfile.lower())
            if local_match is not None:
                is_exact = _normalize_font_key(candidate_name) == requested_key
                return FontConfig(
                    requested_font=requested_font,
                    resolved_font=candidate_name,
                    font_dir=local_dir,
                    font_file=local_match,
                    used_fallback=not is_exact,
                )
    for candidate_name, candidate_files in candidates:
        for cfile in candidate_files:
            sys_match = sys_index.get(cfile.lower())
            if sys_match is not None:
                is_exact = _normalize_font_key(candidate_name) == requested_key
                return FontConfig(
                    requested_font=requested_font,
                    resolved_font=candidate_name,
                    font_dir=effective_font_dir,
                    font_file=sys_match,
                    used_fallback=not is_exact,
                )
    return None


def resolve_font_config(
    brand_kit_or_font: BrandKit | str = "Montserrat-ExtraBold",
    *,
    font_dir: Path | str | None = None,
    allow_download: bool = False,
    system_font_dirs: Sequence[Path | str] | None = None,
    text: str | None = None,
) -> FontConfig:
    """Resolve a usable font family and optional ``fontsdir`` with offline/Unicode fallback."""
    if isinstance(brand_kit_or_font, BrandKit):
        requested_font = brand_kit_or_font.font_name.strip() or "Montserrat-ExtraBold"
        raw_dir: Path | str = font_dir if font_dir is not None else brand_kit_or_font.font_dir
    else:
        requested_font = str(brand_kit_or_font).strip() or "Montserrat-ExtraBold"
        raw_dir = font_dir if font_dir is not None else DEFAULT_FONTS_DIR

    resolved_dir = _resolve_dir_path(raw_dir)
    if allow_download:
        target_name = (
            requested_font if requested_font.lower().endswith((".ttf", ".otf"))
            else f"{requested_font}.ttf"
        )
        fonts_to_try = [target_name] if target_name in FONT_DOWNLOAD_URLS else None
        ensure_fonts(resolved_dir, fonts=fonts_to_try, download_missing=True)

    local_index = _scan_font_files(resolved_dir)
    sys_dirs = (
        [_resolve_dir_path(d) for d in system_font_dirs]
        if system_font_dirs is not None
        else _default_system_font_dirs()
    )
    sys_index: dict[str, Path] = {}
    for sys_dir in sys_dirs:
        for fname, fpath in _scan_font_files(sys_dir).items():
            sys_index.setdefault(fname, fpath)

    effective_font_dir = resolved_dir if resolved_dir.is_dir() else None
    requested_key = _normalize_font_key(requested_font)

    needs_devanagari = contains_devanagari(text)
    needs_non_latin = needs_devanagari or contains_non_latin_script(text)

    if needs_devanagari and requested_key not in _DEVANAGARI_CAPABLE_FONT_KEYS:
        matched = _find_candidate_font(
            _DEVANAGARI_FONT_CANDIDATES,
            local_index,
            sys_index,
            requested_font=requested_font,
            local_dir=resolved_dir,
            effective_font_dir=effective_font_dir,
        )
        if matched is not None:
            return matched
        return FontConfig(
            requested_font=requested_font,
            resolved_font="Nirmala UI" if os.name == "nt" else "Noto Sans Devanagari",
            font_dir=effective_font_dir,
            font_file=None,
            used_fallback=True,
        )

    if needs_non_latin and requested_key not in _UNICODE_CAPABLE_FONT_KEYS:
        matched = _find_candidate_font(
            _NON_LATIN_FONT_CANDIDATES,
            local_index,
            sys_index,
            requested_font=requested_font,
            local_dir=resolved_dir,
            effective_font_dir=effective_font_dir,
        )
        if matched is not None:
            return matched
        return FontConfig(
            requested_font=requested_font,
            resolved_font="Nirmala UI" if os.name == "nt" else "DejaVu Sans",
            font_dir=effective_font_dir,
            font_file=None,
            used_fallback=True,
        )

    exact_local = _match_font_in_index(requested_font, local_index)
    if exact_local is not None:
        return FontConfig(
            requested_font=requested_font,
            resolved_font=requested_font,
            font_dir=resolved_dir,
            font_file=exact_local,
            used_fallback=False,
        )

    family_local = _match_family_in_index(requested_font, local_index)
    if family_local is not None:
        return FontConfig(
            requested_font=requested_font,
            resolved_font=family_local.stem,
            font_dir=resolved_dir,
            font_file=family_local,
            used_fallback=True,
        )

    exact_sys = _match_font_in_index(requested_font, sys_index)
    if exact_sys is not None:
        return FontConfig(
            requested_font=requested_font,
            resolved_font=requested_font,
            font_dir=effective_font_dir,
            font_file=exact_sys,
            used_fallback=False,
        )

    for candidate_name, candidate_files in _SYSTEM_FONT_CANDIDATES:
        for cfile in candidate_files:
            matched_file = sys_index.get(cfile.lower())
            if matched_file is not None:
                is_exact = _normalize_font_key(candidate_name) == requested_key
                return FontConfig(
                    requested_font=requested_font,
                    resolved_font=candidate_name,
                    font_dir=effective_font_dir,
                    font_file=matched_file,
                    used_fallback=not is_exact,
                )

    fallback_name = "Arial Black" if os.name == "nt" else "DejaVu Sans"
    return FontConfig(
        requested_font=requested_font,
        resolved_font=fallback_name,
        font_dir=effective_font_dir,
        font_file=None,
        used_fallback=True,
    )


def format_ass_timestamp(seconds: float) -> str:
    """Format non-negative seconds as ASS ``H:MM:SS.cc`` timestamp."""
    value = float(seconds)
    if not math.isfinite(value):
        raise ValueError(f"Timestamp must be finite, got {seconds!r}")
    clamped = max(0.0, value)
    total_cs = int(round(clamped * 100.0))
    hours, rem_cs = divmod(total_cs, 360000)
    minutes, rem_cs = divmod(rem_cs, 6000)
    secs, cs = divmod(rem_cs, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as SRT ``HH:MM:SS,mmm`` timestamp."""
    value = float(seconds)
    if not math.isfinite(value):
        raise ValueError(f"Timestamp must be finite, got {seconds!r}")
    clamped = max(0.0, value)
    total_ms = int(round(clamped * 1000.0))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def sanitize_ass_text(text: str, *, uppercase: bool = False) -> str:
    """Escape/strip ASS control sequences (``{``, ``}``, ``\\``, ``\\N``) and newlines."""
    cleaned = str(text)
    cleaned = cleaned.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = re.sub(r"\\[Nnh]", " ", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "").replace("\\", "")
    collapsed = " ".join(cleaned.split())
    return collapsed.upper() if uppercase else collapsed


def _map_words_with_timeline(
    words: Sequence[WordToken],
    timeline_mapper: Any | None,
) -> list[WordToken]:
    """Map source-clip ``WordToken`` objects onto output timeline if mapper is given."""
    if timeline_mapper is None:
        return list(words)

    if hasattr(timeline_mapper, "map_words") and callable(timeline_mapper.map_words):
        return list(timeline_mapper.map_words(words))

    if hasattr(timeline_mapper, "map_interval") and callable(timeline_mapper.map_interval):
        mapped_interval_words: list[WordToken] = []
        for token in words:
            res = timeline_mapper.map_interval(token.start, token.end)
            if res is None:
                continue
            out_start, out_end = float(res[0]), float(res[1])
            out_start = max(0.0, out_start)
            out_end = max(0.0, out_end)
            if out_end <= out_start:
                continue
            mapped_interval_words.append(
                token.model_copy(update={"start": out_start, "end": out_end})
            )
        return mapped_interval_words

    if hasattr(timeline_mapper, "map_time") and callable(timeline_mapper.map_time):
        map_fn = timeline_mapper.map_time
    elif callable(timeline_mapper):
        map_fn = timeline_mapper
    else:
        raise TypeError(
            "timeline_mapper must expose .map_words(), .map_interval(), "
            ".map_time(), or be callable."
        )

    mapped_words: list[WordToken] = []
    for token in words:
        out_start = map_fn(token.start)
        out_end = map_fn(token.end)
        if out_start is None and out_end is None:
            continue
        if out_start is None or out_end is None:
            mid = map_fn((token.start + token.end) / 2.0)
            if mid is None:
                continue
            out_start = mid if out_start is None else out_start
            out_end = mid if out_end is None else out_end

        s_val = max(0.0, float(out_start))
        e_val = max(0.0, float(out_end))
        if e_val <= s_val:
            continue
        mapped_words.append(token.model_copy(update={"start": s_val, "end": e_val}))
    return mapped_words


def _close_micro_gaps(tokens: Sequence[WordToken], micro_gap_sec: float) -> list[WordToken]:
    """Close gaps ``< micro_gap_sec`` (and resolve overlaps) inside one chunk."""
    if not tokens:
        return []
    adjusted = list(tokens)
    for idx in range(len(adjusted) - 1):
        curr = adjusted[idx]
        nxt = adjusted[idx + 1]
        gap = nxt.start - curr.end
        if gap < 0.0:
            if nxt.start > curr.start:
                adjusted[idx] = curr.model_copy(update={"end": nxt.start})
            else:
                span_end = max(curr.end, nxt.end)
                if span_end > curr.start:
                    mid = (curr.start + span_end) / 2.0
                    adjusted[idx] = curr.model_copy(update={"end": mid})
                    adjusted[idx + 1] = nxt.model_copy(update={"start": mid, "end": span_end})
        elif gap < micro_gap_sec:
            adjusted[idx] = curr.model_copy(update={"end": nxt.start})
    return adjusted


def _rebalance_continuous_chunks(
    groups: list[list[WordToken]],
    *,
    min_words: int,
    max_chars_per_line: int,
) -> list[list[WordToken]]:
    """Avoid an orphaned 1-word tail in a continuous run by borrowing from the prior chunk."""
    if len(groups) < 2 or min_words < 2:
        return groups
    last = groups[-1]
    prev = groups[-2]
    if len(last) >= min_words or len(prev) <= min_words:
        return groups
    borrowed = prev[-1]
    combined = f"{borrowed.word} {last[0].word}" if len(last) == 1 else " ".join(
        [borrowed.word, *(t.word for t in last)]
    )
    if len(combined) <= max_chars_per_line:
        groups[-2] = prev[:-1]
        groups[-1] = [borrowed, *last]
    return groups


def _pack_continuous_run(
    run: list[WordToken],
    *,
    min_words: int,
    max_words: int,
    max_chars_per_line: int,
) -> list[list[WordToken]]:
    """Pack a break-free run of tokens into chunks respecting max_words & line length."""
    groups: list[list[WordToken]] = []
    current: list[WordToken] = []
    current_chars = 0

    for token in run:
        token_len = len(token.word)
        if not current:
            current = [token]
            current_chars = token_len
            continue

        projected_chars = current_chars + 1 + token_len
        if len(current) >= max_words or projected_chars > max_chars_per_line:
            groups.append(current)
            current = [token]
            current_chars = token_len
        else:
            current.append(token)
            current_chars = projected_chars

    if current:
        groups.append(current)

    return _rebalance_continuous_chunks(
        groups,
        min_words=min_words,
        max_chars_per_line=max_chars_per_line,
    )


def chunk_words(
    words: Sequence[WordToken],
    *,
    min_words: int = DEFAULT_CHUNK_MIN_WORDS,
    max_words: int = DEFAULT_CHUNK_MAX_WORDS,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_pause_sec: float = DEFAULT_MAX_PAUSE_SEC,
    micro_gap_sec: float = DEFAULT_MICRO_GAP_SEC,
    uppercase: bool = False,
) -> list[WordChunk]:
    """Group word tokens into 2-4 word chunks (<= 18 chars) and close micro-gaps.

    Breaks early on sentence punctuation (``.?!``), pauses ``> max_pause_sec``,
    or when adding the next word exceeds ``max_chars_per_line``. Any single word
    longer than ``max_chars_per_line`` is kept solo.
    """
    if min_words < 1:
        raise ValueError(f"min_words must be >= 1, got {min_words}")
    if max_words < min_words:
        raise ValueError(f"max_words ({max_words}) must be >= min_words ({min_words})")
    if max_chars_per_line < 1:
        raise ValueError(f"max_chars_per_line must be >= 1, got {max_chars_per_line}")
    if max_pause_sec < 0.0:
        raise ValueError(f"max_pause_sec must be >= 0, got {max_pause_sec}")
    if micro_gap_sec < 0.0:
        raise ValueError(f"micro_gap_sec must be >= 0, got {micro_gap_sec}")

    sanitized_tokens: list[WordToken] = []
    for token in words:
        if token.end - token.start <= 1e-6:
            continue
        cleaned_word = sanitize_ass_text(token.word, uppercase=uppercase)
        if not cleaned_word:
            continue
        sanitized_tokens.append(token.model_copy(update={"word": cleaned_word}))

    if not sanitized_tokens:
        return []

    sanitized_tokens.sort(key=lambda t: (t.start, t.end))

    # Partition into continuous runs separated by pauses, .?!, or solo >18-char words.
    runs: list[list[WordToken]] = []
    current_run: list[WordToken] = []

    for token in sanitized_tokens:
        if len(token.word) > max_chars_per_line:
            if current_run:
                runs.append(current_run)
                current_run = []
            runs.append([token])
            continue

        if current_run:
            prev = current_run[-1]
            pause = token.start - prev.end
            if pause > max_pause_sec or _ends_sentence(prev.word):
                runs.append(current_run)
                current_run = [token]
                continue

        current_run.append(token)
        if _ends_sentence(token.word):
            runs.append(current_run)
            current_run = []

    if current_run:
        runs.append(current_run)

    chunks: list[WordChunk] = []
    for run in runs:
        if len(run) == 1 and len(run[0].word) > max_chars_per_line:
            packed = [run]
        else:
            packed = _pack_continuous_run(
                run,
                min_words=min_words,
                max_words=max_words,
                max_chars_per_line=max_chars_per_line,
            )

        for group in packed:
            closed = _close_micro_gaps(group, micro_gap_sec)
            chunks.append(
                WordChunk(
                    words=tuple(closed),
                    start=closed[0].start,
                    end=closed[-1].end,
                    text=" ".join(t.word for t in closed),
                )
            )

    return chunks


def _format_style_line(
    *,
    name: str,
    font_name: str,
    font_size: int,
    primary_color: str,
    secondary_color: str,
    outline_color: str,
    back_color: str,
    bold: bool,
    border_style: int,
    outline: int,
    shadow: int,
    alignment: int,
    margin_l: int,
    margin_r: int,
    margin_v: int,
) -> str:
    bold_flag = -1 if bold else 0
    return (
        f"Style: {name},{font_name},{font_size},"
        f"{primary_color},{secondary_color},{outline_color},{back_color},"
        f"{bold_flag},0,0,0,100,100,0,0,"
        f"{border_style},{outline},{shadow},{alignment},"
        f"{margin_l},{margin_r},{margin_v},1"
    )


def _format_chunk_dialogue_text(
    chunk: WordChunk,
    active_index: int,
    *,
    primary_inline: str,
    highlight_inline: str,
    emphasis_set: frozenset[str],
) -> str:
    parts: list[str] = []
    for idx, token in enumerate(chunk.words):
        if idx == active_index:
            parts.append(
                f"{{\\c{highlight_inline}\\fscx100\\fscy100"
                f"\\t(0,80,\\fscx115\\fscy115)\\t(80,150,\\fscx100\\fscy100)}}"
                f"{token.word}{{\\r}}"
            )
        elif _strip_edge_punctuation(token.word) in emphasis_set:
            parts.append(f"{{\\c{highlight_inline}}}{token.word}{{\\r}}")
        else:
            parts.append(f"{{\\c{primary_inline}}}{token.word}")
    return " ".join(parts)


def _resolve_hook_text(
    hook_text: str | None,
    clip: ClipCandidate | None,
    *,
    uppercase: bool,
) -> str:
    raw = hook_text if hook_text is not None else (
        (clip.hook_banner or clip.hook_line) if clip is not None else ""
    )
    return sanitize_ass_text(raw, uppercase=uppercase)


def _resolve_hook_duration(
    brand_kit: BrandKit,
    *,
    clip: ClipCandidate | None,
    timeline_mapper: Any | None,
    clip_duration_sec: float | None,
) -> float:
    effective_duration: float | None = None
    if clip_duration_sec is not None:
        effective_duration = max(0.0, float(clip_duration_sec))
    elif timeline_mapper is not None and hasattr(timeline_mapper, "output_duration"):
        effective_duration = max(0.0, float(timeline_mapper.output_duration))
    elif clip is not None and clip.duration > 0.0:
        effective_duration = float(clip.duration)

    if effective_duration is None:
        return float(brand_kit.hook_duration_sec)
    return min(float(brand_kit.hook_duration_sec), effective_duration)


def resolve_aspect_dimensions(aspect_ratio: AspectRatio | str | None = None) -> tuple[int, int]:
    """Return strictly even ``(width, height)`` canvas pixels for ``aspect_ratio``."""
    ratio: AspectRatio = "9:16" if aspect_ratio is None else aspect_ratio  # type: ignore[assignment]
    if ratio not in ASPECT_RATIO_SPECS:
        supported = ", ".join(sorted(ASPECT_RATIO_SPECS))
        raise ValueError(f"Unsupported aspect_ratio {aspect_ratio!r}; expected one of: {supported}")
    w, h, _, _ = ASPECT_RATIO_SPECS[ratio]
    return w, h


def resolve_ass_layout(
    aspect_ratio: AspectRatio | str | None = None,
    *,
    brand_kit: BrandKit | None = None,
    play_res_x: int | None = None,
    play_res_y: int | None = None,
) -> tuple[int, int, int, int]:
    """Resolve ``(play_res_x, play_res_y, caption_margin_v, hook_margin_v)`` cleanly."""
    kit = brand_kit or BrandKit()
    eff_ratio: AspectRatio
    if aspect_ratio is not None:
        if aspect_ratio not in ASPECT_RATIO_SPECS:
            supported = ", ".join(sorted(ASPECT_RATIO_SPECS))
            raise ValueError(
                f"Unsupported aspect_ratio {aspect_ratio!r}; expected one of: {supported}"
            )
        eff_ratio = aspect_ratio  # type: ignore[assignment]
    elif play_res_x is not None or play_res_y is not None:
        probe_w = play_res_x if play_res_x is not None else DEFAULT_PLAY_RES_X
        probe_h = play_res_y if play_res_y is not None else DEFAULT_PLAY_RES_Y
        if (probe_w, probe_h) == (1080, 1080):
            eff_ratio = "1:1"
        elif (probe_w, probe_h) == (1080, 1350):
            eff_ratio = "4:5"
        elif (probe_w, probe_h) == (1920, 1080):
            eff_ratio = "16:9"
        else:
            eff_ratio = "9:16"
    else:
        eff_ratio = "9:16"

    spec_w, spec_h, default_cap_mv, default_hook_mv = ASPECT_RATIO_SPECS[eff_ratio]
    out_w = int(play_res_x) if play_res_x is not None else spec_w
    out_h = int(play_res_y) if play_res_y is not None else spec_h

    if eff_ratio == "9:16" and out_h == DEFAULT_PLAY_RES_Y:
        cap_mv = kit.margin_v
        hook_mv = kit.hook_margin_v
    else:
        if kit.margin_v == 420:
            cap_mv = default_cap_mv
        else:
            cap_mv = min(kit.margin_v, max(20, (out_h // 2) - 40))

        if kit.hook_margin_v == 220:
            hook_mv = default_hook_mv
        else:
            hook_mv = kit.hook_margin_v

    # Guarantee HookBanner (Alignment=8) and WordPop (Alignment=2) never overlap vertically.
    cap_zone_h = int(math.ceil(kit.font_size * 1.15 * 2.2)) + (kit.outline_width * 2)
    hook_zone_h = int(math.ceil(kit.hook_font_size * 2.2)) + (DEFAULT_HOOK_OUTLINE * 2)
    max_safe_hook_mv = max(16, out_h - cap_mv - cap_zone_h - hook_zone_h - 24)
    if hook_mv > max_safe_hook_mv:
        hook_mv = max_safe_hook_mv

    return out_w, out_h, cap_mv, hook_mv


def _resolve_script_safe_font(
    kit: BrandKit,
    text: str,
    base_font_cfg: FontConfig | None,
) -> FontConfig:
    """Keep Latin/Hinglish on BrandKit font; select Devanagari/Unicode fallback when needed."""
    needs_dev = contains_devanagari(text)
    needs_non_latin = needs_dev or contains_non_latin_script(text)

    if base_font_cfg is None:
        return resolve_font_config(kit, text=text)

    resolved_key = _normalize_font_key(base_font_cfg.resolved_font)
    if needs_dev and resolved_key not in _DEVANAGARI_CAPABLE_FONT_KEYS:
        return resolve_font_config(kit, font_dir=base_font_cfg.font_dir, text=text)
    if needs_non_latin and resolved_key not in _UNICODE_CAPABLE_FONT_KEYS:
        return resolve_font_config(kit, font_dir=base_font_cfg.font_dir, text=text)
    return base_font_cfg


def build_ass_document(
    words: Sequence[WordToken] | None = None,
    *,
    brand_kit: BrandKit | None = None,
    clip: ClipCandidate | None = None,
    emphasis_words: Sequence[str] | None = None,
    hook_text: str | None = None,
    timeline_mapper: Any | None = None,
    clip_duration_sec: float | None = None,
    font_config: FontConfig | None = None,
    aspect_ratio: AspectRatio | None = None,
    play_res_x: int | None = None,
    play_res_y: int | None = None,
) -> str:
    """Build a multi-aspect ``.ass`` script with ``WordPop`` and ``HookBanner``."""
    kit = brand_kit or BrandKit()
    eff_aspect: AspectRatio | None = (
        aspect_ratio
        if aspect_ratio is not None
        else (clip.aspect_ratio if clip is not None else None)
    )
    res_x, res_y, caption_margin_v, hook_margin_v = resolve_ass_layout(
        eff_aspect,
        brand_kit=kit,
        play_res_x=play_res_x,
        play_res_y=play_res_y,
    )

    source_words: Sequence[WordToken]
    if words is not None:
        source_words = words
    elif clip is not None:
        source_words = clip.words
    else:
        source_words = ()

    clean_hook = (
        _resolve_hook_text(hook_text, clip, uppercase=kit.uppercase)
        if kit.hook_banner_enabled
        else ""
    )
    caption_sample = " ".join(str(t.word) for t in source_words)
    base_font_cfg = font_config or resolve_font_config(kit)
    wordpop_font_cfg = _resolve_script_safe_font(kit, caption_sample, base_font_cfg)
    hook_font_cfg = _resolve_script_safe_font(kit, clean_hook, base_font_cfg)

    raw_emphasis = (
        emphasis_words
        if emphasis_words is not None
        else (clip.emphasis_words if clip is not None else ())
    )
    emphasis_set = _normalize_emphasis_set(raw_emphasis)

    primary_style_color = _normalize_ass_color(kit.primary_color)
    highlight_style_color = _normalize_ass_color(kit.highlight_color)
    outline_style_color = _normalize_ass_color(kit.outline_color)
    back_style_color = _normalize_ass_color(kit.back_color)
    hook_back_style_color = _normalize_ass_color(kit.hook_back_color)
    hook_outline_style_color = (
        hook_back_style_color if kit.hook_border_style == 3 else outline_style_color
    )
    hook_shadow = 0 if kit.hook_border_style == 3 else kit.shadow

    lines: list[str] = [
        "[Script Info]",
        "; Script generated by src.ass_builder",
        "ScriptType: v4.00+",
        f"PlayResX: {res_x}",
        f"PlayResY: {res_y}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        _format_style_line(
            name="WordPop",
            font_name=wordpop_font_cfg.resolved_font,
            font_size=kit.font_size,
            primary_color=primary_style_color,
            secondary_color=highlight_style_color,
            outline_color=outline_style_color,
            back_color=back_style_color,
            bold=kit.bold,
            border_style=kit.border_style,
            outline=kit.outline_width,
            shadow=kit.shadow,
            alignment=2,
            margin_l=kit.margin_l,
            margin_r=kit.margin_r,
            margin_v=caption_margin_v,
        ),
        _format_style_line(
            name="HookBanner",
            font_name=hook_font_cfg.resolved_font,
            font_size=kit.hook_font_size,
            primary_color=primary_style_color,
            secondary_color=highlight_style_color,
            outline_color=hook_outline_style_color,
            back_color=hook_back_style_color,
            bold=kit.bold,
            border_style=kit.hook_border_style,
            outline=DEFAULT_HOOK_OUTLINE,
            shadow=hook_shadow,
            alignment=8,
            margin_l=DEFAULT_HOOK_MARGIN_L,
            margin_r=DEFAULT_HOOK_MARGIN_R,
            margin_v=hook_margin_v,
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    if kit.hook_banner_enabled:
        hook_duration = _resolve_hook_duration(
            kit,
            clip=clip,
            timeline_mapper=timeline_mapper,
            clip_duration_sec=clip_duration_sec,
        )
        if clean_hook and hook_duration > 0.0:
            hook_end_ts = format_ass_timestamp(hook_duration)
            lines.append(
                f"Dialogue: 1,0:00:00.00,{hook_end_ts},HookBanner,,0,0,0,,"
                f"{{\\fad(0,200)\\t(0,100,\\fscx108\\fscy108)\\t(100,180,\\fscx100\\fscy100)}}"
                f"{clean_hook}"
            )

    if kit.captions_enabled:
        mapped_words = _map_words_with_timeline(source_words, timeline_mapper)
        chunks = chunk_words(mapped_words, uppercase=kit.uppercase)
        primary_inline = _format_inline_color(kit.primary_color)
        highlight_inline = _format_inline_color(kit.highlight_color)

        for chunk in chunks:
            for active_idx, active_word in enumerate(chunk.words):
                start_ts = format_ass_timestamp(active_word.start)
                end_ts = format_ass_timestamp(active_word.end)
                dialogue_text = _format_chunk_dialogue_text(
                    chunk,
                    active_idx,
                    primary_inline=primary_inline,
                    highlight_inline=highlight_inline,
                    emphasis_set=emphasis_set,
                )
                lines.append(
                    f"Dialogue: 0,{start_ts},{end_ts},WordPop,,0,0,0,,{dialogue_text}"
                )

    return "\n".join(lines) + "\n"


def write_ass_file(
    output_path: Path | str,
    content_or_words: str | Sequence[WordToken] | None = None,
    *,
    brand_kit: BrandKit | None = None,
    clip: ClipCandidate | None = None,
    emphasis_words: Sequence[str] | None = None,
    hook_text: str | None = None,
    timeline_mapper: Any | None = None,
    clip_duration_sec: float | None = None,
    font_config: FontConfig | None = None,
    aspect_ratio: AspectRatio | None = None,
    play_res_x: int | None = None,
    play_res_y: int | None = None,
) -> Path:
    """Write a rendered ASS script string or build from words/clip into ``output_path``."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(content_or_words, str):
        ass_text = content_or_words if content_or_words.endswith("\n") else content_or_words + "\n"
    else:
        ass_text = build_ass_document(
            content_or_words,
            brand_kit=brand_kit,
            clip=clip,
            emphasis_words=emphasis_words,
            hook_text=hook_text,
            timeline_mapper=timeline_mapper,
            clip_duration_sec=clip_duration_sec,
            font_config=font_config,
            aspect_ratio=aspect_ratio,
            play_res_x=play_res_x,
            play_res_y=play_res_y,
        )

    target.write_text(ass_text, encoding="utf-8", newline="\n")
    return target


def build_srt_document(
    words: Sequence[WordToken] | None = None,
    *,
    brand_kit: BrandKit | None = None,
    clip: ClipCandidate | None = None,
    timeline_mapper: Any | None = None,
    uppercase: bool | None = None,
) -> str:
    """Build a standard ``.srt`` subtitle script chunked into 2-4 word cues."""
    del brand_kit  # Reserved for caller symmetry with build_ass_document.
    if words is not None:
        source_words = words
    elif clip is not None:
        source_words = clip.words
    else:
        source_words = ()

    mapped_words = _map_words_with_timeline(source_words, timeline_mapper)
    use_upper = bool(uppercase) if uppercase is not None else False
    chunks = chunk_words(mapped_words, uppercase=use_upper)
    if not chunks:
        return ""

    blocks: list[str] = []
    cue_num = 1
    for idx, chunk in enumerate(chunks):
        start = max(0.0, chunk.start)
        end = max(start, chunk.end)
        if idx + 1 < len(chunks):
            next_start = max(0.0, chunks[idx + 1].start)
            if end > next_start > start:
                end = next_start
        if end - start <= 1e-6:
            continue
        blocks.append(
            f"{cue_num}\n"
            f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n"
            f"{chunk.text}\n"
        )
        cue_num += 1

    return ("\n".join(blocks) + "\n") if blocks else ""


__all__ = [
    "ASPECT_RATIO_SPECS",
    "DEFAULT_CHUNK_MAX_WORDS",
    "DEFAULT_CHUNK_MIN_WORDS",
    "DEFAULT_FONTS_DIR",
    "DEFAULT_MAX_CHARS_PER_LINE",
    "DEFAULT_MAX_PAUSE_SEC",
    "DEFAULT_MICRO_GAP_SEC",
    "DEFAULT_PLAY_RES_X",
    "DEFAULT_PLAY_RES_Y",
    "DEFAULT_PRESETS_DIR",
    "FONT_DOWNLOAD_URLS",
    "FontConfig",
    "WordChunk",
    "build_ass_document",
    "build_srt_document",
    "chunk_words",
    "contains_devanagari",
    "contains_non_latin_script",
    "ensure_fonts",
    "format_ass_timestamp",
    "format_srt_timestamp",
    "list_brand_presets",
    "load_brand_preset",
    "resolve_aspect_dimensions",
    "resolve_ass_layout",
    "resolve_font_config",
    "sanitize_ass_text",
    "write_ass_file",
]
