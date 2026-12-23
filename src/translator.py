"""1-click clip transcript, title, and hook-banner translation via structured LLM output.

Uses ``get_llm_provider(config)`` (default 100% free Groq ``openai/gpt-oss-120b``
with strict ``json_schema`` and the 8K TPM sliding-window ``TokenBucket``, zero
fallback chains) and distributes translated words across each source phrase's
``[start, end]`` interval proportionally by character weight.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.api_router import ApiMode, normalize_api_mode, resolve_llm_provider
from src.config import AppSettings, load_settings
from src.contracts import ClipCandidate, Transcript, TranscriptSegment, WordToken
from src.llm import LLMProvider, LLMProviderError, estimate_messages_tokens, get_llm_provider

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "English",
    "Hinglish",
    "Hindi",
    "Spanish",
    "French",
    "German",
    "Portuguese",
    "Japanese",
    "Korean",
    "Arabic",
)

LANGUAGE_WHISPER_CODES: dict[str, str | None] = {
    "Auto": None,
    "English": "en",
    "Hinglish": None,
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Portuguese": "pt",
    "Japanese": "ja",
    "Korean": "ko",
    "Arabic": "ar",
}

_LANGUAGE_BY_LOWER: dict[str, str] = {lang.lower(): lang for lang in SUPPORTED_LANGUAGES}
_SENTENCE_BREAK_CHARS = (".", "?", "!", "\u0964")
_CLAUSE_BREAK_CHARS = (",", ";", ":")

DEFAULT_PHRASE_MAX_WORDS = 10
DEFAULT_PHRASE_MAX_PAUSE_SEC = 0.45
DEFAULT_MAX_INPUT_TOKENS_PER_CALL = 2800


class TranslationError(RuntimeError):
    """Raised when clip translation fails or returns invalid structured output."""


class TranslatedPhraseItem(BaseModel):
    """Strict structured output item for one translated phrase."""

    model_config = ConfigDict(extra="forbid")

    phrase_index: int = Field(ge=0, description="0-based index matching the input phrase.")
    translated_text: str = Field(description="Translated phrase text in the target language.")


class TranslationBatchOutput(BaseModel):
    """Top-level strict JSON schema output returned by the LLM provider."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Translated punchy short-form video title.")
    hook_banner: str = Field(description="Translated 3-6 word opening hook banner.")
    phrases: list[TranslatedPhraseItem] = Field(
        description="Translated phrase entries matching every input phrase_index."
    )


class HinglishTranscriptBatch(BaseModel):
    """Strict structured output returned when transliterating a transcript to Hinglish."""

    model_config = ConfigDict(extra="forbid")

    phrases: list[TranslatedPhraseItem] = Field(
        description="Romanized Hinglish phrase entries matching every input phrase_index."
    )


class TranslationResult(BaseModel):
    """Immutable translation payload ready to apply onto a ``ClipCandidate``."""

    model_config = ConfigDict(frozen=True)

    target_language: str
    title: str
    hook_banner: str
    words: list[WordToken] = Field(default_factory=list)
    transcript_text: str = ""
    phrases_translated: int = Field(default=0, ge=0)


def normalize_target_language(target_language: str) -> str:
    """Validate and canonicalize ``target_language`` against ``SUPPORTED_LANGUAGES``."""
    cleaned = " ".join(str(target_language or "").split())
    canonical = _LANGUAGE_BY_LOWER.get(cleaned.lower())
    if canonical is None:
        allowed = ", ".join(SUPPORTED_LANGUAGES)
        raise ValueError(
            f"Unsupported target language {target_language!r}; expected one of: {allowed}."
        )
    return canonical


def group_words_into_phrases(
    words: Sequence[WordToken],
    *,
    max_words: int = DEFAULT_PHRASE_MAX_WORDS,
    max_pause_sec: float = DEFAULT_PHRASE_MAX_PAUSE_SEC,
) -> list[list[WordToken]]:
    """Group ``WordToken`` items into natural spoken phrases for accurate translation."""
    if max_words < 1:
        raise ValueError(f"max_words must be >= 1, got {max_words}")
    if max_pause_sec < 0.0:
        raise ValueError(f"max_pause_sec must be >= 0, got {max_pause_sec}")

    cleaned: list[WordToken] = []
    for tok in words:
        word_text = " ".join(tok.word.split())
        if not word_text:
            continue
        cleaned.append(tok.model_copy(update={"word": word_text}))

    if not cleaned:
        return []

    cleaned.sort(key=lambda t: (t.start, t.end))
    phrases: list[list[WordToken]] = []
    current: list[WordToken] = []

    for tok in cleaned:
        if current:
            prev = current[-1]
            pause = tok.start - prev.end
            prev_text = prev.word.rstrip("\"'”’)]}")
            ends_sentence = prev_text.endswith(_SENTENCE_BREAK_CHARS)
            ends_clause = prev_text.endswith(_CLAUSE_BREAK_CHARS) and len(current) >= 3
            if len(current) >= max_words or pause > max_pause_sec or ends_sentence or ends_clause:
                phrases.append(current)
                current = [tok]
                continue
        current.append(tok)

    if current:
        phrases.append(current)

    return phrases


def distribute_phrase_timestamps(
    translated_text: str,
    start: float,
    end: float,
    *,
    min_start: float = 0.0,
) -> list[WordToken]:
    """Distribute words proportionally by character weight across ``[start, end]``."""
    raw_tokens = [piece for piece in str(translated_text or "").split() if piece]
    if not raw_tokens:
        return []

    p_start = max(float(min_start), max(0.0, float(start)))
    p_end = max(p_start, float(end))
    span = p_end - p_start

    weights = [max(1, len(tok)) for tok in raw_tokens]
    total_weight = sum(weights)

    distributed: list[WordToken] = []
    cum_weight = 0
    cursor_start = round(p_start, 6)
    clamped_end = max(cursor_start, round(p_end, 6))

    for idx, (word_str, weight) in enumerate(zip(raw_tokens, weights, strict=True)):
        cum_weight += weight
        if idx == len(raw_tokens) - 1:
            w_end = max(cursor_start, clamped_end)
        else:
            raw_end = p_start + span * (cum_weight / total_weight)
            w_end = min(clamped_end, max(cursor_start, round(raw_end, 6)))
        distributed.append(WordToken(start=cursor_start, end=w_end, word=word_str))
        cursor_start = w_end

    return distributed


def _language_style_guidance(target_language: str) -> str:
    if target_language == "Hinglish":
        return (
            "Write natural conversational Hinglish using Roman/Latin script only "
            "(everyday Hindi+English code-switching, e.g. 'Yeh hack aapki life badal dega'). "
            "Never output Devanagari characters."
        )
    if target_language == "Hindi":
        return (
            "Write natural conversational Hindi using Devanagari script "
            "(clean modern spoken phrasing for vertical video captions)."
        )
    if target_language == "Japanese":
        return (
            "Write natural spoken Japanese using standard Kanji, Hiragana, and Katakana "
            "(concise, punchy phrasing readable on vertical short-form video captions)."
        )
    if target_language == "Korean":
        return (
            "Write natural conversational Korean in Hangul "
            "(modern spoken phrasing optimized for fast-paced short-form captions)."
        )
    if target_language == "Arabic":
        return (
            "Write natural modern Arabic in Arabic script (right-to-left) "
            "(clear, punchy phrasing suited for short-form video captions)."
        )
    return f"Write natural, punchy spoken {target_language} suitable for short-form video captions."


def _coerce_settings(config: AppSettings | Mapping[str, Any] | None) -> AppSettings:
    """Normalize ``AppSettings | Mapping | None`` into an ``AppSettings`` instance."""
    if config is None:
        return load_settings()
    if isinstance(config, AppSettings):
        return config

    data = dict(config)
    if "groq_api_key" not in data and "GROQ_API_KEY" not in data:
        data["groq_api_key"] = os.environ.get("GROQ_API_KEY", "")
    if "gemini_api_key" not in data and "GEMINI_API_KEY" not in data:
        data["gemini_api_key"] = os.environ.get("GEMINI_API_KEY", "")
    return AppSettings.model_validate(data)


def _build_translation_prompts(
    *,
    target_language: str,
    title: str,
    hook_banner: str,
    phrase_texts: Sequence[str],
) -> tuple[str, str]:
    guidance = _language_style_guidance(target_language)
    system_prompt = (
        f"You are an expert short-form video localization editor translating into "
        f"{target_language}.\n"
        f"{guidance}\n"
        "Rules:\n"
        "- Translate `title` and `hook_banner` concisely (hook_banner stays 3-6 punchy words).\n"
        "- Translate EVERY indexed phrase (`0..N-1`) accurately and concisely.\n"
        "- Preserve exact 0-based `phrase_index` values matching the input list order."
    )

    lines = [
        f"Target Language: {target_language}",
        f"Title: {title or 'Untitled Short'}",
        f"Hook Banner: {hook_banner or ''}",
        "Phrases:",
    ]
    for idx, text in enumerate(phrase_texts):
        lines.append(f"{idx}: {text}")

    return system_prompt, "\n".join(lines)


def _split_phrase_batches(
    phrase_texts: Sequence[str],
    *,
    target_language: str,
    title: str,
    hook_banner: str,
    max_input_tokens: int,
) -> list[tuple[int, list[str]]]:
    if not phrase_texts:
        return [(0, [])]

    batches: list[tuple[int, list[str]]] = []
    start_idx = 0
    total = len(phrase_texts)

    while start_idx < total:
        end_idx = start_idx + 1
        while end_idx < total:
            candidate = list(phrase_texts[start_idx : end_idx + 1])
            sys_p, usr_p = _build_translation_prompts(
                target_language=target_language,
                title=title if start_idx == 0 else "",
                hook_banner=hook_banner if start_idx == 0 else "",
                phrase_texts=candidate,
            )
            tokens = estimate_messages_tokens(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
            )
            if tokens > max_input_tokens:
                break
            end_idx += 1

        batches.append((start_idx, list(phrase_texts[start_idx:end_idx])))
        start_idx = end_idx

    return batches


def translate_clip(
    clip: ClipCandidate,
    target_language: str,
    *,
    words: Sequence[WordToken] | None = None,
    config: AppSettings | Mapping[str, Any] | None = None,
    provider: LLMProvider | None = None,
    api_mode: ApiMode | None = None,
    max_words_per_phrase: int = DEFAULT_PHRASE_MAX_WORDS,
    max_pause_sec: float = DEFAULT_PHRASE_MAX_PAUSE_SEC,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS_PER_CALL,
) -> TranslationResult:
    """Translate clip ``title``, ``hook_banner``, and timed phrases via structured LLM output."""
    canonical_lang = normalize_target_language(target_language)

    if words is not None:
        source_words = list(words)
    elif clip.translated_language is not None and clip.original_words:
        source_words = list(clip.original_words)
    else:
        source_words = list(clip.words)

    if clip.translated_language is not None and clip.original_title is not None:
        source_title = clip.original_title
    else:
        source_title = clip.title

    if clip.translated_language is not None and clip.original_hook_banner is not None:
        source_hook = clip.original_hook_banner
    else:
        source_hook = clip.hook_banner or clip.hook_line

    phrases = group_words_into_phrases(
        source_words,
        max_words=max_words_per_phrase,
        max_pause_sec=max_pause_sec,
    )
    phrase_texts = [" ".join(tok.word for tok in group) for group in phrases]

    cfg_resolved: AppSettings | None = None
    effective_mode: ApiMode | None = None
    if provider is not None:
        active_provider = provider
    elif api_mode is not None:
        effective_mode = normalize_api_mode(api_mode)
        cfg_resolved = _coerce_settings(config)
        active_provider = resolve_llm_provider(
            cfg_resolved,
            api_mode=effective_mode,
            prefer_gemini_for_hinglish=(canonical_lang == "Hinglish"),
        )
    else:
        active_provider = get_llm_provider(config)

    batches = _split_phrase_batches(
        phrase_texts,
        target_language=canonical_lang,
        title=source_title,
        hook_banner=source_hook,
        max_input_tokens=max_input_tokens,
    )

    def _run_batches(llm: LLMProvider) -> tuple[str, str, dict[int, str]]:
        out_title = source_title
        out_hook = source_hook
        out_map: dict[int, str] = {}

        for batch_offset, batch_texts in batches:
            sys_p, usr_p = _build_translation_prompts(
                target_language=canonical_lang,
                title=source_title if batch_offset == 0 else "",
                hook_banner=source_hook if batch_offset == 0 else "",
                phrase_texts=batch_texts,
            )
            output = llm.generate_structured(
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=TranslationBatchOutput,
            )

            if batch_offset == 0:
                if output.title.strip():
                    out_title = " ".join(output.title.split())
                if output.hook_banner.strip():
                    out_hook = " ".join(output.hook_banner.split())

            if batch_texts:
                local_map: dict[int, str] = {}
                for item in output.phrases:
                    cleaned_item = " ".join(item.translated_text.split())
                    if 0 <= item.phrase_index < len(batch_texts) and cleaned_item:
                        local_map[item.phrase_index] = cleaned_item

                if (
                    len(local_map) < len(batch_texts)
                    and len(output.phrases) == len(batch_texts)
                ):
                    for idx, item in enumerate(output.phrases):
                        cleaned_item = " ".join(item.translated_text.split())
                        if idx not in local_map and cleaned_item:
                            local_map[idx] = cleaned_item

                for local_idx, orig_text in enumerate(batch_texts):
                    out_map[batch_offset + local_idx] = local_map.get(local_idx, orig_text)

        return out_title, out_hook, out_map

    try:
        translated_title, translated_hook, translated_phrase_map = _run_batches(active_provider)
    except LLMProviderError:
        if (
            provider is None
            and effective_mode == "both"
            and active_provider.provider_name == "groq"
            and cfg_resolved is not None
            and cfg_resolved.gemini_api_key.strip()
        ):
            gemini_retry = resolve_llm_provider(cfg_resolved, api_mode="gemini")
            translated_title, translated_hook, translated_phrase_map = _run_batches(gemini_retry)
        else:
            raise

    translated_words: list[WordToken] = []
    min_start = 0.0
    for idx, orig_group in enumerate(phrases):
        p_start = orig_group[0].start
        p_end = max(tok.end for tok in orig_group)
        p_text = translated_phrase_map.get(idx, " ".join(tok.word for tok in orig_group))
        distributed = distribute_phrase_timestamps(
            p_text,
            p_start,
            p_end,
            min_start=min_start,
        )
        if not distributed:
            fallback_text = " ".join(tok.word for tok in orig_group)
            distributed = distribute_phrase_timestamps(
                fallback_text,
                p_start,
                p_end,
                min_start=min_start,
            )
        if distributed:
            translated_words.extend(distributed)
            min_start = distributed[-1].end

    transcript_text = " ".join(tok.word for tok in translated_words)
    if not transcript_text and clip.transcript_text:
        transcript_text = clip.transcript_text

    return TranslationResult(
        target_language=canonical_lang,
        title=translated_title,
        hook_banner=translated_hook,
        words=translated_words,
        transcript_text=transcript_text,
        phrases_translated=len(phrases),
    )


def apply_translation_to_clip(
    clip: ClipCandidate,
    translation: TranslationResult,
) -> ClipCandidate:
    """Immutably apply ``translation`` onto ``clip``, preserving originals for 1-click revert."""
    if clip.translated_language is None:
        orig_words = list(clip.words)
        orig_title = clip.title
        orig_hook = clip.hook_banner or clip.hook_line
    else:
        orig_words = list(clip.original_words) if clip.original_words else list(clip.words)
        orig_title = clip.original_title if clip.original_title is not None else clip.title
        orig_hook = (
            clip.original_hook_banner
            if clip.original_hook_banner is not None
            else (clip.hook_banner or clip.hook_line)
        )

    updates: dict[str, Any] = {
        "words": list(translation.words),
        "transcript_text": translation.transcript_text,
        "title": translation.title,
        "hook_banner": translation.hook_banner,
        "hook_line": translation.hook_banner,
        "translated_language": translation.target_language,
        "original_words": orig_words,
        "original_title": orig_title,
        "original_hook_banner": orig_hook,
    }
    return clip.model_copy(update=updates)


def revert_clip_translation(clip: ClipCandidate) -> ClipCandidate:
    """Immutably revert a translated ``ClipCandidate`` back to its original language."""
    if clip.translated_language is None:
        return clip

    restored_words = list(clip.original_words) if clip.original_words else list(clip.words)
    restored_title = clip.original_title if clip.original_title is not None else clip.title
    restored_hook = (
        clip.original_hook_banner
        if clip.original_hook_banner is not None
        else (clip.hook_banner or clip.hook_line)
    )
    restored_text = " ".join(tok.word for tok in restored_words)

    return clip.model_copy(
        update={
            "words": restored_words,
            "transcript_text": restored_text,
            "title": restored_title,
            "hook_banner": restored_hook,
            "hook_line": restored_hook,
            "translated_language": None,
            "original_words": [],
            "original_title": None,
            "original_hook_banner": None,
        }
    )


def _build_hinglish_prompts(phrase_texts: Sequence[str]) -> tuple[str, str]:
    system_prompt = (
        "You convert spoken transcripts into natural Romanized Hinglish.\n"
        f"{_language_style_guidance('Hinglish')}\n"
        "Rules:\n"
        "- Preserve English words in English and transliterate Hindi/Urdu words into clean "
        "Roman/Latin spelling.\n"
        "- Never translate English concepts unnecessarily or output Devanagari/non-Latin script.\n"
        "- Preserve exact 0-based `phrase_index` values matching the input list order."
    )
    lines = ["Convert each indexed phrase into Romanized Hinglish:", "Phrases:"]
    for idx, text in enumerate(phrase_texts):
        lines.append(f"{idx}: {text}")
    return system_prompt, "\n".join(lines)


def _split_hinglish_batches(
    phrase_texts: Sequence[str],
    *,
    max_input_tokens: int,
) -> list[tuple[int, list[str]]]:
    if not phrase_texts:
        return []

    batches: list[tuple[int, list[str]]] = []
    start_idx = 0
    total = len(phrase_texts)

    while start_idx < total:
        end_idx = start_idx + 1
        while end_idx < total:
            candidate = list(phrase_texts[start_idx : end_idx + 1])
            sys_p, usr_p = _build_hinglish_prompts(candidate)
            tokens = estimate_messages_tokens(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
            )
            if tokens > max_input_tokens:
                break
            end_idx += 1

        batches.append((start_idx, list(phrase_texts[start_idx:end_idx])))
        start_idx = end_idx

    return batches


def transliterate_transcript_to_hinglish(
    transcript: Transcript,
    *,
    provider: LLMProvider,
    max_words_per_phrase: int = DEFAULT_PHRASE_MAX_WORDS,
    max_pause_sec: float = DEFAULT_PHRASE_MAX_PAUSE_SEC,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS_PER_CALL,
) -> Transcript:
    """Convert a ``Transcript`` to Romanized Hinglish while preserving word/phrase timing."""
    if not transcript.words:
        return transcript

    phrases = group_words_into_phrases(
        transcript.words,
        max_words=max_words_per_phrase,
        max_pause_sec=max_pause_sec,
    )
    phrase_texts = [" ".join(tok.word for tok in group) for group in phrases]
    batches = _split_hinglish_batches(phrase_texts, max_input_tokens=max_input_tokens)

    converted_map: dict[int, str] = {}
    for batch_offset, batch_texts in batches:
        sys_p, usr_p = _build_hinglish_prompts(batch_texts)
        output = provider.generate_structured(
            system_prompt=sys_p,
            user_prompt=usr_p,
            response_model=HinglishTranscriptBatch,
        )
        local_map: dict[int, str] = {}
        for item in output.phrases:
            cleaned_item = " ".join(item.translated_text.split())
            if 0 <= item.phrase_index < len(batch_texts) and cleaned_item:
                local_map[item.phrase_index] = cleaned_item

        if len(local_map) < len(batch_texts) and len(output.phrases) == len(batch_texts):
            for idx, item in enumerate(output.phrases):
                cleaned_item = " ".join(item.translated_text.split())
                if idx not in local_map and cleaned_item:
                    local_map[idx] = cleaned_item

        for local_idx, orig_text in enumerate(batch_texts):
            converted_map[batch_offset + local_idx] = local_map.get(local_idx, orig_text)

    hinglish_words: list[WordToken] = []
    segments: list[TranscriptSegment] = []
    min_start = 0.0
    for idx, orig_group in enumerate(phrases):
        p_start = orig_group[0].start
        p_end = max(tok.end for tok in orig_group)
        p_text = converted_map.get(idx, " ".join(tok.word for tok in orig_group))
        distributed = distribute_phrase_timestamps(p_text, p_start, p_end, min_start=min_start)
        if not distributed:
            fallback_text = " ".join(tok.word for tok in orig_group)
            distributed = distribute_phrase_timestamps(
                fallback_text, p_start, p_end, min_start=min_start
            )
        if distributed:
            hinglish_words.extend(distributed)
            min_start = distributed[-1].end
            segments.append(
                TranscriptSegment(
                    id=len(segments),
                    start=distributed[0].start,
                    end=max(tok.end for tok in distributed),
                    text=" ".join(tok.word for tok in distributed),
                    words=distributed,
                )
            )

    merged_text = " ".join(tok.word for tok in hinglish_words)
    return transcript.model_copy(
        update={
            "language": "hinglish",
            "words": hinglish_words,
            "segments": segments,
            "text": merged_text or transcript.text,
        }
    )


__all__ = [
    "DEFAULT_MAX_INPUT_TOKENS_PER_CALL",
    "DEFAULT_PHRASE_MAX_PAUSE_SEC",
    "DEFAULT_PHRASE_MAX_WORDS",
    "HinglishTranscriptBatch",
    "LANGUAGE_WHISPER_CODES",
    "SUPPORTED_LANGUAGES",
    "TranslatedPhraseItem",
    "TranslationBatchOutput",
    "TranslationError",
    "TranslationResult",
    "apply_translation_to_clip",
    "distribute_phrase_timestamps",
    "group_words_into_phrases",
    "normalize_target_language",
    "revert_clip_translation",
    "translate_clip",
    "transliterate_transcript_to_hinglish",
]
