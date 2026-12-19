"""Procedural royalty-free studio micro-SFX WAV synthesizer (pure NumPy + stdlib wave)."""

from __future__ import annotations

import os
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.config import PROJECT_ROOT

SFX_SAMPLE_RATE = 48000
SFX_CHANNELS = 2
SFX_SAMPLE_WIDTH = 2
SFX_MAX_PEAK = 0.85
SFX_TARGET_PEAK = 0.78
DEFAULT_SFX_DIR = PROJECT_ROOT / "assets" / "sfx"
SFX_NAMES: tuple[str, ...] = ("pop", "whoosh", "tick_zoom")


def _apply_smooth_fades(
    audio: np.ndarray,
    sample_rate: int,
    *,
    fade_in_ms: float,
    fade_out_ms: float,
) -> np.ndarray:
    """Apply smooth raised-cosine fade-in and fade-out to eliminate boundary clicks."""
    n_samples = audio.shape[-1]
    out = audio.copy()

    fade_in_n = min(n_samples, max(1, int(round((fade_in_ms / 1000.0) * sample_rate))))
    fade_out_n = min(n_samples, max(1, int(round((fade_out_ms / 1000.0) * sample_rate))))

    in_curve = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_in_n, dtype=np.float64)))
    out_curve = 0.5 * (
        1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_out_n, dtype=np.float64))
    )

    out[:, :fade_in_n] *= in_curve
    out[:, -fade_out_n:] *= out_curve
    out[:, 0] = 0.0
    out[:, -1] = 0.0
    return out


def _normalize_stereo(audio: np.ndarray, target_peak: float = SFX_TARGET_PEAK) -> np.ndarray:
    """Validate finiteness and peak-normalize stereo float samples safely below clipping."""
    if audio.ndim != 2 or audio.shape[0] != SFX_CHANNELS:
        raise ValueError(f"Expected stereo shape (2, N), got {audio.shape}")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Synthesized SFX contains NaN or Inf values.")

    # Remove tiny DC offset before measuring and scaling peak amplitude.
    centered = audio - np.mean(audio, axis=1, keepdims=True)
    centered[:, 0] = 0.0
    centered[:, -1] = 0.0

    peak = float(np.max(np.abs(centered)))
    if peak <= 1e-12:
        return np.zeros_like(centered)

    effective_peak = min(float(target_peak), SFX_MAX_PEAK)
    scaled = centered * (effective_peak / peak)
    return np.clip(scaled, -SFX_MAX_PEAK, SFX_MAX_PEAK)


def _synthesize_pop(sample_rate: int = SFX_SAMPLE_RATE) -> np.ndarray:
    """Synthesize a crisp 200ms damped pitch-drop pop for hook banners."""
    duration_sec = 0.20
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    freq = 115.0 + 425.0 * np.exp(-32.0 * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
    fundamental = np.sin(phase) * np.exp(-18.0 * t)

    overtone_freq = 240.0 + 820.0 * np.exp(-55.0 * t)
    overtone_phase = 2.0 * np.pi * np.cumsum(overtone_freq) / float(sample_rate)
    overtone = 0.28 * np.sin(overtone_phase) * np.exp(-42.0 * t)

    mono = fundamental + overtone
    # Subtle micro-offset between L/R channels for stereo polish without comb artifacts.
    left = mono
    right = np.roll(mono, 8)
    right[:8] = 0.0
    stereo = np.vstack([left, right])
    faded = _apply_smooth_fades(stereo, sample_rate, fade_in_ms=4.0, fade_out_ms=32.0)
    return _normalize_stereo(faded)


def _synthesize_whoosh(sample_rate: int = SFX_SAMPLE_RATE) -> np.ndarray:
    """Synthesize a 320ms FFT-filtered noise sweep for B-roll cutaways."""
    duration_sec = 0.32
    n_samples = int(round(duration_sec * sample_rate))

    rng = np.random.default_rng(202603)
    noise = rng.standard_normal((SFX_CHANNELS, n_samples))

    win_len = 1024
    hop = 256
    window = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sample_rate))

    padded_len = n_samples + win_len
    padded_noise = np.pad(noise, ((0, 0), (win_len // 2, padded_len - n_samples - win_len // 2)))
    out = np.zeros((SFX_CHANNELS, padded_len), dtype=np.float64)
    win_norm = np.zeros(padded_len, dtype=np.float64)

    n_frames = max(1, (padded_len - win_len) // hop + 1)
    for frame_idx in range(n_frames):
        pos = frame_idx * hop
        if pos + win_len > padded_len:
            break
        progress = min(1.0, max(0.0, pos / float(max(1, n_samples))))
        # Sweep bandpass center upward from 280Hz -> 2400Hz then glide back to 950Hz.
        center_hz = 280.0 + 2120.0 * np.sin(np.pi * (progress ** 0.85))
        bandwidth_hz = 0.42 * center_hz + 180.0

        for ch in range(SFX_CHANNELS):
            ch_center = center_hz * (1.04 if ch == 1 else 1.0)
            ch_gain = np.exp(-0.5 * ((freqs - ch_center) / bandwidth_hz) ** 2)
            ch_gain[freqs < 90.0] *= freqs[freqs < 90.0] / 90.0
            segment = padded_noise[ch, pos : pos + win_len] * window
            filtered = np.fft.irfft(np.fft.rfft(segment) * ch_gain, n=win_len)
            out[ch, pos : pos + win_len] += filtered * window

        win_norm[pos : pos + win_len] += window * window

    valid_mask = win_norm > 1e-8
    out[:, valid_mask] /= win_norm[valid_mask]
    trimmed = out[:, win_len // 2 : win_len // 2 + n_samples]

    u = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    envelope = np.sin(np.pi * u) ** 1.25
    shaped = trimmed * envelope[np.newaxis, :]
    faded = _apply_smooth_fades(shaped, sample_rate, fade_in_ms=16.0, fade_out_ms=48.0)
    return _normalize_stereo(faded)


def _synthesize_tick_zoom(sample_rate: int = SFX_SAMPLE_RATE) -> np.ndarray:
    """Synthesize a crisp 220ms soft sub-thump for punch-in zoom emphasis."""
    duration_sec = 0.22
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    sub_freq = 48.0 + 120.0 * np.exp(-26.0 * t)
    sub_phase = 2.0 * np.pi * np.cumsum(sub_freq) / float(sample_rate)
    sub_body = np.sin(sub_phase) * np.exp(-14.5 * t)

    transient_phase = 2.0 * np.pi * (330.0 * t)
    transient = 0.22 * np.sin(transient_phase) * np.exp(-85.0 * t)

    mono = sub_body + transient
    left = mono
    right = np.roll(mono, 5)
    right[:5] = 0.0
    stereo = np.vstack([left, right])
    faded = _apply_smooth_fades(stereo, sample_rate, fade_in_ms=3.5, fade_out_ms=38.0)
    return _normalize_stereo(faded)


_SYNTH_BUILDERS: dict[str, Callable[[int], np.ndarray]] = {
    "pop": _synthesize_pop,
    "whoosh": _synthesize_whoosh,
    "tick_zoom": _synthesize_tick_zoom,
}


def _write_stereo_wav_atomic(
    dest: Path,
    stereo: np.ndarray,
    sample_rate: int = SFX_SAMPLE_RATE,
) -> None:
    """Write normalized ``(2, N)`` float samples to a 48kHz 16-bit stereo WAV atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.round(np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2")
    interleaved = np.column_stack([pcm[0], pcm[1]]).ravel()

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".wav.tmp", dir=dest.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(SFX_CHANNELS)
            wf.setsampwidth(SFX_SAMPLE_WIDTH)
            wf.setframerate(sample_rate)
            wf.writeframes(interleaved.tobytes())
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def ensure_sfx_pack(sfx_dir: Path | str | None = None) -> dict[str, Path]:
    """Ensure ``pop.wav``, ``whoosh.wav``, and ``tick_zoom.wav`` exist in ``sfx_dir``.

    Generates any missing WAVs on demand using pure NumPy + stdlib ``wave`` and
    returns ``{sfx_name: resolved_path}``.
    """
    target_dir = Path(sfx_dir) if sfx_dir is not None else DEFAULT_SFX_DIR
    if not target_dir.is_absolute():
        target_dir = (PROJECT_ROOT / target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    resolved: dict[str, Path] = {}
    for name in SFX_NAMES:
        dest = target_dir / f"{name}.wav"
        if not dest.is_file() or dest.stat().st_size <= 44:
            samples = _SYNTH_BUILDERS[name](SFX_SAMPLE_RATE)
            _write_stereo_wav_atomic(dest, samples, SFX_SAMPLE_RATE)
        resolved[name] = dest.resolve()
    return resolved


__all__ = [
    "DEFAULT_SFX_DIR",
    "SFX_CHANNELS",
    "SFX_MAX_PEAK",
    "SFX_NAMES",
    "SFX_SAMPLE_RATE",
    "SFX_SAMPLE_WIDTH",
    "ensure_sfx_pack",
]
