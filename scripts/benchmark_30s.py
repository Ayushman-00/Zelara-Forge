"""30-second 1080p single-pass pipeline benchmark script.

Generates a synthetic 1920x1080 @ 30fps 30.0s H.264/AAC source video with two
silence gaps, runs hardware encoder probing, 320px @ 2.5 FPS MediaPipe vision
probing, reframing, and single-pass FFmpeg rendering (``spotlight`` preset,
jump-cuts, ``sendcmd`` crop, ``.ass`` word-pop captions + hook banner, and
broadcast audio mastering), then prints a Markdown performance report table.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ass_builder import load_brand_preset  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.contracts import ClipCandidate, RenderRequest, WordToken  # noqa: E402
from src.ffmpeg_utils import resolve_ffmpeg_binary, resolve_ffprobe_binary  # noqa: E402
from src.hw_encoder import (  # noqa: E402
    HARDWARE_ENCODER_ORDER,
    is_encoder_usable,
    probe_h264_encoder,
)
from src.reframer import build_layout_plan  # noqa: E402
from src.renderer import render_clip  # noqa: E402
from src.vision_probe import probe_video_vision  # noqa: E402

T = TypeVar("T")


@dataclass(frozen=True)
class StageMetrics:
    """Measured wall-clock, CPU %, and peak RSS memory for one benchmark stage."""

    name: str
    wall_sec: float
    mean_cpu_pct: float
    median_cpu_pct: float
    peak_cpu_pct: float
    peak_rss_mb: float
    samples: int
    notes: str = ""


class _ResourceSampler:
    """Background CPU% and process-tree RSS sampler during a stage."""

    def __init__(self, interval_sec: float = 0.1) -> None:
        self._interval_sec = interval_sec
        self._stop = threading.Event()
        self._proc = psutil.Process(os.getpid())
        self._cpu_samples: list[float] = []
        self._rss_bytes_samples: list[int] = []
        self._thread: threading.Thread | None = None

    def _sample_tree_rss_bytes(self) -> int:
        total_rss = 0
        try:
            total_rss += int(self._proc.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0
        try:
            children = self._proc.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            children = []
        for child in children:
            try:
                total_rss += int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total_rss

    def _run(self) -> None:
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            cpu = float(psutil.cpu_percent(interval=self._interval_sec))
            self._cpu_samples.append(cpu)
            self._rss_bytes_samples.append(self._sample_tree_rss_bytes())

    def __enter__(self) -> _ResourceSampler:
        self._rss_bytes_samples.append(self._sample_tree_rss_bytes())
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._cpu_samples:
            self._cpu_samples.append(float(psutil.cpu_percent(interval=None)))
        self._rss_bytes_samples.append(self._sample_tree_rss_bytes())

    @property
    def cpu_samples(self) -> list[float]:
        return list(self._cpu_samples)

    @property
    def peak_rss_mb(self) -> float:
        peak = max(self._rss_bytes_samples) if self._rss_bytes_samples else 0
        return peak / (1024 * 1024)


def _measure_stage(
    name: str,
    fn: Callable[[], T],
    *,
    notes_fn: Callable[[T], str] | None = None,
) -> tuple[T, StageMetrics]:
    with _ResourceSampler() as sampler:
        t0 = time.perf_counter()
        result = fn()
        wall_sec = max(0.0, time.perf_counter() - t0)

    cpus = sampler.cpu_samples or [0.0]
    notes = notes_fn(result) if notes_fn is not None else ""
    metrics = StageMetrics(
        name=name,
        wall_sec=wall_sec,
        mean_cpu_pct=statistics.fmean(cpus),
        median_cpu_pct=statistics.median(cpus),
        peak_cpu_pct=max(cpus),
        peak_rss_mb=sampler.peak_rss_mb,
        samples=len(cpus),
        notes=notes,
    )
    return result, metrics


def _generate_30s_1080p_synthetic(out_path: Path, *, duration_sec: float = 30.0) -> Path:
    """Create a 1920x1080 @ 30fps H.264/AAC MP4 with two 0.85s silence gaps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()

    # Segment layout summing to 30.0s (scaled proportionally if custom duration):
    # [0.0-9.0] tone | [9.0-9.85] silence | [9.85-19.5] tone | [19.5-20.35] gap | [20.35-30.0] tone
    scale = duration_sec / 30.0
    d_a = 9.0 * scale
    d_g1 = 0.85 * scale
    d_b = 9.65 * scale
    d_g2 = 0.85 * scale
    d_c = max(0.5, duration_sec - (d_a + d_g1 + d_b + d_g2))

    audio_fc = (
        f"sine=f=440:r=48000:d={d_a:.3f},aformat=channel_layouts=stereo[a0];"
        f"anullsrc=r=48000:cl=stereo:d={d_g1:.3f}[s1];"
        f"sine=f=554:r=48000:d={d_b:.3f},aformat=channel_layouts=stereo[a1];"
        f"anullsrc=r=48000:cl=stereo:d={d_g2:.3f}[s2];"
        f"sine=f=659:r=48000:d={d_c:.3f},aformat=channel_layouts=stereo[a2];"
        "[a0][s1][a1][s2][a2]concat=n=5:v=0:a=1[out0]"
    )

    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=1920x1080:rate=30:duration={duration_sec:.3f}",
        "-f",
        "lavfi",
        "-i",
        audio_fc,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-t",
        f"{duration_sec:.3f}",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Synthetic 1080p clip generation failed: {proc.stderr}")
    return out_path


def _build_synthetic_words(duration_sec: float = 30.0) -> list[WordToken]:
    """Generate source-time word tokens avoiding the two silence gaps."""
    scale = duration_sec / 30.0
    active_spans = [
        (0.25 * scale, 8.85 * scale),
        (10.0 * scale, 19.35 * scale),
        (20.5 * scale, (duration_sec - 0.25) if duration_sec > 1.0 else duration_sec),
    ]
    vocab = [
        "Most",
        "creators",
        "miss",
        "this",
        "single",
        "workflow",
        "trick",
        "that",
        "cuts",
        "editing",
        "time",
        "in",
        "half",
        "every",
        "single",
        "week",
    ]
    words: list[WordToken] = []
    idx = 0
    for span_start, span_end in active_spans:
        cursor = span_start
        while cursor + 0.38 <= span_end:
            token_text = vocab[idx % len(vocab)]
            words.append(
                WordToken(
                    word=token_text,
                    start=round(cursor, 3),
                    end=round(cursor + 0.34, 3),
                )
            )
            cursor += 0.42
            idx += 1
    return words


def _ffprobe_output(path: Path) -> dict[str, Any]:
    ffprobe = resolve_ffprobe_binary()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,duration:format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)


def run_benchmark(*, duration_sec: float = 30.0, preset: str = "spotlight") -> str:
    """Execute the 30s 1080p single-pass benchmark and return a Markdown report."""
    settings = load_settings()
    ffmpeg_bin = resolve_ffmpeg_binary()
    hw_probe_results = {
        codec: is_encoder_usable(codec, ffmpeg_bin=ffmpeg_bin)
        for codec in HARDWARE_ENCODER_ORDER
    }
    encoder = probe_h264_encoder(
        ffmpeg_bin=ffmpeg_bin,
        render_config=settings.render,
        settings=settings,
    )

    with tempfile.TemporaryDirectory(prefix="zelara_forge_bench_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        src_mp4 = _generate_30s_1080p_synthetic(
            tmp_dir / "synthetic_1080p_30s.mp4", duration_sec=duration_sec
        )
        words = _build_synthetic_words(duration_sec=duration_sec)
        clip = ClipCandidate(
            clip_id="bench-30s",
            start=0.0,
            end=duration_sec,
            hook_banner="STOP EDITING SO SLOW",
            emphasis_words=["creators", "workflow", "half"],
            words=words,
        )
        kit = load_brand_preset(preset)
        out_mp4 = tmp_dir / "rendered_short.mp4"

        vision_res, m_vision = _measure_stage(
            "`vision_probe` (320px @ 2.5 FPS + MediaPipe)",
            lambda: probe_video_vision(
                src_mp4,
                tracking_config=settings.tracking,
                settings=settings,
            ),
            notes_fn=lambda r: f"{r.pipe_width}x{r.pipe_height}, {len(r.frames)} frames, "
            f"{len(r.shots)} shot(s)",
        )

        layout_plan, m_reframe = _measure_stage(
            "`reframer` (`build_layout_plan`)",
            lambda: build_layout_plan(
                vision_res,
                clip_id=clip.clip_id,
                tracking_config=settings.tracking,
                render_config=settings.render,
                settings=settings,
                start_sec=clip.start,
                end_sec=clip.end,
            ),
            notes_fn=lambda p: f"Mode `{p.layout_mode}`, {len(p.keyframes)} keyframe(s)",
        )

        request = RenderRequest(
            job_id="bench-30s",
            source_path=str(src_mp4),
            clip=clip,
            words=words,
            layout_plan=layout_plan,
            brand_kit=kit,
            output_path=str(out_mp4),
            fps=settings.render.fps,
        )

        render_res, m_render = _measure_stage(
            "`renderer` (Single-Pass FFmpeg)",
            lambda: render_clip(
                request,
                settings=settings,
                encoder=encoder,
                work_dir=tmp_dir / "render_work",
            ),
            notes_fn=lambda r: f"Encoder `{r.encoder_used}`, `-filter_complex_script`",
        )

        probe = _ffprobe_output(out_mp4)

    streams = probe.get("streams", [])
    v_stream = next(s for s in streams if s.get("codec_type") == "video")
    a_stream = next(s for s in streams if s.get("codec_type") == "audio")
    v_dur = float(v_stream["duration"])
    a_dur = float(a_stream["duration"])
    av_delta_ms = abs(v_dur - a_dur) * 1000.0
    out_mb = render_res.file_size_bytes / (1024 * 1024)

    stages = [m_vision, m_reframe, m_render]
    total_wall = sum(s.wall_sec for s in stages)
    all_samples = sum(s.samples for s in stages)
    weighted_mean_cpu = (
        sum(s.mean_cpu_pct * s.samples for s in stages) / all_samples if all_samples else 0.0
    )
    peak_cpu = max(s.peak_cpu_pct for s in stages)
    peak_rss_mb = max(s.peak_rss_mb for s in stages)
    realtime_speed = duration_sec / total_wall if total_wall > 0 else 0.0

    ffmpeg_ver = subprocess.run(
        [ffmpeg_bin, "-version"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()[0]
    ram_gb = psutil.virtual_memory().total / (1024**3)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Zelara Forge 30s 1080p Benchmark Report",
        "",
        f"Generated: {now_utc}",
        "",
        "## Test Environment",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| OS | {platform.system()} {platform.release()} ({platform.version()}) |",
        f"| Architecture | {platform.machine()} |",
        f"| Python | {platform.python_version()} |",
        f"| FFmpeg | `{ffmpeg_ver}` |",
        f"| CPU Cores | {psutil.cpu_count(logical=False)} physical / "
        f"{psutil.cpu_count(logical=True)} logical |",
        f"| System RAM | {ram_gb:.2f} GB |",
        f"| Synthetic Input | 1920x1080 @ 30fps, {duration_sec:.1f}s, H.264 + AAC "
        "(2x 0.85s silence gaps) |",
        f"| Brand Kit / Features | `{preset}` preset, jump-cuts, `sendcmd` crop, "
        "`.ass` word-pop captions + 2.5s hook banner |",
        "",
        "## Hardware Encoder Probe (`src.hw_encoder.probe_h264_encoder`)",
        "",
        "| Candidate (Priority Order) | 1-Frame Null-Mux Probe |",
        "| --- | --- |",
    ]
    for codec in HARDWARE_ENCODER_ORDER:
        status = "Available" if hw_probe_results.get(codec) else "Unavailable"
        lines.append(f"| `{codec}` | {status} |")

    lines.extend(
        [
            "",
            f"- **Selected Encoder**: `{encoder.codec}` (`is_hardware={encoder.is_hardware}`)",
            f"- **FFmpeg Video Args**: `{' '.join(encoder.output_args)}`",
            "",
            "## Pipeline Stage Performance",
            "",
            "| Stage | Wall Time (s) | Mean CPU (%) | Peak CPU (%) | Peak RSS (MB) | Notes |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for st in stages:
        lines.append(
            f"| {st.name} | {st.wall_sec:.3f} | {st.mean_cpu_pct:.1f}% | "
            f"{st.peak_cpu_pct:.1f}% | {st.peak_rss_mb:.1f} | {st.notes} |"
        )
    lines.extend(
        [
            f"| **Total** | **{total_wall:.3f}** | **{weighted_mean_cpu:.1f}%** | "
            f"**{peak_cpu:.1f}%** | **{peak_rss_mb:.1f}** | "
            f"**{realtime_speed:.2f}x realtime** for {duration_sec:.0f}s 1080p clip |",
            "",
            "## Output MP4 Verification (`ffprobe`)",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Hardware Encoder | `{render_res.encoder_used}` |",
            f"| Resolution | `{v_stream['width']}x{v_stream['height']}` |",
            f"| Codecs | `{v_stream['codec_name']}` + `{a_stream['codec_name']}` "
            f"@ {a_stream['sample_rate']} Hz |",
            f"| Rendered Duration (post-jump-cut) | `{render_res.duration_sec:.2f}s` |",
            f"| A/V Sync Delta | `{av_delta_ms:.1f} ms` |",
            f"| Output File Size | `{out_mb:.2f} MB` ({render_res.file_size_bytes} bytes) |",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark a 30s 1080p synthetic clip through the single-pass pipeline."
    )
    parser.add_argument("--duration", type=float, default=30.0, help="Clip duration in seconds.")
    parser.add_argument("--preset", default="spotlight", help="Brand preset name.")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the generated Markdown benchmark report.",
    )
    args = parser.parse_args(argv)

    report = run_benchmark(duration_sec=args.duration, preset=args.preset)
    print(report)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
