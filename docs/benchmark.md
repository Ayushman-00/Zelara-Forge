# Zelara Forge 30s 1080p Benchmark Report

Generated: 2026-12-04 13:28:25 UTC  
Command: `.venv\Scripts\python.exe scripts/benchmark_30s.py`

## Test Environment

| Metric | Value |
| --- | --- |
| OS | Windows 11 (10.0.26200) |
| Architecture | AMD64 |
| Python | 3.13.1 |
| FFmpeg | `ffmpeg version 8.1-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers` |
| CPU Cores | 6 physical / 12 logical |
| System RAM | 15.31 GB |
| Synthetic Input | 1920x1080 @ 30fps, 30.0s, H.264 + AAC (2x 0.85s silence gaps) |
| Brand Kit / Features | `spotlight` preset, jump-cuts, `sendcmd` crop, `.ass` word-pop captions + 2.5s hook banner |
| FFmpeg Filter Thread Cap | `render.filter_threads: 2` (`-filter_threads 2 -filter_complex_threads 2` on hardware encode) |

## Hardware Encoder Probe (`src.hw_encoder.probe_h264_encoder`)

| Candidate (Priority Order) | 1-Frame Null-Mux Probe |
| --- | --- |
| `h264_nvenc` | Available |
| `h264_qsv` | Unavailable |
| `h264_amf` | Available |
| `h264_videotoolbox` | Unavailable |

- **Selected Encoder**: `h264_nvenc` (`is_hardware=True`)
- **FFmpeg Video Args**: `-c:v h264_nvenc -pix_fmt yuv420p -movflags +faststart`

## Pipeline Stage Performance

| Stage | Wall Time (s) | Mean CPU (%) | Peak CPU (%) | Peak RSS (MB) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `vision_probe` (320px @ 2.5 FPS + MediaPipe) | 0.860 | 65.1% | 100.0% | 268.2 | 320x180, 75 frames, 1 shot(s) |
| `reframer` (`build_layout_plan`) | 0.001 | 9.5% | 9.5% | 118.8 | Mode `single_crop`, 1 keyframe(s) |
| `renderer` (Single-Pass FFmpeg) | 10.895 | 32.4% | 91.8% | 982.5 | Encoder `h264_nvenc`, `-filter_complex_script` |
| **Total** | **11.755** | **34.7%** | **100.0%** | **982.5** | **2.55x realtime** for 30s 1080p clip |

## Low-CPU Baseline Comparison (`-filter_threads 2` Impact)

| Run | Filter Thread Cap | Encoder | Total Wall (s) | Speed | Weighted Mean CPU (%) | Peak CPU (%) | Peak RSS (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prior Baseline | Uncapped | Hardware H.264 | — | — | 56.4% | — | — |
| Step 1 Baseline (`#3`) | Uncapped | `h264_nvenc` | 10.107 | 2.97x realtime | 60.3% | 100.0% | 991.5 |
| **Current Verified (`render.filter_threads: 2`)** | **`2` (`-filter_threads 2 -filter_complex_threads 2`)** | **`h264_nvenc`** | **11.755** | **2.55x realtime** | **34.7%** | **100.0%** | **982.5** |

- **Mean CPU Reduction vs Prior Baseline (`56.4%`)**: **-21.7 percentage points** (**-38.5% relative**).
- **Mean CPU Reduction vs Step 1 Uncapped Baseline (`60.3%`)**: **-25.6 percentage points** (**-42.5% relative**), keeping the single-pass `renderer` stage at **32.4% mean CPU** (91.8% peak) while preserving **2.55x realtime** throughput and lowering peak RSS to **982.5 MB**.

## Output MP4 Verification (`ffprobe`)

| Metric | Value |
| --- | --- |
| Hardware Encoder | `h264_nvenc` |
| Resolution | `1080x1920` |
| Codecs | `h264` + `aac` @ 48000 Hz |
| Rendered Duration (post-jump-cut) | `27.37s` |
| A/V Sync Delta | `5.7 ms` |
| Output File Size | `7.75 MB` (8129004 bytes) |
