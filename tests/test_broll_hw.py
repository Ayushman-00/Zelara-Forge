"""Tests for Pexels B-roll resolution/caching and hardware H.264 encoder probing."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from src.broll import (
    PEXELS_VIDEO_SEARCH_URL,
    PexelsVideoAsset,
    download_broll_asset,
    resolve_broll_cues,
    search_pexels_videos,
)
from src.config import AppSettings, BRollConfig, RenderConfig, load_settings
from src.contracts import BRollCue
from src.ffmpeg_utils import resolve_ffmpeg_binary
from src.hw_encoder import (
    HARDWARE_ENCODER_ORDER,
    EncoderSelection,
    is_encoder_usable,
    probe_h264_encoder,
)


def test_broll_config_defaults_yaml_and_immutability() -> None:
    settings = load_settings()
    assert isinstance(settings.broll, BRollConfig)
    assert settings.broll.enabled is True
    assert settings.broll.orientation == "portrait"
    assert settings.broll.cache_dir == Path("downloads/broll")
    assert settings.broll.max_cues_per_clip == 2
    assert settings.broll.min_duration_sec == 2.0
    assert settings.broll.max_duration_sec == 5.0
    assert settings.broll.default_opacity == 1.0
    assert settings.broll.per_page == 5
    assert settings.broll.timeout_sec == 15.0

    with pytest.raises(ValidationError):
        settings.broll.enabled = False  # type: ignore[misc]

    with pytest.raises(ValidationError):
        BRollConfig(per_page=0)

    with pytest.raises(ValidationError):
        BRollConfig(default_opacity=1.5)


def test_broll_noop_when_disabled_or_api_key_missing_makes_zero_http_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[httpx.Request] = []

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError(f"Unexpected HTTP call: {request.method} {request.url}")

    cues = [BRollCue(start=1.0, end=4.0, query="city skyline")]
    with httpx.Client(transport=httpx.MockTransport(fail_if_called)) as client:
        # 1. Disabled config with a key still performs zero HTTP calls.
        disabled_cfg = BRollConfig(enabled=False, cache_dir=tmp_path)
        assert (
            search_pexels_videos(
                "city skyline",
                api_key="valid-key",
                broll_config=disabled_cfg,
                client=client,
            )
            == []
        )
        assert (
            resolve_broll_cues(
                cues,
                api_key="valid-key",
                broll_config=disabled_cfg,
                client=client,
            )
            == []
        )

        # 2. Unset PEXELS_API_KEY env & settings returns [] with zero HTTP calls.
        monkeypatch.delenv("PEXELS_API_KEY", raising=False)
        enabled_cfg = BRollConfig(enabled=True, cache_dir=tmp_path)
        assert search_pexels_videos("city skyline", broll_config=enabled_cfg, client=client) == []
        assert resolve_broll_cues(cues, broll_config=enabled_cfg, client=client) == []

        # 3. Explicit empty api_key / empty settings.pexels_api_key returns [] even if env set.
        monkeypatch.setenv("PEXELS_API_KEY", "env-key-should-not-bypass-explicit-empty")
        assert (
            resolve_broll_cues(cues, api_key="", broll_config=enabled_cfg, client=client) == []
        )
        empty_settings = AppSettings(pexels_api_key="", broll=enabled_cfg)
        assert resolve_broll_cues(cues, settings=empty_settings, client=client) == []

    assert calls == []


def test_pexels_portrait_selection_caching_and_frozen_cue_model_copy(
    tmp_path: Path,
) -> None:
    search_requests: list[httpx.Request] = []
    download_requests: list[httpx.Request] = []
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42mock-portrait-broll"

    selected_url = "https://cdn.example.com/videos/4242-1080p.mp4"
    payload = {
        "page": 1,
        "per_page": 5,
        "videos": [
            {
                "id": 4242,
                "duration": 8,
                "url": "https://www.pexels.com/video/4242/",
                "video_files": [
                    {
                        "id": 1,
                        "quality": "hd",
                        "file_type": "video/mp4",
                        "width": 1920,
                        "height": 1080,
                        "link": "https://cdn.example.com/videos/4242-landscape.mp4",
                    },
                    {
                        "id": 2,
                        "quality": "hd",
                        "file_type": "video/webm",
                        "width": 1080,
                        "height": 1920,
                        "link": "https://cdn.example.com/videos/4242-portrait.webm",
                    },
                    {
                        "id": 3,
                        "quality": "sd",
                        "file_type": "video/mp4",
                        "width": 540,
                        "height": 960,
                        "link": "https://cdn.example.com/videos/4242-540p.mp4",
                    },
                    {
                        "id": 4,
                        "quality": "uhd",
                        "file_type": "video/mp4",
                        "width": 2160,
                        "height": 3840,
                        "link": "https://cdn.example.com/videos/4242-4k.mp4",
                    },
                    {
                        "id": 5,
                        "quality": "hd",
                        "file_type": "video/mp4",
                        "width": 720,
                        "height": 1280,
                        "link": "https://cdn.example.com/videos/4242-720p.mp4",
                    },
                    {
                        "id": 6,
                        "quality": "hd",
                        "file_type": "video/mp4",
                        "width": 1080,
                        "height": 1920,
                        "link": selected_url,
                    },
                ],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(PEXELS_VIDEO_SEARCH_URL):
            search_requests.append(request)
            assert request.headers.get("Authorization") == "test-pexels-key"
            assert request.url.params.get("orientation") == "portrait"
            assert request.url.params.get("per_page") == "5"
            assert request.url.params.get("query") == "rocket launch"
            return httpx.Response(200, json=payload)
        if str(request.url) == selected_url:
            download_requests.append(request)
            return httpx.Response(200, content=mp4_bytes)
        return httpx.Response(404, content=b"unexpected url")

    cache_dir = tmp_path / "broll_cache"
    cfg = BRollConfig(cache_dir=cache_dir, orientation="portrait", per_page=5)
    original_cue = BRollCue(start=2.0, end=5.0, query="  rocket   launch ")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first_resolved = resolve_broll_cues(
            [original_cue],
            api_key="test-pexels-key",
            broll_config=cfg,
            client=client,
        )
        # Second call should reuse the cached local MP4 without re-downloading.
        second_resolved = resolve_broll_cues(
            [original_cue],
            api_key="test-pexels-key",
            broll_config=cfg,
            client=client,
        )

    assert len(search_requests) == 2
    assert len(download_requests) == 1

    expected_path = cache_dir / "4242.mp4"
    assert expected_path.is_file()
    assert expected_path.read_bytes() == mp4_bytes
    assert list(cache_dir.glob("*.tmp")) == []

    # Original cue remained frozen and unmodified.
    assert original_cue.asset_path is None
    assert original_cue.asset_url is None

    assert len(first_resolved) == 1
    assert len(second_resolved) == 1
    resolved_cue = first_resolved[0]
    assert resolved_cue == second_resolved[0]
    assert resolved_cue.asset_path == str(expected_path)
    assert resolved_cue.asset_url == selected_url
    assert resolved_cue.start == 2.0
    assert resolved_cue.end == 5.0
    assert resolved_cue.query == "  rocket   launch "

    with pytest.raises(ValidationError):
        resolved_cue.asset_path = "mutated.mp4"  # type: ignore[misc]


def test_pexels_portrait_prefers_720p_mp4_over_landscape_and_hashes_string_urls(
    tmp_path: Path,
) -> None:
    url_720 = "https://cdn.example.com/720p-portrait.mp4"
    payload = {
        "videos": [
            {
                "id": 99,
                "video_files": [
                    {
                        "quality": "hd",
                        "file_type": "video/mp4",
                        "width": 1920,
                        "height": 1080,
                        "link": "https://cdn.example.com/1080p-landscape.mp4",
                    },
                    {
                        "quality": "hd",
                        "file_type": "video/mp4",
                        "width": 720,
                        "height": 1280,
                        "link": url_720,
                    },
                ],
            }
        ]
    }
    downloads = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal downloads
        if str(request.url).startswith(PEXELS_VIDEO_SEARCH_URL):
            return httpx.Response(200, json=payload)
        downloads += 1
        return httpx.Response(200, content=b"mp4-content")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assets = search_pexels_videos("coding", api_key="k", client=client)
        assert len(assets) == 1
        assert isinstance(assets[0], PexelsVideoAsset)
        assert assets[0].url == url_720
        assert assets[0].width == 720
        assert assets[0].height == 1280

        # Raw URL downloads hash to <sha256[:16]>.mp4 and skip re-download when non-empty.
        p1 = download_broll_asset(url_720, cache_dir=tmp_path, client=client)
        p2 = download_broll_asset(url_720, cache_dir=tmp_path, client=client)
        expected_hash = hashlib.sha256(url_720.encode("utf-8")).hexdigest()[:16]
        assert p1 == p2 == tmp_path / f"{expected_hash}.mp4"
        assert downloads == 1

        # Zero-byte corrupt cached file triggers fresh atomic download.
        p1.write_bytes(b"")
        p3 = download_broll_asset(url_720, cache_dir=tmp_path, client=client)
        assert p3.read_bytes() == b"mp4-content"
        assert downloads == 2


def test_broll_skips_empty_results_and_http_errors_gracefully(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(PEXELS_VIDEO_SEARCH_URL):
            query = request.url.params.get("query")
            if query == "empty query":
                return httpx.Response(200, json={"videos": []})
            if query == "http error":
                return httpx.Response(500, json={"error": "server error"})
            if query == "bad download":
                return httpx.Response(
                    200,
                    json={
                        "videos": [
                            {
                                "id": 777,
                                "video_files": [
                                    {
                                        "file_type": "video/mp4",
                                        "width": 1080,
                                        "height": 1920,
                                        "link": "https://cdn.example.com/broken.mp4",
                                    }
                                ],
                            }
                        ]
                    },
                )
            if query == "valid ocean":
                return httpx.Response(
                    200,
                    json={
                        "videos": [
                            {
                                "id": 888,
                                "video_files": [
                                    {
                                        "file_type": "video/mp4",
                                        "width": 1080,
                                        "height": 1920,
                                        "link": "https://cdn.example.com/ocean.mp4",
                                    }
                                ],
                            }
                        ]
                    },
                )
        if str(request.url) == "https://cdn.example.com/broken.mp4":
            return httpx.Response(502, content=b"bad gateway")
        if str(request.url) == "https://cdn.example.com/ocean.mp4":
            return httpx.Response(200, content=b"valid-ocean-mp4")
        return httpx.Response(404)

    cues = [
        BRollCue(start=1.0, end=3.0, query="empty query"),
        BRollCue(start=4.0, end=6.0, query="http error"),
        BRollCue(start=7.0, end=9.0, query="bad download"),
        BRollCue(start=10.0, end=13.0, query="valid ocean"),
    ]
    cfg = BRollConfig(cache_dir=tmp_path, max_cues_per_clip=2)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resolved = resolve_broll_cues(cues, api_key="key", broll_config=cfg, client=client)

    assert len(resolved) == 1
    assert resolved[0].query == "valid ocean"
    assert resolved[0].asset_path == str(tmp_path / "888.mp4")
    assert not (tmp_path / "777.mp4").exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_hw_encoder_strict_priority_broken_driver_and_devnull() -> None:
    assert HARDWARE_ENCODER_ORDER == (
        "h264_nvenc",
        "h264_qsv",
        "h264_amf",
        "h264_videotoolbox",
    )

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        assert kwargs.get("check") is False
        assert float(kwargs["timeout"]) > 0  # type: ignore[arg-type]
        assert cmd[-3:] == ["-f", "null", os.devnull]
        if os.devnull != "/dev/null":
            assert "/dev/null" not in cmd

        codec = cmd[cmd.index("-c:v") + 1]
        if codec == "h264_nvenc":
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="no nvenc")
        if codec == "h264_qsv":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=15.0)
        if codec == "h264_amf":
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="unsupported")

    with patch("src.hw_encoder.subprocess.run", side_effect=fake_run):
        selection = probe_h264_encoder(ffmpeg_bin="ffmpeg")

    assert isinstance(selection, EncoderSelection)
    assert selection.codec == "h264_amf"
    assert selection.is_hardware is True
    assert selection.probed_encoders == ["h264_nvenc", "h264_qsv", "h264_amf"]
    assert selection.output_args == [
        "-c:v",
        "h264_amf",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    assert [cmd[cmd.index("-c:v") + 1] for cmd in recorded_cmds] == [
        "h264_nvenc",
        "h264_qsv",
        "h264_amf",
    ]

    with pytest.raises(ValidationError):
        selection.codec = "libx264"  # type: ignore[misc]


def test_hw_encoder_falls_back_to_libx264_with_render_config() -> None:
    probed_order: list[str] = []

    def all_fail(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        assert cmd[-1] == os.devnull
        if os.devnull != "/dev/null":
            assert "/dev/null" not in cmd
        probed_order.append(cmd[cmd.index("-c:v") + 1])
        return SimpleNamespace(returncode=1)

    with patch("src.hw_encoder.subprocess.run", side_effect=all_fail):
        default_sel = probe_h264_encoder(ffmpeg_bin="ffmpeg")
        custom_sel = probe_h264_encoder(
            ffmpeg_bin="ffmpeg",
            render_config=RenderConfig(cpu_preset="fast", crf=19, cpu_threads=8),
        )

    assert probed_order == [*HARDWARE_ENCODER_ORDER, *HARDWARE_ENCODER_ORDER]
    assert default_sel.codec == "libx264"
    assert default_sel.is_hardware is False
    assert default_sel.probed_encoders == list(HARDWARE_ENCODER_ORDER)
    assert default_sel.output_args == [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]

    assert custom_sel.codec == "libx264"
    assert custom_sel.is_hardware is False
    assert custom_sel.output_args == [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-threads",
        "8",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]


def test_hw_encoder_real_ffmpeg_null_mux_probe(tmp_path: Path) -> None:
    ffmpeg_bin = resolve_ffmpeg_binary()

    assert is_encoder_usable("libx264", ffmpeg_bin=ffmpeg_bin) is True
    assert is_encoder_usable("nonexistent_h264_encoder_xyz", ffmpeg_bin=ffmpeg_bin) is False

    selection = probe_h264_encoder(ffmpeg_bin=ffmpeg_bin)
    assert selection.codec in (*HARDWARE_ENCODER_ORDER, "libx264")
    assert len(selection.probed_encoders) >= 1
    assert selection.output_args[:2] == ["-c:v", selection.codec]

    # Confirm the selected output_args can actually encode a real 1-frame MP4 via FFmpeg.
    out_mp4 = tmp_path / "probe.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            "-frames:v",
            "1",
            *selection.output_args,
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
