"""Tests for Pixabay B-roll resolution/24h caching and hardware H.264 encoder probing."""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from src.broll import (
    DEFAULT_CACHE_TTL_SEC,
    PIXABAY_VIDEO_SEARCH_URL,
    BRollError,
    PixabayVideoAsset,
    _ensure_pixabay_log_redaction,
    _PixabayKeyRedactingFilter,
    download_broll_asset,
    resolve_broll_cues,
    search_pixabay_videos,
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
    assert settings.broll.provider == "pixabay"
    assert settings.broll.enabled is True
    assert settings.broll.orientation == "portrait"
    assert settings.broll.cache_dir == Path("downloads/broll")
    assert settings.broll.cache_ttl_sec == 86400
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

    with pytest.raises(ValidationError):
        BRollConfig(cache_ttl_sec=3600)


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
            search_pixabay_videos(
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

        # 2. Unset PIXABAY_API_KEY env & settings returns [] with zero HTTP calls.
        monkeypatch.delenv("PIXABAY_API_KEY", raising=False)
        enabled_cfg = BRollConfig(enabled=True, cache_dir=tmp_path)
        assert search_pixabay_videos("city skyline", broll_config=enabled_cfg, client=client) == []
        assert resolve_broll_cues(cues, broll_config=enabled_cfg, client=client) == []

        # 3. Explicit empty api_key / empty settings.pixabay_api_key returns [] even if env set.
        monkeypatch.setenv("PIXABAY_API_KEY", "env-key-should-not-bypass-explicit-empty")
        assert (
            resolve_broll_cues(cues, api_key="", broll_config=enabled_cfg, client=client) == []
        )
        empty_settings = AppSettings(pixabay_api_key="", broll=enabled_cfg)
        assert resolve_broll_cues(cues, settings=empty_settings, client=client) == []

    assert calls == []


def test_pixabay_portrait_selection_24h_caching_and_frozen_cue_model_copy(
    tmp_path: Path,
) -> None:
    search_requests: list[httpx.Request] = []
    download_requests: list[httpx.Request] = []
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42mock-portrait-broll"

    selected_url = "https://cdn.pixabay.com/video/2026/4242-1080p.mp4"
    payload = {
        "total": 2,
        "totalHits": 2,
        "hits": [
            {
                "id": 1001,
                "duration": 10,
                "pageURL": "https://pixabay.com/videos/id-1001/",
                "videos": {
                    "large": {
                        "url": "https://cdn.pixabay.com/video/2026/1001-1080p-landscape.mp4",
                        "width": 1920,
                        "height": 1080,
                        "size": 5400000,
                    },
                    "medium": {
                        "url": "https://cdn.pixabay.com/video/2026/1001-720p-landscape.mp4",
                        "width": 1280,
                        "height": 720,
                        "size": 2400000,
                    },
                },
            },
            {
                "id": 4242,
                "duration": 8,
                "pageURL": "https://pixabay.com/videos/id-4242/",
                "videos": {
                    "tiny": {
                        "url": "https://cdn.pixabay.com/video/2026/4242-360p.mp4",
                        "width": 360,
                        "height": 640,
                        "size": 450000,
                    },
                    "small": {
                        "url": "https://cdn.pixabay.com/video/2026/4242-540p.mp4",
                        "width": 540,
                        "height": 960,
                        "size": 900000,
                    },
                    "medium": {
                        "url": "https://cdn.pixabay.com/video/2026/4242-720p.mp4",
                        "width": 720,
                        "height": 1280,
                        "size": 1900000,
                    },
                    "large": {
                        "url": selected_url,
                        "width": 1080,
                        "height": 1920,
                        "size": 4200000,
                    },
                },
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(PIXABAY_VIDEO_SEARCH_URL):
            search_requests.append(request)
            assert "Authorization" not in request.headers
            assert request.url.params.get("key") == "test-pixabay-key"
            assert request.url.params.get("q") == "rocket launch"
            assert request.url.params.get("video_type") == "all"
            assert request.url.params.get("safesearch") == "true"
            assert request.url.params.get("per_page") == "5"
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
            api_key="test-pixabay-key",
            broll_config=cfg,
            client=client,
        )
        # Repeat call within 24h must reuse BOTH cached search JSON and cached local MP4.
        second_resolved = resolve_broll_cues(
            [original_cue],
            api_key="test-pixabay-key",
            broll_config=cfg,
            client=client,
        )

    assert len(search_requests) == 1
    assert len(download_requests) == 1

    expected_path = cache_dir / "4242.mp4"
    assert expected_path.is_file()
    assert expected_path.read_bytes() == mp4_bytes
    assert list(cache_dir.glob("*.tmp")) == []

    search_cache_files = list((cache_dir / "search_cache").glob("*.json"))
    assert len(search_cache_files) == 1
    assert list((cache_dir / "search_cache").glob("*.tmp")) == []
    # Cached JSON must never persist the raw Pixabay API key.
    assert "test-pixabay-key" not in search_cache_files[0].read_text(encoding="utf-8")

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

    # Expire both caches (> 24 hours) and verify fresh search + download occur.
    expired_ts = time.time() - (DEFAULT_CACHE_TTL_SEC + 60)
    os.utime(search_cache_files[0], (expired_ts, expired_ts))
    os.utime(expected_path, (expired_ts, expired_ts))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        refreshed = resolve_broll_cues(
            [original_cue],
            api_key="test-pixabay-key",
            broll_config=cfg,
            client=client,
        )

    assert len(search_requests) == 2
    assert len(download_requests) == 2
    assert refreshed == first_resolved


def test_pixabay_tier_selection_per_page_clamping_cache_keys_and_secret_redaction(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    url_720 = "https://cdn.pixabay.com/video/2026/720p-portrait.mp4?token=abc"
    url_small_fallback = "https://cdn.pixabay.com/video/2026/540p-portrait.mp4"
    recorded_per_page: list[str | None] = []
    downloads = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal downloads
        if str(request.url).startswith(PIXABAY_VIDEO_SEARCH_URL):
            recorded_per_page.append(request.url.params.get("per_page"))
            q = request.url.params.get("q")
            if q == "secret error":
                return httpx.Response(429, json={"error": "rate limit"})
            if q == "fallback tiers":
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "id": 123,
                                "duration": 6,
                                "pageURL": "https://pixabay.com/videos/id-123/",
                                "videos": {
                                    "large": {"url": "", "width": 0, "height": 0, "size": 0},
                                    "medium": {"url": "", "width": 0, "height": 0, "size": 0},
                                    "small": {
                                        "url": url_small_fallback,
                                        "width": 540,
                                        "height": 960,
                                        "size": 800000,
                                    },
                                    "tiny": {
                                        "url": "https://cdn.pixabay.com/video/2026/360p.mp4",
                                        "width": 360,
                                        "height": 640,
                                        "size": 300000,
                                    },
                                },
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 99,
                            "duration": 9,
                            "pageURL": "https://pixabay.com/videos/id-99/",
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/video/2026/4k-portrait.mp4",
                                    "width": 2160,
                                    "height": 3840,
                                    "size": 12000000,
                                },
                                "medium": {
                                    "url": url_720,
                                    "width": 720,
                                    "height": 1280,
                                    "size": 2100000,
                                },
                            },
                        }
                    ]
                },
            )
        downloads += 1
        return httpx.Response(200, content=b"mp4-content")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # Clamps per_page=1 -> 3 and per_page=500 -> 200; distinct cache keys per per_page.
        assets = search_pixabay_videos(
            "coding",
            api_key="super-secret-pixabay-key",
            cache_dir=tmp_path,
            per_page=1,
            client=client,
        )
        assert len(assets) == 1
        assert isinstance(assets[0], PixabayVideoAsset)
        assert assets[0].url == url_720
        assert assets[0].tier == "medium"
        assert assets[0].width == 720
        assert assets[0].height == 1280
        assert assets[0].size_bytes == 2100000

        # Repeat with per_page=3 hits the same cache key (0 extra HTTP calls).
        cached_assets = search_pixabay_videos(
            "coding",
            api_key="super-secret-pixabay-key",
            cache_dir=tmp_path,
            per_page=3,
            client=client,
        )
        assert cached_assets == assets

        # Different per_page=500 clamps to 200 and misses cache.
        search_pixabay_videos(
            "coding",
            api_key="super-secret-pixabay-key",
            cache_dir=tmp_path,
            per_page=500,
            client=client,
        )
        assert recorded_per_page == ["3", "200"]

        # Falls back to small when large/medium URLs are empty.
        fb_assets = search_pixabay_videos(
            "fallback tiers",
            api_key="super-secret-pixabay-key",
            cache_dir=tmp_path,
            client=client,
        )
        assert len(fb_assets) == 1
        assert fb_assets[0].url == url_small_fallback
        assert fb_assets[0].tier == "small"

        # Raw URL downloads hash to <sha256[:16]>.mp4 and skip re-download within 24h.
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

        # Expired (> 24h) MP4 cache triggers fresh atomic download.
        old_ts = time.time() - (DEFAULT_CACHE_TTL_SEC + 30)
        os.utime(p3, (old_ts, old_ts))
        download_broll_asset(url_720, cache_dir=tmp_path, client=client)
        assert downloads == 3

        # HTTP search errors must redact PIXABAY_API_KEY in exception text & logs.
        with pytest.raises(BRollError) as exc_info:
            search_pixabay_videos(
                "secret error",
                api_key="super-secret-pixabay-key",
                cache_dir=tmp_path,
                client=client,
            )
        assert "super-secret-pixabay-key" not in str(exc_info.value)

        with caplog.at_level(logging.INFO), caplog.at_level(logging.INFO, logger="httpx"):
            assert (
                resolve_broll_cues(
                    [BRollCue(start=0.0, end=2.0, query="secret error")],
                    api_key="super-secret-pixabay-key",
                    broll_config=BRollConfig(cache_dir=tmp_path),
                    client=client,
                )
                == []
            )
        assert "super-secret-pixabay-key" not in caplog.text
        assert "key=***" in caplog.text


def test_httpx_info_logs_redact_pixabay_api_key_and_filter_is_idempotent(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ensure_pixabay_log_redaction()
    _ensure_pixabay_log_redaction()

    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    assert sum(isinstance(f, _PixabayKeyRedactingFilter) for f in httpx_logger.filters) == 1
    assert sum(isinstance(f, _PixabayKeyRedactingFilter) for f in httpcore_logger.filters) == 1

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str.startswith(PIXABAY_VIDEO_SEARCH_URL):
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 5150,
                            "duration": 6,
                            "pageURL": "https://pixabay.com/videos/id-5150/",
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/video/2026/5150.mp4",
                                    "width": 1080,
                                    "height": 1920,
                                    "size": 1500000,
                                }
                            },
                        }
                    ]
                },
            )
        if url_str == "https://cdn.pixabay.com/video/2026/5150.mp4":
            return httpx.Response(200, content=b"mp4-info-log-test")
        if url_str.startswith("https://cdn.pixabay.com/empty.mp4"):
            return httpx.Response(200, content=b"")
        return httpx.Response(500, content=b"server error")

    secret = "super-secret-pixabay-key"
    with (
        caplog.at_level(logging.INFO),
        caplog.at_level(logging.INFO, logger="httpx"),
        caplog.at_level(logging.DEBUG, logger="httpcore"),
    ):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            assets = search_pixabay_videos(
                "city skyline",
                api_key=secret,
                cache_dir=tmp_path / "search_only",
                client=client,
            )
            assert len(assets) == 1

            cues = resolve_broll_cues(
                [BRollCue(start=0.0, end=2.5, query="city skyline")],
                api_key=secret,
                broll_config=BRollConfig(cache_dir=tmp_path / "cue_resolve"),
                client=client,
            )
            assert len(cues) == 1

            with pytest.raises(BRollError) as empty_exc:
                download_broll_asset(
                    f"https://cdn.pixabay.com/empty.mp4?key={secret}",
                    cache_dir=tmp_path / "dl_empty",
                    client=client,
                )
            assert secret not in str(empty_exc.value)
            assert "key=***" in str(empty_exc.value)

            with pytest.raises(BRollError) as err_exc:
                download_broll_asset(
                    f"https://cdn.pixabay.com/fail.mp4?key={secret}",
                    cache_dir=tmp_path / "dl_err",
                    client=client,
                )
            assert secret not in str(err_exc.value)
            assert "key=***" in str(err_exc.value)

        httpx_logger.info(
            'HTTP Request: %s %s "%s %d %s"',
            "GET",
            httpx.URL(f"https://pixabay.com/api/videos/?key={secret}&q=city"),
            "HTTP/1.1",
            200,
            "OK",
        )
        httpx_logger.info(
            "Dict args %(url)s count=%(count)d ratio=%(ratio).1f",
            {
                "url": httpx.URL(f"https://pixabay.com/api/videos/?q=city&key={secret}"),
                "count": 5,
                "ratio": 1.5,
            },
        )
        httpx_logger.info("Printf key=%s status=%d", secret, 200)
        httpx_logger.info("Bare query key=%s&q=city", secret)
        httpx_logger.info(f"Bare literal key={secret}&q=city")
        httpx_logger.info(httpx.URL(f"https://pixabay.com/api/videos/?key={secret}"))
        logging.getLogger("httpcore.http11").debug(
            "send_request target=%s",
            f"https://pixabay.com/api/videos/?key={secret}&q=city",
        )

        # Verify search_pixabay_videos re-attaches the filter if logger filters were cleared.
        saved_httpx_filters = list(httpx_logger.filters)
        try:
            httpx_logger.filters.clear()
            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                search_pixabay_videos(
                    "reattach filter",
                    api_key=secret,
                    cache_dir=tmp_path / "reattach",
                    client=client,
                )
            assert sum(isinstance(f, _PixabayKeyRedactingFilter) for f in httpx_logger.filters) == 1
        finally:
            httpx_logger.filters[:] = saved_httpx_filters
            _ensure_pixabay_log_redaction()

    assert sum(isinstance(f, _PixabayKeyRedactingFilter) for f in httpx_logger.filters) == 1
    assert sum(isinstance(f, _PixabayKeyRedactingFilter) for f in httpcore_logger.filters) == 1
    assert any(r.name == "httpx" and r.levelno == logging.INFO for r in caplog.records)
    assert secret not in caplog.text
    assert "key=***" in caplog.text
    assert "count=5 ratio=1.5" in caplog.text
    for rec in caplog.records:
        assert secret not in rec.getMessage()
        assert secret not in str(rec.msg)
        assert secret not in repr(rec.args)


def test_broll_skips_empty_results_and_http_errors_gracefully(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(PIXABAY_VIDEO_SEARCH_URL):
            query = request.url.params.get("q")
            if query == "empty query":
                return httpx.Response(200, json={"total": 0, "totalHits": 0, "hits": []})
            if query == "http error":
                return httpx.Response(500, json={"error": "server error"})
            if query == "bad download":
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "id": 777,
                                "duration": 5,
                                "pageURL": "https://pixabay.com/videos/id-777/",
                                "videos": {
                                    "large": {
                                        "url": "https://cdn.pixabay.com/broken.mp4",
                                        "width": 1080,
                                        "height": 1920,
                                        "size": 100000,
                                    }
                                },
                            }
                        ]
                    },
                )
            if query == "valid ocean":
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "id": 888,
                                "duration": 7,
                                "pageURL": "https://pixabay.com/videos/id-888/",
                                "videos": {
                                    "large": {
                                        "url": "https://cdn.pixabay.com/ocean.mp4",
                                        "width": 1080,
                                        "height": 1920,
                                        "size": 3000000,
                                    }
                                },
                            }
                        ]
                    },
                )
        if str(request.url) == "https://cdn.pixabay.com/broken.mp4":
            return httpx.Response(502, content=b"bad gateway")
        if str(request.url) == "https://cdn.pixabay.com/ocean.mp4":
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
