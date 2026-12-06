"""Web studio backend package for job orchestration and FastAPI routes."""

from __future__ import annotations

from typing import Any

from src.web.jobs import (
    ClipNotFoundError,
    ClipRenderResultInfo,
    ClipUIState,
    JobManager,
    JobNotFoundError,
    JobRecord,
    JobValidationError,
    sanitize_brand_kit_name,
)

__all__ = [
    "ClipNotFoundError",
    "ClipRenderResultInfo",
    "ClipUIState",
    "JobManager",
    "JobNotFoundError",
    "JobRecord",
    "JobValidationError",
    "app",
    "create_app",
    "sanitize_brand_kit_name",
]


def __getattr__(name: str) -> Any:
    if name in {"app", "create_app"}:
        from src.web import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
