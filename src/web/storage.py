"""Strict storage lifecycle, collection confinement, and Windows-safe deletion utilities."""

from __future__ import annotations

import errno
import gc
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from src.config import AppSettings

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "default"
COLLECTION_SLUG_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
MAX_UNLINK_RETRIES = 3
UNLINK_RETRY_BACKOFF_SEC = 0.15
PROTECTED_LIBRARY_ENTRIES: tuple[str, ...] = (
    "presets/",
    "music/",
    "backgrounds/",
    "library/",
    ".env",
    "credentials/",
)
PROTECTED_LIBRARY_NOTICE = (
    "User library (presets/, music/, backgrounds/, library/, .env, credentials/) "
    "is never deleted by storage cleanup."
)


class StorageValidationError(ValueError):
    """Raised when a collection slug or storage path fails validation/confinement."""


class CollectionNotFoundError(FileNotFoundError):
    """Raised when a requested collection directory does not exist."""


class CollectionExistsError(FileExistsError):
    """Raised when attempting to create a collection that already exists."""


class StorageLockedError(OSError):
    """Raised when one or more files remain locked (e.g. WinError 32) after retries."""

    def __init__(self, message: str, *, locked_files: list[dict[str, str]]) -> None:
        super().__init__(message)
        self.locked_files = locked_files


def validate_collection_slug(slug: Any) -> str:
    """Validate a collection slug strictly against ``^[a-zA-Z0-9_-]+$``."""
    if not isinstance(slug, str):
        raise StorageValidationError("Collection slug must be a string.")
    cleaned = slug.strip()
    if not cleaned:
        raise StorageValidationError("Collection slug must not be empty.")
    if not COLLECTION_SLUG_RE.fullmatch(cleaned):
        raise StorageValidationError(
            f"Invalid collection slug {slug!r}; only letters, digits, '_' and '-' are allowed."
        )
    return cleaned


def resolve_confined_path(root: Path, *parts: str) -> Path:
    """Resolve ``root / parts`` and verify strict confinement under ``root``."""
    root_resolved = root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise StorageValidationError(
            f"Resolved path escapes allowed storage root: {candidate}"
        )
    return candidate


def get_raw_dir(settings: AppSettings) -> Path:
    """Return configured ephemeral raw workspace directory."""
    return settings.resolve_path(settings.paths.raw)


def get_output_dir(settings: AppSettings) -> Path:
    """Return configured output root directory."""
    return settings.resolve_path(settings.paths.output)


def get_collections_root(settings: AppSettings) -> Path:
    """Return root directory holding saved user collections."""
    return get_output_dir(settings) / "collections"


def get_collection_dir(settings: AppSettings, slug: str) -> Path:
    """Return the confined directory path for a validated collection slug."""
    safe_slug = validate_collection_slug(slug)
    return resolve_confined_path(get_collections_root(settings), safe_slug)


def get_logs_dir(settings: AppSettings) -> Path:
    """Return configured job logs directory."""
    return settings.resolve_path(settings.paths.logs)


def bytes_to_mb(size_bytes: int) -> float:
    """Convert byte count to megabytes rounded to two decimals."""
    return round(max(0, int(size_bytes)) / (1024.0 * 1024.0), 2)


def _dir_stats(path: Path) -> tuple[int, int]:
    """Return ``(size_bytes, file_count)`` for ``path``, returning zeros if missing."""
    if not path.is_dir():
        return 0, 0
    total_bytes = 0
    file_count = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            try:
                total_bytes += fpath.stat().st_size
                file_count += 1
            except OSError:
                continue
    return total_bytes, file_count


def _is_retryable_lock_error(exc: OSError) -> bool:
    if isinstance(exc, PermissionError):
        return True
    if getattr(exc, "winerror", None) == 32:
        return True
    return exc.errno in {errno.EACCES, errno.EBUSY, errno.EPERM}


def unlink_with_retry(
    path: Path,
    *,
    max_retries: int = MAX_UNLINK_RETRIES,
    backoff_sec: float = UNLINK_RETRY_BACKOFF_SEC,
) -> int:
    """Unlink a file, retrying Windows WinError 32 / lock errors with backoff.

    Returns the freed size in bytes (0 if file did not exist).
    Raises ``StorageLockedError`` if the file remains locked after all retries.
    """
    try:
        size_bytes = path.stat().st_size
    except FileNotFoundError:
        return 0
    except OSError:
        size_bytes = 0

    last_exc: OSError | None = None
    for attempt in range(max_retries + 1):
        try:
            path.unlink(missing_ok=True)
            return size_bytes
        except FileNotFoundError:
            return 0
        except OSError as exc:
            if not _is_retryable_lock_error(exc):
                raise
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff_sec)

    raise StorageLockedError(
        f"File is locked and could not be deleted: {path.name}",
        locked_files=[
            {
                "path": str(path),
                "name": path.name,
                "reason": str(last_exc) if last_exc is not None else "File in use",
            }
        ],
    )


def _delete_directory_contents(
    root: Path,
    *,
    remove_root: bool = False,
    max_retries: int = MAX_UNLINK_RETRIES,
    backoff_sec: float = UNLINK_RETRY_BACKOFF_SEC,
) -> tuple[int, int, list[dict[str, str]]]:
    """Delete files and subdirectories inside ``root`` safely with lock retries."""
    if not root.exists():
        return 0, 0, []

    root_resolved = root.resolve()
    deleted_files = 0
    freed_bytes = 0
    locked_files: list[dict[str, str]] = []

    for dirpath, dirnames, filenames in os.walk(root_resolved, topdown=False):
        current_dir = Path(dirpath)
        for fname in filenames:
            fpath = current_dir / fname
            try:
                freed_bytes += unlink_with_retry(
                    fpath, max_retries=max_retries, backoff_sec=backoff_sec
                )
                deleted_files += 1
            except StorageLockedError as exc:
                locked_files.extend(exc.locked_files)
            except OSError as exc:
                locked_files.append(
                    {"path": str(fpath), "name": fname, "reason": str(exc)}
                )

        for dname in dirnames:
            dpath = current_dir / dname
            try:
                if dpath.is_dir() and not any(dpath.iterdir()):
                    dpath.rmdir()
            except OSError:
                pass

    if remove_root and not locked_files:
        try:
            if root_resolved.is_dir() and not any(root_resolved.iterdir()):
                root_resolved.rmdir()
        except OSError as exc:
            locked_files.append(
                {
                    "path": str(root_resolved),
                    "name": root_resolved.name,
                    "reason": str(exc),
                }
            )

    return deleted_files, freed_bytes, locked_files


def call_clear_mediapipe_cache() -> bool:
    """Safely invoke ``src.vision_probe.clear_mediapipe_cache()`` if available."""
    try:
        import src.vision_probe as vision_probe_mod

        hook = getattr(vision_probe_mod, "clear_mediapipe_cache", None)
        if callable(hook):
            hook()
            return True
    except Exception as exc:
        logger.debug("clear_mediapipe_cache skipped: %s", exc)
    return False


def call_renderer_cancel_hook(scope: str | None = None) -> bool:
    """Safely invoke a renderer cancellation hook if available."""
    try:
        import src.renderer as renderer_mod

        for attr in ("cancel_active_processes", "cancel_active_renders", "cancel_renders"):
            hook = getattr(renderer_mod, attr, None)
            if callable(hook):
                try:
                    hook(None if scope == "all" else scope)
                except TypeError:
                    hook()
                return True
    except Exception as exc:
        logger.debug("renderer cancel hook skipped: %s", exc)
    return False


def list_collections(settings: AppSettings) -> list[dict[str, Any]]:
    """List ``default`` plus all valid collection subdirectories with live sizes."""
    collections_root = get_collections_root(settings)
    seen: set[str] = set()
    items: list[dict[str, Any]] = []

    default_dir = collections_root / DEFAULT_COLLECTION
    def_bytes, def_files = _dir_stats(default_dir)
    items.append(
        {
            "slug": DEFAULT_COLLECTION,
            "size_bytes": def_bytes,
            "size_mb": bytes_to_mb(def_bytes),
            "file_count": def_files,
            "is_default": True,
        }
    )
    seen.add(DEFAULT_COLLECTION)

    if collections_root.is_dir():
        for entry in sorted(collections_root.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir():
                continue
            name = entry.name
            if name in seen or not COLLECTION_SLUG_RE.fullmatch(name):
                continue
            size_bytes, file_count = _dir_stats(entry)
            items.append(
                {
                    "slug": name,
                    "size_bytes": size_bytes,
                    "size_mb": bytes_to_mb(size_bytes),
                    "file_count": file_count,
                    "is_default": False,
                }
            )
            seen.add(name)

    return items


def create_collection(settings: AppSettings, slug: str) -> dict[str, Any]:
    """Create a validated collection folder under ``output/collections/<slug>``."""
    safe_slug = validate_collection_slug(slug)
    col_dir = get_collection_dir(settings, safe_slug)
    if col_dir.exists() and safe_slug != DEFAULT_COLLECTION:
        raise CollectionExistsError(f"Collection already exists: {safe_slug}")
    col_dir.mkdir(parents=True, exist_ok=True)
    size_bytes, file_count = _dir_stats(col_dir)
    return {
        "slug": safe_slug,
        "size_bytes": size_bytes,
        "size_mb": bytes_to_mb(size_bytes),
        "file_count": file_count,
        "is_default": safe_slug == DEFAULT_COLLECTION,
    }


def delete_collection(
    settings: AppSettings,
    slug: str,
    *,
    job_manager: Any = None,
    max_retries: int = MAX_UNLINK_RETRIES,
    backoff_sec: float = UNLINK_RETRY_BACKOFF_SEC,
) -> dict[str, Any]:
    """Delete a confined collection directory and clean dangling render paths in JobManager."""
    safe_slug = validate_collection_slug(slug)
    col_dir = get_collection_dir(settings, safe_slug)
    if not col_dir.exists():
        raise CollectionNotFoundError(f"Collection not found: {safe_slug}")

    if job_manager is not None and hasattr(job_manager, "cancel_active_jobs"):
        job_manager.cancel_active_jobs(scope=f"collection:{safe_slug}")
    call_renderer_cancel_hook(scope=f"collection:{safe_slug}")

    deleted_files, freed_bytes, locked_files = _delete_directory_contents(
        col_dir,
        remove_root=(safe_slug != DEFAULT_COLLECTION),
        max_retries=max_retries,
        backoff_sec=backoff_sec,
    )
    if locked_files:
        raise StorageLockedError(
            f"Some files in collection '{safe_slug}' are currently locked.",
            locked_files=locked_files,
        )

    cleaned_refs = 0
    if job_manager is not None and hasattr(job_manager, "clean_dangling_render_paths"):
        cleaned_refs = int(job_manager.clean_dangling_render_paths(col_dir))

    return {
        "deleted": safe_slug,
        "deleted_files": deleted_files,
        "freed_bytes": freed_bytes,
        "freed_mb": bytes_to_mb(freed_bytes),
        "cleaned_render_refs": cleaned_refs,
    }


def get_storage_breakdown(
    settings: AppSettings,
    *,
    ram_cache_count: int = 0,
    ram_cache_limit: int = 10,
) -> dict[str, Any]:
    """Return live byte/MB usage breakdown for raw/, collections/, logs/, and RAM cache."""
    raw_bytes, raw_files = _dir_stats(get_raw_dir(settings))
    collections = list_collections(settings)
    collections_total_bytes = sum(int(c["size_bytes"]) for c in collections)
    logs_bytes, logs_files = _dir_stats(get_logs_dir(settings))
    total_bytes = raw_bytes + collections_total_bytes + logs_bytes

    return {
        "raw_bytes": raw_bytes,
        "raw_mb": bytes_to_mb(raw_bytes),
        "raw_file_count": raw_files,
        "collections": collections,
        "collections_total_bytes": collections_total_bytes,
        "collections_total_mb": bytes_to_mb(collections_total_bytes),
        "logs_bytes": logs_bytes,
        "logs_mb": bytes_to_mb(logs_bytes),
        "logs_file_count": logs_files,
        "total_bytes": total_bytes,
        "total_mb": bytes_to_mb(total_bytes),
        "ram_cache_count": max(0, int(ram_cache_count)),
        "ram_cache_limit": max(1, int(ram_cache_limit)),
        "protected_library": list(PROTECTED_LIBRARY_ENTRIES),
        "protected_library_notice": PROTECTED_LIBRARY_NOTICE,
    }


def clear_raw_storage(
    settings: AppSettings,
    *,
    job_manager: Any = None,
    max_retries: int = MAX_UNLINK_RETRIES,
    backoff_sec: float = UNLINK_RETRY_BACKOFF_SEC,
) -> dict[str, Any]:
    """Wipe ``raw/*``, clear MediaPipe cache, and collect GC while keeping collections."""
    raw_dir = get_raw_dir(settings)
    deleted_files, freed_bytes, locked_files = _delete_directory_contents(
        raw_dir,
        remove_root=False,
        max_retries=max_retries,
        backoff_sec=backoff_sec,
    )
    mediapipe_cleared = call_clear_mediapipe_cache()
    gc.collect()

    if locked_files:
        raise StorageLockedError(
            "Some raw cache files are currently locked and could not be deleted.",
            locked_files=locked_files,
        )

    return {
        "cleared": "raw",
        "deleted_files": deleted_files,
        "freed_bytes": freed_bytes,
        "freed_mb": bytes_to_mb(freed_bytes),
        "mediapipe_cache_cleared": mediapipe_cleared,
        "protected_library_untouched": True,
        "locked_files": [],
    }


def purge_all_storage(
    settings: AppSettings,
    *,
    job_manager: Any = None,
    max_retries: int = MAX_UNLINK_RETRIES,
    backoff_sec: float = UNLINK_RETRY_BACKOFF_SEC,
) -> dict[str, Any]:
    """Cancel active jobs and wipe ephemeral/render/log directories.

    Deletes ``raw/*``, ``output/collections/*``, legacy ``output/final/*``,
    legacy ``output/clips/*``, and ``output/logs/*``.
    NEVER touches protected library paths:
    ``presets/``, ``music/``, ``backgrounds/``, ``library/``, ``.env``, ``credentials/``.
    """
    cancelled_jobs = 0
    if job_manager is not None and hasattr(job_manager, "cancel_active_jobs"):
        cancelled_jobs = int(job_manager.cancel_active_jobs(scope="all"))
    call_renderer_cancel_hook(scope="all")

    deleted_files = 0
    freed_bytes = 0
    locked_files: list[dict[str, str]] = []
    seen_targets: set[Path] = set()

    for target in (
        get_raw_dir(settings),
        get_collections_root(settings),
        settings.resolve_path(settings.paths.final),
        settings.resolve_path(settings.paths.clips),
        get_logs_dir(settings),
    ):
        resolved_target = target.resolve()
        if resolved_target in seen_targets:
            continue
        seen_targets.add(resolved_target)
        d_files, f_bytes, locks = _delete_directory_contents(
            target,
            remove_root=False,
            max_retries=max_retries,
            backoff_sec=backoff_sec,
        )
        deleted_files += d_files
        freed_bytes += f_bytes
        locked_files.extend(locks)

    mediapipe_cleared = call_clear_mediapipe_cache()
    gc.collect()

    if job_manager is not None and hasattr(job_manager, "reset_memory_cache"):
        job_manager.reset_memory_cache()

    if locked_files:
        raise StorageLockedError(
            "Some files are currently locked and could not be purged.",
            locked_files=locked_files,
        )

    return {
        "cleared": "all",
        "cancelled_jobs": cancelled_jobs,
        "deleted_files": deleted_files,
        "freed_bytes": freed_bytes,
        "freed_mb": bytes_to_mb(freed_bytes),
        "mediapipe_cache_cleared": mediapipe_cleared,
        "protected_library_untouched": True,
        "locked_files": [],
    }


__all__ = [
    "COLLECTION_SLUG_RE",
    "DEFAULT_COLLECTION",
    "MAX_UNLINK_RETRIES",
    "PROTECTED_LIBRARY_ENTRIES",
    "PROTECTED_LIBRARY_NOTICE",
    "UNLINK_RETRY_BACKOFF_SEC",
    "CollectionExistsError",
    "CollectionNotFoundError",
    "StorageLockedError",
    "StorageValidationError",
    "bytes_to_mb",
    "call_clear_mediapipe_cache",
    "call_renderer_cancel_hook",
    "clear_raw_storage",
    "create_collection",
    "delete_collection",
    "get_collection_dir",
    "get_collections_root",
    "get_logs_dir",
    "get_output_dir",
    "get_raw_dir",
    "get_storage_breakdown",
    "list_collections",
    "purge_all_storage",
    "resolve_confined_path",
    "unlink_with_retry",
    "validate_collection_slug",
]
