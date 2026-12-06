"""YouTube Data API v3 OAuth 2.0 resumable uploader."""

from __future__ import annotations

import http.client
import logging
import os
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.config import AppSettings, load_settings

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
API_SERVICE_NAME = "youtube"
API_VERSION = "v3"

MAX_RETRIES = 5
RETRIABLE_STATUS_CODES = [500, 502, 503, 504]


class Uploader(ABC):
    """Protocol for platform uploaders."""

    @abstractmethod
    def upload(self, file_path: str, metadata: dict[str, Any]) -> dict[str, Any]:
        """Upload a rendered short to the destination platform."""


def _resolve_credentials_dir(cfg: AppSettings | Mapping[str, Any] | None) -> Path:
    if cfg is None:
        cfg = load_settings()
    if isinstance(cfg, AppSettings):
        return cfg.resolve_path(cfg.paths.credentials)
    paths = cfg.get("paths", {}) if isinstance(cfg, Mapping) else {}
    return Path(paths.get("credentials", "credentials"))


def _resolve_upload_defaults(cfg: AppSettings | Mapping[str, Any] | None) -> dict[str, Any]:
    if isinstance(cfg, AppSettings):
        return {
            "platform": cfg.upload.platform,
            "category_id": cfg.upload.category_id,
            "privacy_status": cfg.upload.privacy_status,
            "made_for_kids": cfg.upload.made_for_kids,
        }
    if isinstance(cfg, Mapping):
        return dict(cfg.get("upload", {}))
    return {}


def get_authenticated_service(cfg: AppSettings | Mapping[str, Any] | None = None) -> Any:
    """Authenticate with YouTube Data API v3 and return a service client.

    On first run, opens a browser for OAuth 2.0 consent and caches the token in
    ``<credentials>/token.json``.
    """
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise ImportError(
            "YouTube upload requires google-api-python-client and google-auth-oauthlib."
        ) from exc

    creds_dir = _resolve_credentials_dir(cfg)
    client_secret_path = creds_dir / "client_secret.json"
    token_path = creds_dir / "token.json"

    if not client_secret_path.is_file():
        raise FileNotFoundError(
            f"Missing {client_secret_path}. Download an OAuth 2.0 Desktop app credential "
            "JSON from Google Cloud Console and save it as credentials/client_secret.json."
        )

    creds = None
    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                logger.info("YouTube OAuth token refreshed")
            except Exception:
                logger.warning("YouTube OAuth token refresh failed; re-authenticating")
                creds = None

        if not creds:
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), SCOPES)
            creds = flow.run_local_server(port=0)
            logger.info("YouTube OAuth flow completed")

        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build(API_SERVICE_NAME, API_VERSION, credentials=creds)


def upload(
    youtube: Any,
    file_path: str,
    title: str = "My Short #Shorts",
    description: str = "#Shorts",
    tags: list[str] | None = None,
    category_id: str = "22",
    privacy_status: str = "private",
    publish_at: str | None = None,
    made_for_kids: bool = False,
) -> dict[str, Any]:
    """Upload a video to YouTube using resumable chunked upload with retries."""
    try:
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise ImportError("Missing google-api-python-client") from exc

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Video file not found: {file_path}")

    body: dict[str, Any] = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags or ["shorts"],
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": made_for_kids,
        },
    }

    # Scheduled publishing requires privacyStatus=private and ISO 8601 publishAt.
    if publish_at and privacy_status == "private":
        body["status"]["publishAt"] = publish_at

    media = MediaFileUpload(
        file_path,
        mimetype="video/mp4",
        resumable=True,
        chunksize=10 * 1024 * 1024,
    )

    request = youtube.videos().insert(
        part=",".join(body.keys()),
        body=body,
        media_body=media,
    )

    file_mb = os.path.getsize(file_path) / 1e6
    logger.info("Uploading %s (%.1f MB) to YouTube", file_path, file_mb)

    response = None
    retry = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                logger.info("Upload progress: %d%%", int(status.progress() * 100))
        except http.client.HTTPException as exc:
            if retry < MAX_RETRIES:
                retry += 1
                sleep_secs = random.uniform(1, 2**retry)
                logger.warning(
                    "Retriable HTTP error (%s), retry %d/%d in %.1fs",
                    exc,
                    retry,
                    MAX_RETRIES,
                    sleep_secs,
                )
                time.sleep(sleep_secs)
            else:
                raise
        except Exception as exc:
            err_str = str(exc)
            if any(str(code) in err_str for code in RETRIABLE_STATUS_CODES) and retry < MAX_RETRIES:
                retry += 1
                sleep_secs = random.uniform(1, 2**retry)
                logger.warning(
                    "Retriable upload error (%s), retry %d/%d in %.1fs",
                    exc,
                    retry,
                    MAX_RETRIES,
                    sleep_secs,
                )
                time.sleep(sleep_secs)
            else:
                raise

    video_id = response.get("id", "unknown")
    logger.info("Upload complete: https://youtube.com/watch?v=%s", video_id)
    return response


class YouTubeUploader(Uploader):
    """YouTube Data API v3 uploader backed by AppSettings or mapping config."""

    def __init__(self, cfg: AppSettings | Mapping[str, Any] | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_settings()
        self.youtube = get_authenticated_service(self.cfg)

    def upload(self, file_path: str, metadata: dict[str, Any]) -> dict[str, Any]:
        defaults = _resolve_upload_defaults(self.cfg)
        return upload(
            self.youtube,
            file_path,
            title=metadata.get("title", "My Short #Shorts"),
            description=metadata.get("description", "#Shorts"),
            tags=metadata.get("tags", ["shorts"]),
            category_id=metadata.get("category_id", defaults.get("category_id", "22")),
            privacy_status=metadata.get(
                "privacy_status", defaults.get("privacy_status", "private")
            ),
            publish_at=metadata.get("publish_at"),
            made_for_kids=metadata.get(
                "made_for_kids", defaults.get("made_for_kids", False)
            ),
        )


def get_uploader(cfg: AppSettings | Mapping[str, Any] | None = None) -> Uploader:
    """Instantiate the configured platform uploader."""
    resolved = cfg if cfg is not None else load_settings()
    defaults = _resolve_upload_defaults(resolved)
    platform = str(defaults.get("platform", "youtube")).lower()

    if platform == "youtube":
        return YouTubeUploader(resolved)
    raise ValueError(f"Unknown upload platform: {platform}")


__all__ = [
    "API_SERVICE_NAME",
    "API_VERSION",
    "MAX_RETRIES",
    "RETRIABLE_STATUS_CODES",
    "SCOPES",
    "Uploader",
    "YouTubeUploader",
    "get_authenticated_service",
    "get_uploader",
    "upload",
]
