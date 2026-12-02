"""Unit tests for the migrated YouTube uploader module."""

from unittest.mock import MagicMock, patch

from src.uploader import YouTubeUploader


@patch("src.uploader.get_authenticated_service")
@patch("src.uploader.upload")
def test_youtube_uploader_translates_metadata_correctly(mock_upload, mock_get_auth) -> None:
    mock_auth = MagicMock()
    mock_get_auth.return_value = mock_auth
    mock_upload.return_value = {"id": "test_id123"}

    cfg = {"upload": {"category_id": "22", "made_for_kids": False}}
    uploader = YouTubeUploader(cfg)

    metadata = {
        "title": "Test Title #Shorts",
        "description": "Test Desc",
        "tags": ["shorts", "test"],
        "category_id": "24",
        "privacy_status": "unlisted",
        "publish_at": "2024-01-01T00:00:00Z",
        "made_for_kids": True,
    }

    result = uploader.upload("fake_path.mp4", metadata)

    assert result == {"id": "test_id123"}
    mock_upload.assert_called_once_with(
        mock_auth,
        "fake_path.mp4",
        title="Test Title #Shorts",
        description="Test Desc",
        tags=["shorts", "test"],
        category_id="24",
        privacy_status="unlisted",
        publish_at="2024-01-01T00:00:00Z",
        made_for_kids=True,
    )
