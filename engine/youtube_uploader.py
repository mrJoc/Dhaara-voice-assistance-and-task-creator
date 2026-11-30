import glob
import os
from typing import Dict, List, Optional
import config

_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube",
]


def _resolve_client_secrets_path(explicit_path: str = "") -> str:
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    default_path = os.path.join(config.BASE_DIR, "client_secret.json")
    if os.path.exists(default_path):
        return default_path
    matches = sorted(glob.glob(os.path.join(config.BASE_DIR, "client_secret*.json")))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "YouTube OAuth 'client_secret.json' not found in VideoCreator root directory. "
        "Download it from Google Cloud Console -> APIs & Services -> Credentials (OAuth Desktop App)."
    )


def get_authenticated_youtube_service(client_secrets_file: str = "", token_file: str = ""):
    """Authenticate with YouTube Data API v3 using OAuth2 and cache token.json locally."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    token_path = token_file or os.path.join(config.BASE_DIR, "token.json")
    creds = None
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, _SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            secrets_path = _resolve_client_secrets_path(client_secrets_file)
            flow = InstalledAppFlow.from_client_secrets_file(secrets_path, _SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_path, "w", encoding="utf-8") as f:
            f.write(creds.to_json())

    return build("youtube", "v3", credentials=creds)


def upload_video_to_youtube(
    video_path: str,
    thumbnail_path: Optional[str],
    title: str,
    description: str,
    tags: List[str],
    privacy_status: str = "private",
    category_id: str = "22",
    client_secrets_file: str = "",
    token_file: str = "",
) -> Dict[str, str]:
    """
    Upload an MP4 video to YouTube (always defaulting to 'private') and attach custom thumbnail.
    """
    from googleapiclient.http import MediaFileUpload

    if not video_path or not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found for upload: {video_path}")

    youtube = get_authenticated_youtube_service(client_secrets_file, token_file)

    body = {
        "snippet": {
            "title": (title or "AI Story")[:100],
            "description": (description or "")[:4900],
            "tags": [str(t)[:30] for t in (tags or [])[:15]],
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status or "private",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(video_path, chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _status, response = request.next_chunk()

    video_id = response["id"]
    thumb_attached = False
    thumb_error = ""
    if thumbnail_path and os.path.exists(thumbnail_path):
        try:
            # YouTube requires thumbnail <= 2 MB
            from PIL import Image
            thumb_to_upload = thumbnail_path
            if os.path.getsize(thumbnail_path) > 1_900_000:
                compressed_thumb = os.path.join(os.path.dirname(thumbnail_path), "_yt_thumb_2mb.jpg")
                Image.open(thumbnail_path).convert("RGB").save(compressed_thumb, "JPEG", quality=85, optimize=True)
                thumb_to_upload = compressed_thumb
            youtube.thumbnails().set(
                videoId=video_id,
                media_body=MediaFileUpload(thumb_to_upload, mimetype="image/jpeg"),
            ).execute()
            thumb_attached = True
        except Exception as exc:
            thumb_attached = False
            thumb_error = str(exc)

    return {
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "privacy": privacy_status or "private",
        "thumbnail_attached": str(thumb_attached),
        "thumbnail_error": thumb_error,
    }
