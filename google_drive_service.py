from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.readonly"

SUPPORTED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
    "text/markdown": ".md",
}


class DriveStateStore:
    def __init__(self, fallback_path: Path) -> None:
        self.fallback_path = Path(fallback_path)

    def load(self) -> dict[str, Any]:
        if not self.fallback_path.exists():
            return {"mappings": {}, "tokens": {}}
        try:
            data = json.loads(self.fallback_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("mappings", {})
                data.setdefault("tokens", {})
                return data
        except Exception:
            pass
        return {"mappings": {}, "tokens": {}}

    def save(self, payload: dict[str, Any]) -> None:
        self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
        self.fallback_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


class GoogleDriveService:
    def __init__(
        self,
        *,
        client_id: str = "",
        client_secret: str = "",
        redirect_uri: str = "",
        default_folder_name: str = "OSCE Medical Library",
        store: DriveStateStore | None = None,
    ) -> None:
        self.client_id = client_id.strip()
        self.client_secret = client_secret.strip()
        self.redirect_uri = redirect_uri.strip()
        self.default_folder_name = default_folder_name.strip() or "OSCE Medical Library"
        self.store = store or DriveStateStore(Path(".state/drive_medical_library.json"))

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.redirect_uri)

    def build_authorization_url(self, state: str = "osce_gdrive_oauth") -> str:
        if not self.is_configured:
            raise ValueError("Kredensial OAuth Google Drive belum lengkap (client_id, client_secret, redirect_uri).")
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": DRIVE_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
        return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"

    def exchange_code_for_tokens(self, code: str) -> dict[str, Any]:
        if not self.is_configured:
            raise ValueError("Kredensial OAuth Google Drive belum lengkap.")
        payload = urllib.parse.urlencode(
            {
                "code": code,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri,
                "grant_type": "authorization_code",
            }
        ).encode("utf-8")
        # Keep OAuth tokens in Streamlit session state; do not persist them unencrypted.
        return self._post_form(GOOGLE_TOKEN_URL, payload)

    def refresh_access_token(self, refresh_token: str) -> dict[str, Any]:
        if not self.is_configured or not refresh_token:
            raise ValueError("Refresh token atau konfigurasi OAuth tidak tersedia.")
        payload = urllib.parse.urlencode(
            {
                "refresh_token": refresh_token,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        refreshed = self._post_form(GOOGLE_TOKEN_URL, payload)
        merged = dict(refreshed)
        merged["refresh_token"] = refreshed.get("refresh_token") or refresh_token
        return merged

    def resolve_folder_id(self, access_token: str, folder_id: str, folder_name: str) -> str:
        if folder_id.strip():
            return folder_id.strip()
        target_name = (folder_name or self.default_folder_name).replace("'", "\\'")
        query = (
            f"name = '{target_name}' and "
            "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        )
        params = urllib.parse.urlencode({"q": query, "fields": "files(id,name)", "pageSize": 10})
        data = self._get_json(f"{GOOGLE_DRIVE_API}/files?{params}", access_token)
        files = data.get("files", [])
        if not files:
            raise RuntimeError(
                f"Folder Google Drive '{folder_name or self.default_folder_name}' tidak ditemukan."
            )
        return str(files[0]["id"])

    def list_medical_files(self, access_token: str, folder_id: str) -> list[dict[str, Any]]:
        escaped_folder = folder_id.replace("'", "\\'")
        query = f"'{escaped_folder}' in parents and trashed = false"
        results: list[dict[str, Any]] = []
        page_token = None
        while True:
            query_params = {
                "q": query,
                "fields": "nextPageToken,files(id,name,mimeType,md5Checksum,size,modifiedTime,webViewLink)",
                "pageSize": 1000,
            }
            if page_token:
                query_params["pageToken"] = page_token
            params = urllib.parse.urlencode(query_params)
            data = self._get_json(f"{GOOGLE_DRIVE_API}/files?{params}", access_token)
            for item in data.get("files", []):
                mime = item.get("mimeType", "")
                name = item.get("name", "")
                if mime in SUPPORTED_MIME_TYPES or name.lower().endswith((".pdf", ".docx", ".txt", ".md")):
                    results.append(item)
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return results

    def download_file_bytes(self, access_token: str, file_id: str) -> bytes:
        url = f"{GOOGLE_DRIVE_API}/files/{urllib.parse.quote(file_id, safe='')}?alt=media"
        req = Request(url, headers={"Authorization": f"Bearer {access_token}"})
        try:
            with urlopen(req, timeout=60) as resp:
                return resp.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Drive download error ({exc.code}): {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Drive network error: {exc.reason}") from exc

    def _get_json(self, url: str, access_token: str) -> dict[str, Any]:
        req = Request(url, headers={"Authorization": f"Bearer {access_token}"})
        try:
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Google Drive API error ({exc.code}): {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Google Drive network error: {exc.reason}") from exc

    def _post_form(self, url: str, body: bytes) -> dict[str, Any]:
        req = Request(
            url,
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Google OAuth error ({exc.code}): {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Google OAuth network error: {exc.reason}") from exc