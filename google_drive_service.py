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
FOLDER_MIME = "application/vnd.google-apps.folder"
GOOGLE_DOC_MIME = "application/vnd.google-apps.document"

SUPPORTED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
    "text/markdown": ".md",
    GOOGLE_DOC_MIME: ".pdf",  # Google Docs diekspor menjadi PDF sebelum parsing.
}
SUPPORTED_SUFFIXES = (".pdf", ".docx", ".txt", ".md")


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
        self.fallback_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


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
            "include_granted_scopes": "true",
            "state": state,
        }
        return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"

    def exchange_code_for_tokens(self, code: str) -> dict[str, Any]:
        if not self.is_configured:
            raise ValueError("Kredensial OAuth Google Drive belum lengkap.")
        payload = urllib.parse.urlencode({
            "code": code,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "redirect_uri": self.redirect_uri,
            "grant_type": "authorization_code",
        }).encode("utf-8")
        return self._post_form(GOOGLE_TOKEN_URL, payload)

    def refresh_access_token(self, refresh_token: str) -> dict[str, Any]:
        if not self.is_configured or not refresh_token:
            raise ValueError("Refresh token atau konfigurasi OAuth tidak tersedia. Hubungkan Google Drive kembali.")
        payload = urllib.parse.urlencode({
            "refresh_token": refresh_token,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "grant_type": "refresh_token",
        }).encode("utf-8")
        refreshed = self._post_form(GOOGLE_TOKEN_URL, payload)
        refreshed["refresh_token"] = refreshed.get("refresh_token") or refresh_token
        return refreshed

    @staticmethod
    def _escape_query_value(value: str) -> str:
        return (value or "").replace("\\", "\\\\").replace("'", "\\'")

    def _list_api_files(self, access_token: str, query: str, *, page_size: int = 1000, fields: str | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": query,
                "pageSize": min(max(int(page_size), 1), 1000),
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
                "corpora": "allDrives",
                "spaces": "drive",
                "fields": fields or (
                    "nextPageToken,incompleteSearch,files(id,name,mimeType,parents,driveId,"
                    "md5Checksum,size,modifiedTime,webViewLink,shortcutDetails)"
                ),
            }
            if page_token:
                params["pageToken"] = page_token
            url = f"{GOOGLE_DRIVE_API}/files?{urllib.parse.urlencode(params)}"
            data = self._get_json(url, access_token)
            results.extend(data.get("files", []))
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return results

    def get_account_info(self, access_token: str) -> dict[str, Any]:
        params = urllib.parse.urlencode({"fields": "user(displayName,emailAddress),storageQuota"})
        return self._get_json(f"{GOOGLE_DRIVE_API}/about?{params}", access_token)

    def get_folder_info(self, access_token: str, folder_id: str) -> dict[str, Any]:
        params = urllib.parse.urlencode({
            "fields": "id,name,mimeType,parents,driveId,webViewLink,trashed",
            "supportsAllDrives": "true",
        })
        return self._get_json(f"{GOOGLE_DRIVE_API}/files/{urllib.parse.quote(folder_id, safe='')}?{params}", access_token)

    def find_folders_by_name(self, access_token: str, folder_name: str) -> list[dict[str, Any]]:
        name = self._escape_query_value(folder_name.strip())
        if not name:
            raise ValueError("Nama folder belum diisi.")
        query = f"name = '{name}' and mimeType = '{FOLDER_MIME}' and trashed = false"
        return self._list_api_files(
            access_token,
            query,
            page_size=100,
            fields="nextPageToken,incompleteSearch,files(id,name,mimeType,parents,driveId,webViewLink)",
        )

    def list_accessible_folders(self, access_token: str, limit: int = 200) -> list[dict[str, Any]]:
        query = f"mimeType = '{FOLDER_MIME}' and trashed = false"
        folders = self._list_api_files(
            access_token,
            query,
            page_size=min(max(limit, 1), 1000),
            fields="nextPageToken,incompleteSearch,files(id,name,mimeType,parents,driveId,webViewLink)",
        )
        return folders[:limit]

    def resolve_folder_id(self, access_token: str, folder_id: str, folder_name: str) -> str:
        supplied_id = (folder_id or "").strip()
        if supplied_id:
            info = self.get_folder_info(access_token, supplied_id)
            if info.get("trashed"):
                raise RuntimeError(f"Folder ID {supplied_id} berada di Trash Google Drive.")
            if info.get("mimeType") != FOLDER_MIME:
                raise RuntimeError(f"ID yang dimasukkan bukan folder (nama: {info.get('name', 'tidak diketahui')}).")
            return str(info["id"])

        target = (folder_name or self.default_folder_name).strip()
        matches = self.find_folders_by_name(access_token, target)
        if not matches:
            raise RuntimeError(
                f"Folder '{target}' tidak ditemukan pada Drive yang dapat diakses akun ini. "
                "Klik 'Lihat folder yang dapat diakses' untuk memeriksa nama dan ID folder."
            )
        if len(matches) > 1:
            choices = "; ".join(f"{x.get('name')} (ID: {x.get('id')}, driveId: {x.get('driveId', 'My Drive')})" for x in matches[:5])
            raise RuntimeError(
                f"Ditemukan {len(matches)} folder dengan nama '{target}'. Isi Folder ID secara manual. "
                f"Pilihan: {choices}"
            )
        return str(matches[0]["id"])

    @staticmethod
    def _is_supported(item: dict[str, Any]) -> bool:
        mime = str(item.get("mimeType") or "")
        name = str(item.get("name") or "").lower()
        return mime in SUPPORTED_MIME_TYPES or name.endswith(SUPPORTED_SUFFIXES)

    def inspect_medical_folder(self, access_token: str, folder_id: str, recursive: bool = True) -> dict[str, Any]:
        """List supported files, nested folders, and unsupported files with shared-drive support."""
        pending = [folder_id]
        seen_folders: set[str] = set()
        supported: list[dict[str, Any]] = []
        unsupported: list[dict[str, Any]] = []
        subfolders: list[dict[str, Any]] = []
        folder_errors: list[str] = []

        while pending:
            current_id = pending.pop(0)
            if current_id in seen_folders:
                continue
            seen_folders.add(current_id)
            query = f"'{self._escape_query_value(current_id)}' in parents and trashed = false"
            try:
                children = self._list_api_files(access_token, query)
            except Exception as exc:
                folder_errors.append(f"Folder ID {current_id}: {exc}")
                continue
            for item in children:
                if item.get("mimeType") == FOLDER_MIME:
                    subfolders.append(item)
                    if recursive:
                        pending.append(str(item.get("id")))
                elif self._is_supported(item):
                    supported.append(item)
                else:
                    unsupported.append(item)

        return {
            "files": supported,
            "supported_count": len(supported),
            "unsupported": unsupported,
            "unsupported_count": len(unsupported),
            "subfolders": subfolders,
            "subfolder_count": len(subfolders),
            "folders_scanned": len(seen_folders),
            "folder_errors": folder_errors,
        }

    def list_medical_files(self, access_token: str, folder_id: str, recursive: bool = True) -> list[dict[str, Any]]:
        return self.inspect_medical_folder(access_token, folder_id, recursive=recursive)["files"]

    def download_file_bytes(self, access_token: str, file_id: str, mime_type: str = "") -> bytes:
        quoted_id = urllib.parse.quote(file_id, safe="")
        if mime_type == GOOGLE_DOC_MIME:
            params = urllib.parse.urlencode({"mimeType": "application/pdf"})
            url = f"{GOOGLE_DRIVE_API}/files/{quoted_id}/export?{params}"
        else:
            params = urllib.parse.urlencode({"alt": "media", "supportsAllDrives": "true"})
            url = f"{GOOGLE_DRIVE_API}/files/{quoted_id}?{params}"
        req = Request(url, headers={"Authorization": f"Bearer {access_token}"})
        try:
            with urlopen(req, timeout=90) as resp:
                return resp.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Drive download/export error ({exc.code}): {detail[:1200]}") from exc
        except URLError as exc:
            raise RuntimeError(f"Drive network error: {exc.reason}") from exc

    def _get_json(self, url: str, access_token: str) -> dict[str, Any]:
        req = Request(url, headers={"Authorization": f"Bearer {access_token}"})
        try:
            with urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            try:
                parsed = json.loads(detail)
                message = parsed.get("error", {}).get("message", detail)
                reasons = [e.get("reason") for e in parsed.get("error", {}).get("errors", []) if e.get("reason")]
                if reasons:
                    message += f" (reason: {', '.join(reasons)})"
            except Exception:
                message = detail
            raise RuntimeError(f"Google Drive API error ({exc.code}): {message[:1200]}") from exc
        except URLError as exc:
            raise RuntimeError(f"Google Drive network error: {exc.reason}") from exc

    def _post_form(self, url: str, body: bytes) -> dict[str, Any]:
        req = Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
        try:
            with urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            try:
                parsed = json.loads(detail)
                message = parsed.get("error_description") or parsed.get("error") or detail
            except Exception:
                message = detail
            raise RuntimeError(f"Google OAuth error ({exc.code}): {str(message)[:1200]}") from exc
        except URLError as exc:
            raise RuntimeError(f"Google OAuth network error: {exc.reason}") from exc
