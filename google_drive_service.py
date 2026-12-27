from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Callable, Protocol
from urllib.parse import urlencode

import requests

SUPPORTED_DRIVE_MIMES: dict[str, str] = {
    "application/pdf": "PDF",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "DOCX",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PPTX",
    "text/plain": "TXT",
    "application/vnd.google-apps.document": "Google Doc",
    "application/vnd.google-apps.presentation": "Google Slides",
}

EXPORT_MIME_MAP: dict[str, tuple[str, str]] = {
    "application/vnd.google-apps.document": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".docx",
    ),
    "application/vnd.google-apps.presentation": (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".pptx",
    ),
}

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"


class RagflowSyncAdapter(Protocol):
    """Kontrak sinkronisasi ke RAGFlow (diimplementasikan di ragflow_service.py)."""

    def upload_or_update_document(
        self,
        *,
        dataset_id: str,
        filename: str,
        content: bytes,
        mime_type: str,
        existing_doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str: ...

    def disable_or_delete_document(self, *, dataset_id: str, document_id: str) -> None: ...


@dataclass
class DriveMappingEntry:
    drive_file_id: str
    name: str
    mime_type: str
    category: str = "Umum"
    size_bytes: int = 0
    modified_time: str = ""
    checksum: str = ""
    ragflow_document_id: str | None = None
    sync_status: str = "pending"  # pending | synced | updated | deleted | error
    last_synced_at: str = ""
    last_error: str = ""


@dataclass
class SyncReport:
    started_at: str
    finished_at: str = ""
    folder_id: str = ""
    folder_name: str = "OSCE Medical Library"
    total_files: int = 0
    uploaded: int = 0
    updated: int = 0
    skipped: int = 0
    deleted_or_disabled: int = 0
    errors: list[str] = field(default_factory=list)


class DriveStateStore:
    """Penyimpanan pemetaan Drive <-> RAGFlow (default JSON; siap diganti DB di cloud)."""

    def __init__(
        self,
        fallback_path: Path | None = None,
        loader: Callable[[], dict[str, Any] | None] | None = None,
        saver: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.fallback_path = fallback_path
        self._loader = loader
        self._saver = saver

    def load(self) -> dict[str, Any]:
        if self._loader is not None:
            data = self._loader()
            if isinstance(data, dict):
                return data
        if self.fallback_path and self.fallback_path.exists():
            try:
                return json.loads(self.fallback_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save(self, payload: dict[str, Any]) -> None:
        if self._saver is not None:
            self._saver(payload)
            return
        if self.fallback_path:
            self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
            self.fallback_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


class GoogleDriveService:
    """Layanan OAuth 2.0, daftar folder/file, diff checksum, dan sinkronisasi ke RAGFlow."""

    def __init__(
        self,
        *,
        client_id: str = "",
        client_secret: str = "",
        redirect_uri: str = "",
        default_folder_name: str = "OSCE Medical Library",
        store: DriveStateStore | None = None,
        timeout: int = 30,
    ) -> None:
        self.client_id = (client_id or "").strip()
        self.client_secret = (client_secret or "").strip()
        self.redirect_uri = (redirect_uri or "").strip()
        self.default_folder_name = (default_folder_name or "OSCE Medical Library").strip()
        self.timeout = timeout
        self.store = store or DriveStateStore()

    def is_oauth_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.redirect_uri)

    def build_auth_url(self, state: str = "osce-drive-auth", *, prefer_scoped: bool = True) -> str:
        # Gunakan scope paling minimal yang sesuai kebutuhan folder target.
        scope = (
            "https://www.googleapis.com/auth/drive.file"
            if prefer_scoped
            else "https://www.googleapis.com/auth/drive.readonly"
        )
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": scope,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
        return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"

    def exchange_code_for_tokens(self, code: str) -> dict[str, Any]:
        if not self.is_oauth_configured():
            raise ValueError("Konfigurasi Google OAuth belum lengkap (client_id, client_secret, redirect_uri).")
        resp = requests.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": (code or "").strip(),
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri,
                "grant_type": "authorization_code",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def refresh_access_token(self, refresh_token: str) -> dict[str, Any]:
        if not self.is_oauth_configured():
            raise ValueError("Konfigurasi Google OAuth belum lengkap.")
        resp = requests.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": (refresh_token or "").strip(),
                "grant_type": "refresh_token",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def _headers(self, access_token: str) -> dict[str, str]:
        token = (access_token or "").strip()
        if not token:
            raise ValueError("Google Drive access token kosong.")
        return {"Authorization": f"Bearer {token}"}

    def check_connection(self, access_token: str) -> tuple[bool, str]:
        try:
            resp = requests.get(
                f"{DRIVE_API_BASE}/about",
                headers=self._headers(access_token),
                params={"fields": "user(displayName,emailAddress)"},
                timeout=min(self.timeout, 15),
            )
            resp.raise_for_status()
            user = (resp.json() or {}).get("user") or {}
            email = user.get("emailAddress") or user.get("displayName") or "Terhubung"
            return True, f"Terhubung ({email})"
        except Exception as exc:
            return False, f"Gagal terhubung: {exc}"

    def list_folders(self, access_token: str, limit: int = 50) -> list[dict[str, str]]:
        query = "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        resp = requests.get(
            f"{DRIVE_API_BASE}/files",
            headers=self._headers(access_token),
            params={
                "q": query,
                "pageSize": limit,
                "fields": "files(id,name,modifiedTime)",
                "orderBy": "name",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        files = (resp.json() or {}).get("files") or []
        return [{"id": f["id"], "name": f["name"], "modifiedTime": f.get("modifiedTime", "")} for f in files]

    def resolve_library_folder(self, access_token: str, folder_id: str | None = None) -> dict[str, str]:
        if folder_id:
            resp = requests.get(
                f"{DRIVE_API_BASE}/files/{folder_id}",
                headers=self._headers(access_token),
                params={"fields": "id,name,modifiedTime"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json() or {}
            return {"id": data.get("id", folder_id), "name": data.get("name", self.default_folder_name)}

        folders = self.list_folders(access_token, limit=100)
        for f in folders:
            if f["name"].strip().lower() == self.default_folder_name.lower():
                return {"id": f["id"], "name": f["name"]}
        raise FileNotFoundError(f"Folder '{self.default_folder_name}' tidak ditemukan di Google Drive.")

    def list_supported_files(self, access_token: str, folder_id: str) -> list[dict[str, Any]]:
        mime_clauses = " or ".join(f"mimeType = '{m}'" for m in SUPPORTED_DRIVE_MIMES)
        query = f"'{folder_id}' in parents and trashed = false and ({mime_clauses})"
        items: list[dict[str, Any]] = []
        page_token: str | None = None

        while True:
            params: dict[str, Any] = {
                "q": query,
                "pageSize": 100,
                "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime,md5Checksum,version)",
                "orderBy": "name",
            }
            if page_token:
                params["pageToken"] = page_token
            resp = requests.get(
                f"{DRIVE_API_BASE}/files",
                headers=self._headers(access_token),
                params=params,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            body = resp.json() or {}
            for f in body.get("files") or []:
                mime = f.get("mimeType", "")
                items.append({
                    "id": f["id"],
                    "name": f.get("name", "untitled"),
                    "mimeType": mime,
                    "format": SUPPORTED_DRIVE_MIMES.get(mime, "FILE"),
                    "size": int(f.get("size") or 0),
                    "modifiedTime": f.get("modifiedTime", ""),
                    "checksum": f.get("md5Checksum") or str(f.get("version") or ""),
                })
            page_token = body.get("nextPageToken")
            if not page_token:
                break
        return items

    def download_file_bytes(self, access_token: str, file_id: str, mime_type: str) -> tuple[bytes, str, str]:
        headers = self._headers(access_token)
        if mime_type in EXPORT_MIME_MAP:
            export_mime, ext = EXPORT_MIME_MAP[mime_type]
            resp = requests.get(
                f"{DRIVE_API_BASE}/files/{file_id}/export",
                headers=headers,
                params={"mimeType": export_mime},
                timeout=max(self.timeout, 60),
            )
            resp.raise_for_status()
            content = resp.content
            checksum = hashlib.md5(content).hexdigest()
            return content, export_mime, f"{ext}:{checksum}"

        resp = requests.get(
            f"{DRIVE_API_BASE}/files/{file_id}",
            headers=headers,
            params={"alt": "media"},
            timeout=max(self.timeout, 60),
        )
        resp.raise_for_status()
        content = resp.content
        checksum = hashlib.md5(content).hexdigest()
        return content, mime_type, checksum

    @staticmethod
    def infer_category(filename: str) -> str:
        low = (filename or "").lower()
        if any(k in low for k in ("guideline", "pnpk", "pedoman", "who", "kemenkes")):
            return "Guideline"
        if any(k in low for k in ("jurnal", "journal", " Lancet", "nejm", "ijccm")):
            return "Jurnal"
        if any(k in low for k in ("ppt", "slide", "kuliah", "blok")):
            return "Materi Kuliah"
        if any(k in low for k in ("osce", "checklist", "rubrik", "skdi")):
            return "OSCE & SKDI"
        return "Buku Ajar"

    def load_mappings(self) -> dict[str, DriveMappingEntry]:
        raw = self.store.load()
        entries = raw.get("mappings") if isinstance(raw, dict) else {}
        result: dict[str, DriveMappingEntry] = {}
        if isinstance(entries, dict):
            for k, v in entries.items():
                if isinstance(v, dict):
                    result[k] = DriveMappingEntry(
                        drive_file_id=v.get("drive_file_id", k),
                        name=v.get("name", ""),
                        mime_type=v.get("mime_type", ""),
                        category=v.get("category", "Umum"),
                        size_bytes=int(v.get("size_bytes") or 0),
                        modified_time=v.get("modified_time", ""),
                        checksum=v.get("checksum", ""),
                        ragflow_document_id=v.get("ragflow_document_id"),
                        sync_status=v.get("sync_status", "pending"),
                        last_synced_at=v.get("last_synced_at", ""),
                        last_error=v.get("last_error", ""),
                    )
        return result

    def save_mappings(
        self,
        mappings: dict[str, DriveMappingEntry],
        *,
        folder_id: str,
        folder_name: str,
        last_sync_at: str,
        last_error: str = "",
    ) -> None:
        payload = {
            "folder_id": folder_id,
            "folder_name": folder_name,
            "last_sync_at": last_sync_at,
            "last_error": last_error,
            "mappings": {k: asdict(v) for k, v in mappings.items()},
        }
        self.store.save(payload)

    def sync_to_ragflow(
        self,
        *,
        access_token: str,
        folder_id: str,
        folder_name: str,
        dataset_id: str,
        ragflow_adapter: RagflowSyncAdapter,
    ) -> tuple[dict[str, DriveMappingEntry], SyncReport]:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        report = SyncReport(started_at=now_iso, folder_id=folder_id, folder_name=folder_name)
        mappings = self.load_mappings()

        files = self.list_supported_files(access_token, folder_id)
        report.total_files = len(files)
        seen_ids: set[str] = set()

        for f in files:
            fid = f["id"]
            seen_ids.add(fid)
            prev = mappings.get(fid)
            remote_sig = f"{f.get('modifiedTime','')}|{f.get('checksum','')}|{f.get('size',0)}"
            prev_sig = (
                f"{prev.modified_time}|{prev.checksum}|{prev.size_bytes}"
                if prev
                else ""
            )

            if prev and prev.ragflow_document_id and remote_sig == prev_sig and prev.sync_status != "error":
                prev.sync_status = "synced"
                report.skipped += 1
                continue

            try:
                content, eff_mime, dl_checksum = self.download_file_bytes(access_token, fid, f["mimeType"])
                doc_id = ragflow_adapter.upload_or_update_document(
                    dataset_id=dataset_id,
                    filename=f["name"],
                    content=content,
                    mime_type=eff_mime,
                    existing_doc_id=prev.ragflow_document_id if prev else None,
                    metadata={
                        "drive_file_id": fid,
                        "folder_name": folder_name,
                        "modified_time": f.get("modifiedTime", ""),
                        "checksum": f.get("checksum") or dl_checksum,
                    },
                )
                is_update = bool(prev and prev.ragflow_document_id)
                mappings[fid] = DriveMappingEntry(
                    drive_file_id=fid,
                    name=f["name"],
                    mime_type=f["mimeType"],
                    category=self.infer_category(f["name"]),
                    size_bytes=f.get("size", len(content)),
                    modified_time=f.get("modifiedTime", ""),
                    checksum=f.get("checksum") or dl_checksum,
                    ragflow_document_id=doc_id,
                    sync_status="updated" if is_update else "synced",
                    last_synced_at=now_iso,
                    last_error="",
                )
                if is_update:
                    report.updated += 1
                else:
                    report.uploaded += 1
            except Exception as exc:
                err_msg = f"{f['name']}: {exc}"
                report.errors.append(err_msg)
                entry = prev or DriveMappingEntry(
                    drive_file_id=fid,
                    name=f["name"],
                    mime_type=f["mimeType"],
                    category=self.infer_category(f["name"]),
                )
                entry.sync_status = "error"
                entry.last_error = str(exc)
                mappings[fid] = entry

        # Nonaktifkan/hapus dokumen di RAGFlow jika file di Drive terhapus.
        for fid, entry in list(mappings.items()):
            if fid not in seen_ids and entry.sync_status != "deleted":
                try:
                    if entry.ragflow_document_id:
                        ragflow_adapter.disable_or_delete_document(
                            dataset_id=dataset_id,
                            document_id=entry.ragflow_document_id,
                        )
                    entry.sync_status = "deleted"
                    entry.last_synced_at = now_iso
                    entry.last_error = ""
                    report.deleted_or_disabled += 1
                except Exception as exc:
                    err_msg = f"Hapus/nonaktif {entry.name}: {exc}"
                    report.errors.append(err_msg)
                    entry.sync_status = "error"
                    entry.last_error = str(exc)

        report.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        combined_err = " | ".join(report.errors[:3])
        self.save_mappings(
            mappings,
            folder_id=folder_id,
            folder_name=folder_name,
            last_sync_at=report.finished_at,
            last_error=combined_err,
        )
        return mappings, report