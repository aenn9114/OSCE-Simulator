"""Cloud Medical Library database access and retrieval for OSCE Simulator.

This module deliberately connects to Neon over DATABASE_URL. It does not load
embedding models or process documents on the user's computer.
"""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from typing import Any, Iterator


SCHEMA = "medical_library"


def resolve_database_url(secrets_obj: Any = None) -> str:
    """Read DATABASE_URL from environment, flat Streamlit Secrets, or [neon]."""
    value = (os.getenv("DATABASE_URL") or "").strip()
    if value:
        return value
    if secrets_obj is None:
        try:
            import streamlit as st
            secrets_obj = st.secrets
        except Exception:
            secrets_obj = None
    if secrets_obj is None:
        return ""
    try:
        value = str(secrets_obj.get("DATABASE_URL", "") or "").strip()
        if value:
            return value
    except Exception:
        pass
    try:
        neon_section = secrets_obj.get("neon", {})
        if hasattr(neon_section, "get"):
            return str(neon_section.get("DATABASE_URL", "") or "").strip()
        if isinstance(neon_section, dict):
            return str(neon_section.get("DATABASE_URL", "") or "").strip()
    except Exception:
        pass
    return ""


@contextmanager
def _connect(database_url: str) -> Iterator[Any]:
    if not database_url:
        raise RuntimeError("DATABASE_URL belum diatur pada Streamlit Secrets.")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("Dependensi psycopg belum terpasang. Tambahkan psycopg[binary] pada requirements.txt.") from exc
    # Neon requires TLS. sslmode=require is appended only when absent.
    dsn = database_url
    if "sslmode=" not in dsn:
        dsn += "&sslmode=require" if "?" in dsn else "?sslmode=require"
    conn = psycopg.connect(
        dsn,
        connect_timeout=10,
        application_name="osce-streamlit-medical-library",
        row_factory=psycopg.rows.dict_row,
        prepare_threshold=None,
    )
    try:
        yield conn
    finally:
        conn.close()


class NeonMedicalRag:
    def __init__(self, database_url: str = "") -> None:
        self.database_url = (database_url or "").strip()

    @property
    def configured(self) -> bool:
        return bool(self.database_url)

    def health(self) -> dict[str, Any]:
        with _connect(self.database_url) as conn:
            row = conn.execute(
                """SELECT current_database() AS database_name,
                          current_user AS database_role,
                          current_schema() AS current_schema,
                          (SELECT extversion FROM pg_extension WHERE extname='vector') AS pgvector_version,
                          has_schema_privilege(current_user, 'medical_library', 'USAGE') AS schema_access"""
            ).fetchone()
            counts = conn.execute(
                """SELECT
                     (SELECT COUNT(*) FROM medical_library.medical_documents) AS document_count,
                     (SELECT COUNT(*) FROM medical_library.medical_chunks) AS chunk_count"""
            ).fetchone()
        result = {**dict(row), **dict(counts)}
        result["application_role_ok"] = result.get("database_role") == "osce_medical_library_app"
        return result

    def list_documents(self, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with _connect(self.database_url) as conn:
            rows = conn.execute(
                """SELECT id, drive_file_id, file_name, mime_type, drive_web_view_link,
                          file_size_bytes, drive_modified_time, processing_status,
                          page_count, error_message, indexed_at, updated_at
                   FROM medical_library.medical_documents
                   ORDER BY updated_at DESC LIMIT %s""",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def scan_drive_metadata(
        self, drive_service: Any, access_token: str, folder_id: str, folder_name: str
    ) -> dict[str, int]:
        """Register/update Drive file metadata. Does not download or OCR file bytes."""
        if not access_token:
            raise RuntimeError("Google Drive belum terhubung. Hubungkan OAuth terlebih dahulu.")
        resolved_id = drive_service.resolve_folder_id(access_token, folder_id, folder_name)
        inspection = drive_service.inspect_medical_folder(access_token, resolved_id, recursive=True)
        files = inspection["files"]
        inserted = updated = unchanged = 0
        with _connect(self.database_url) as conn:
            for item in files:
                drive_id = str(item.get("id") or "").strip()
                name = str(item.get("name") or "Dokumen tanpa nama")
                if not drive_id:
                    continue
                checksum = item.get("md5Checksum")
                modified = item.get("modifiedTime")
                size_raw = item.get("size")
                size = int(size_raw) if str(size_raw or "").isdigit() else None
                mime = item.get("mimeType")
                link = item.get("webViewLink")
                existing = conn.execute(
                    """SELECT id, content_hash,
                              drive_modified_time IS DISTINCT FROM %s::timestamptz AS modified_changed,
                              processing_status
                       FROM medical_library.medical_documents WHERE drive_file_id=%s""",
                    (modified, drive_id),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """INSERT INTO medical_library.medical_documents
                           (drive_file_id, file_name, mime_type, drive_web_view_link,
                            file_size_bytes, drive_modified_time, content_hash, processing_status)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,'pending')""",
                        (drive_id, name, mime, link, size, modified, checksum),
                    )
                    inserted += 1
                else:
                    previous_hash = existing["content_hash"]
                    changed = bool(
                        (checksum and previous_hash and checksum != previous_hash)
                        or existing["modified_changed"]
                    )
                    if changed:
                        conn.execute(
                            "DELETE FROM medical_library.medical_chunks WHERE document_id=%s",
                            (existing["id"],),
                        )
                    conn.execute(
                        """UPDATE medical_library.medical_documents
                           SET file_name=%s, mime_type=%s, drive_web_view_link=%s,
                               file_size_bytes=%s, drive_modified_time=%s,
                               content_hash=%s,
                               processing_status=CASE WHEN %s THEN 'pending' ELSE processing_status END,
                               error_message=CASE WHEN %s THEN NULL ELSE error_message END,
                               updated_at=NOW()
                           WHERE id=%s""",
                        (name, mime, link, size, modified, checksum, changed, changed, existing["id"]),
                    )
                    if changed:
                        updated += 1
                    else:
                        unchanged += 1
            conn.commit()
        folder_info = drive_service.get_folder_info(access_token, resolved_id)
        return {
            "folder_id": resolved_id,
            "folder_name": folder_info.get("name", folder_name or drive_service.default_folder_name),
            "total_seen": len(files),
            "inserted": inserted,
            "changed": updated,
            "unchanged": unchanged,
            "unsupported_count": inspection["unsupported_count"],
            "unsupported_names": [x.get("name", "File tanpa nama") for x in inspection["unsupported"][:15]],
            "subfolder_count": inspection["subfolder_count"],
            "folders_scanned": inspection["folders_scanned"],
            "folder_errors": inspection["folder_errors"],
        }


    def index_pending_drive_files(self, drive_service: Any, access_token: str, max_files: int = 3, max_file_mb: int = 20) -> dict[str, Any]:
        """Download and text-index a small batch from Drive in the hosted Streamlit runtime.

        Text-based PDF/DOCX/TXT/MD are supported. Scanned PDFs are explicitly marked
        needs_review; this method does not pretend OCR has succeeded.
        """
        if not access_token:
            raise RuntimeError("Google Drive belum terhubung.")
        from document_parser import extract_document, chunk_pages
        max_files = max(1, min(int(max_files), 5))
        max_bytes = max(1, int(max_file_mb)) * 1024 * 1024
        with _connect(self.database_url) as conn:
            pending = conn.execute(
                """SELECT id, drive_file_id, file_name, mime_type, file_size_bytes
                   FROM medical_library.medical_documents
                   WHERE processing_status IN ('pending','failed')
                   ORDER BY updated_at ASC LIMIT %s""",
                (max_files,),
            ).fetchall()
        report = {"attempted": 0, "processed": 0, "needs_review": 0, "failed": 0, "chunks": 0, "messages": []}
        for doc in pending:
            report["attempted"] += 1
            doc_id = doc["id"]
            file_name = str(doc["file_name"] or "Dokumen")
            try:
                size = int(doc["file_size_bytes"] or 0)
                if size and size > max_bytes:
                    raise RuntimeError(f"Ukuran file melebihi batas indexing per file ({max_file_mb} MB).")
                with _connect(self.database_url) as conn:
                    conn.execute(
                        "UPDATE medical_library.medical_documents SET processing_status='processing', error_message=NULL, updated_at=NOW() WHERE id=%s",
                        (doc_id,),
                    )
                    conn.commit()
                raw = drive_service.download_file_bytes(
                    access_token, str(doc["drive_file_id"]), str(doc["mime_type"] or "")
                )
                if len(raw) > max_bytes:
                    raise RuntimeError(f"Ukuran unduhan melebihi batas indexing ({max_file_mb} MB).")
                source_mime = str(doc["mime_type"] or "")
                # Google Docs native diekspor menjadi PDF oleh Drive API.
                parse_mime = "application/pdf" if source_mime == "application/vnd.google-apps.document" else source_mime
                parse_name = file_name if file_name.lower().endswith((".pdf", ".docx", ".txt", ".md")) else (
                    f"{file_name}.pdf" if parse_mime == "application/pdf" else file_name
                )
                pages, warnings, page_count = extract_document(parse_name, parse_mime, raw)
                chunks = chunk_pages(pages)
                if not chunks:
                    warning_text = "; ".join(warnings) or "Tidak ada teks yang dapat diekstrak; kemungkinan PDF scan atau dokumen kosong."
                    with _connect(self.database_url) as conn:
                        conn.execute(
                            """UPDATE medical_library.medical_documents
                               SET processing_status='needs_review', page_count=%s,
                                   parser_name='text-parser', parser_version='1',
                                   error_message=%s, updated_at=NOW() WHERE id=%s""",
                            (page_count, warning_text, doc_id),
                        )
                        conn.commit()
                    report["needs_review"] += 1
                    report["messages"].append(f"{file_name}: {warning_text}")
                    continue
                status = "needs_review" if warnings else "processed"
                with _connect(self.database_url) as conn:
                    conn.execute("DELETE FROM medical_library.medical_chunks WHERE document_id=%s", (doc_id,))
                    conn.executemany(
                        """INSERT INTO medical_library.medical_chunks
                           (document_id, chunk_index, page_start, page_end, section_title, content, metadata)
                           VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb)""",
                        [
                            (doc_id, idx, chunk.get("page_start"), chunk.get("page_end"),
                             chunk.get("section_title"), chunk["content"],
                             __import__("json").dumps({"parser": "text-parser-v1", "source": "google_drive"}))
                            for idx, chunk in enumerate(chunks)
                        ],
                    )
                    conn.execute(
                        """UPDATE medical_library.medical_documents
                           SET processing_status=%s, page_count=%s, parser_name='text-parser',
                               parser_version='1', indexed_at=NOW(), error_message=%s, updated_at=NOW()
                           WHERE id=%s""",
                        (status, page_count if page_count is not None else len(pages), "; ".join(warnings) if warnings else None, doc_id),
                    )
                    conn.commit()
                report["chunks"] += len(chunks)
                report["processed" if status == "processed" else "needs_review"] += 1
                if warnings:
                    report["messages"].append(f"{file_name}: " + "; ".join(warnings))
            except Exception as exc:
                with _connect(self.database_url) as conn:
                    conn.execute(
                        "UPDATE medical_library.medical_documents SET processing_status='failed', error_message=%s, updated_at=NOW() WHERE id=%s",
                        (str(exc)[:2000], doc_id),
                    )
                    conn.commit()
                report["failed"] += 1
                report["messages"].append(f"{file_name}: {exc}")
        return report

    def search_keyword(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        top_k = max(1, min(int(top_k), 10))
        terms = re.findall(r"[A-Za-z0-9_]+", query.casefold())
        ts_query = " | ".join(dict.fromkeys(terms))
        if not ts_query:
            return []
        with _connect(self.database_url) as conn:
            rows = conn.execute(
                """SELECT c.id AS chunk_id, d.id AS internal_document_id,
                          d.drive_file_id AS document_id, d.file_name AS document_name,
                          d.drive_web_view_link AS source_url,
                          c.page_start, c.page_end, c.section_title, c.content,
                          ts_rank_cd(c.content_tsv, to_tsquery('simple', %s)) AS relevance
                   FROM medical_library.medical_chunks c
                   JOIN medical_library.medical_documents d ON d.id=c.document_id
                   WHERE (c.content_tsv @@ to_tsquery('simple', %s)
                          OR c.content ILIKE ('%%' || %s || '%%'))
                     AND d.processing_status IN ('processed','needs_review')
                   ORDER BY relevance DESC, d.file_name ASC, c.page_start ASC NULLS LAST
                   LIMIT %s""",
                (ts_query, ts_query, query, top_k),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            p1, p2 = item.pop("page_start"), item.pop("page_end")
            item["page"] = str(p1) if p1 == p2 or p2 is None else f"{p1}-{p2}"
            item["similarity"] = float(item.pop("relevance") or 0.0)
            item["content"] = str(item.get("content") or "")
            results.append(item)
        return results


class NeonMedicalRetriever:
    """Adapter compatible with RagOscePipeline.retrieve_chunks()."""
    def __init__(self, database: NeonMedicalRag) -> None:
        self.database = database

    def retrieve_chunks(
        self, *, dataset_id: str = "medical_library", query: str,
        top_k: int = 5, similarity_threshold: float = 0.0
    ) -> list[dict[str, Any]]:
        # Current live retrieval is PostgreSQL full-text (BM25-style lexical fallback
        # not enabled yet). The vector column/index is ready for cloud embeddings.
        return self.database.search_keyword(query, top_k=top_k)
