from __future__ import annotations

import time
from typing import Any
import requests


class RagflowService:
    """
    Client RAGFlow untuk cek koneksi, sinkronisasi dokumen (upload/update/disable),
    dan retrieval potongan referensi (3-5 chunks) beserta metadata sumber.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: int = 45,
        max_retries: int = 2,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_key = (api_key or "").strip()
        self.timeout = max(5, int(timeout))
        self.max_retries = max(0, int(max_retries))

        if not self.base_url or not self.api_key:
            raise ValueError("RAGFLOW_BASE_URL dan RAGFLOW_API_KEY wajib diisi.")

    def _headers(self, *, json_body: bool = True) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_payload: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        eff_timeout = timeout or self.timeout
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.request(
                    method=method.upper(),
                    url=url,
                    headers=self._headers(json_body=files is None),
                    params=params,
                    json=json_payload,
                    files=files,
                    data=data,
                    timeout=eff_timeout,
                )
                if resp.status_code in (429, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                resp.raise_for_status()
                body = resp.json() if resp.content else {}
                if isinstance(body, dict) and body.get("code") not in (None, 0):
                    raise RuntimeError(f"RAGFlow API error {body.get('code')}: {body.get('message')}")
                return body if isinstance(body, dict) else {"data": body}
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                break

        raise RuntimeError(f"Request RAGFlow gagal ({method} {path}): {last_exc}") from last_exc

    def check_connection(self) -> tuple[bool, str]:
        """Uji konektivitas ke dataset API RAGFlow."""
        try:
            body = self._request_with_retry(
                "GET",
                "/api/v1/datasets",
                params={"page": 1, "page_size": 1},
                timeout=min(self.timeout, 15),
            )
            data = body.get("data")
            count = len(data) if isinstance(data, list) else 0
            return True, f"Terhubung (datasets terdeteksi: {count}+)"
        except Exception as exc:
            return False, f"Gagal terhubung: {exc}"

    def list_documents(self, dataset_id: str, *, keywords: str = "", page_size: int = 100) -> list[dict[str, Any]]:
        clean_ds = (dataset_id or "").strip()
        if not clean_ds:
            raise ValueError("dataset_id RAGFlow kosong.")
        params: dict[str, Any] = {"page": 1, "page_size": page_size}
        if keywords:
            params["keywords"] = keywords
        body = self._request_with_retry("GET", f"/api/v1/datasets/{clean_ds}/documents", params=params)
        data = body.get("data")
        if isinstance(data, dict) and isinstance(data.get("docs"), list):
            return data["docs"]
        if isinstance(data, list):
            return data
        return []

    def upload_or_update_document(
        self,
        *,
        dataset_id: str,
        filename: str,
        content: bytes,
        mime_type: str,
        existing_doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Memenuhi kontrak RagflowSyncAdapter:
        - Jika existing_doc_id ada, hapus/nonaktifkan dokumen lama lalu upload versi baru agar tidak duplikat.
        - Memicu parse/indexing jika endpoint tersedia.
        """
        clean_ds = (dataset_id or "").strip()
        if not clean_ds:
            raise ValueError("RAGFLOW_DATASET_ID belum diatur.")
        if not content:
            raise ValueError(f"Konten dokumen '{filename}' kosong.")

        if existing_doc_id:
            try:
                self.disable_or_delete_document(dataset_id=clean_ds, document_id=existing_doc_id)
            except Exception:
                # Lanjutkan upload baru agar pemetaan tetap dapat diperbarui jika dokumen lama sudah hilang.
                pass

        files = {"file": (filename, content, mime_type or "application/octet-stream")}
        body = self._request_with_retry(
            "POST",
            f"/api/v1/datasets/{clean_ds}/documents",
            files=files,
            timeout=max(self.timeout, 90),
        )

        docs = body.get("data")
        doc_id = ""
        if isinstance(docs, list) and docs:
            first = docs[0] if isinstance(docs[0], dict) else {}
            doc_id = str(first.get("id") or first.get("doc_id") or "").strip()
        elif isinstance(docs, dict):
            doc_id = str(docs.get("id") or docs.get("doc_id") or "").strip()

        if not doc_id:
            # Fallback cari berdasarkan nama file bila respons tidak mengembalikan id langsung.
            for item in self.list_documents(clean_ds, keywords=filename, page_size=20):
                if str(item.get("name") or "") == filename:
                    doc_id = str(item.get("id") or "").strip()
                    break

        if not doc_id:
            raise RuntimeError(f"Upload '{filename}' berhasil tetapi document_id tidak ditemukan pada respons.")

        # Trigger parsing / indexing asinkron (best-effort agar tidak menggagalkan sync jika sudah auto-parse).
        try:
            self._request_with_retry(
                "POST",
                f"/api/v1/datasets/{clean_ds}/chunks",
                json_payload={"document_ids": [doc_id]},
                timeout=30,
            )
        except Exception:
            pass

        return doc_id

    def disable_or_delete_document(self, *, dataset_id: str, document_id: str) -> None:
        """Menghapus atau menonaktifkan dokumen di knowledge base RAGFlow."""
        clean_ds = (dataset_id or "").strip()
        clean_doc = (document_id or "").strip()
        if not clean_ds or not clean_doc:
            return

        # Coba nonaktifkan dulu (status=0) jika didukung; fallback ke DELETE.
        try:
            self._request_with_retry(
                "PUT",
                f"/api/v1/datasets/{clean_ds}/documents/{clean_doc}",
                json_payload={"status": 0},
                timeout=25,
            )
            return
        except Exception:
            pass

        self._request_with_retry(
            "DELETE",
            f"/api/v1/datasets/{clean_ds}/documents",
            json_payload={"ids": [clean_doc]},
            timeout=25,
        )

    def retrieve_chunks(
        self,
        *,
        dataset_id: str,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.2,
    ) -> list[dict[str, Any]]:
        """
        Mengambil 3-5 potongan dokumen paling relevan beserta metadata sumber.
        Tidak mengarang nomor halaman jika tidak ada di metadata chunk.
        """
        clean_ds = (dataset_id or "").strip()
        clean_q = (query or "").strip()
        if not clean_ds or not clean_q:
            return []

        bounded_k = max(1, min(int(top_k), 5))
        body = self._request_with_retry(
            "POST",
            "/api/v1/retrieval",
            json_payload={
                "question": clean_q,
                "dataset_ids": [clean_ds],
                "page": 1,
                "page_size": bounded_k,
                "similarity_threshold": similarity_threshold,
            },
            timeout=self.timeout,
        )

        data = body.get("data") if isinstance(body.get("data"), dict) else {}
        raw_chunks = data.get("chunks")
        if not isinstance(raw_chunks, list):
            return []

        doc_lookup: dict[str, str] = {}
        doc_aggs = data.get("doc_aggs")
        if isinstance(doc_aggs, list):
            for agg in doc_aggs:
                if isinstance(agg, dict):
                    did = str(agg.get("doc_id") or "").strip()
                    dname = str(agg.get("doc_name") or "").strip()
                    if did and dname:
                        doc_lookup[did] = dname

        results: list[dict[str, Any]] = []
        for ch in raw_chunks[:bounded_k]:
            if not isinstance(ch, dict):
                continue
            doc_id = str(ch.get("document_id") or ch.get("doc_id") or "").strip()
            doc_name = str(
                ch.get("document_name")
                or ch.get("doc_name")
                or doc_lookup.get(doc_id)
                or "Dokumen Medical Library"
            ).strip()
            content = str(ch.get("content") or ch.get("content_with_weight") or "").strip()
            if not content:
                continue

            page_val = ch.get("page_num") or ch.get("page")
            page_str = str(page_val).strip() if page_val not in (None, "", []) else ""

            score_val = ch.get("similarity")
            if score_val is None:
                score_val = ch.get("score")

            results.append(
                {
                    "chunk_id": str(ch.get("id") or ""),
                    "document_id": doc_id,
                    "document_name": doc_name,
                    "page": page_str,
                    "similarity": float(score_val) if isinstance(score_val, (int, float)) else None,
                    "content": content[:1200],
                }
            )
        return results