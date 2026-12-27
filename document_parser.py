"""Cloud-friendly text extraction for Medical Library documents.

This parser runs in the hosted Streamlit runtime. It extracts text from
text-based PDF, DOCX, TXT, and Markdown. Scanned PDFs are flagged for OCR review.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any


def _clean_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in (text or "").replace("\x00", " ").splitlines()]
    return "\n".join(line for line in lines if line).strip()


def extract_document(file_name: str, mime_type: str, file_bytes: bytes) -> tuple[list[dict[str, Any]], list[str], int | None]:
    suffix = Path(file_name).suffix.lower()
    warnings: list[str] = []
    pages: list[dict[str, Any]] = []

    if suffix == ".pdf" or mime_type == "application/pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("pypdf belum terpasang. Tambahkan pypdf ke requirements.txt.") from exc
        reader = PdfReader(BytesIO(file_bytes))
        for index, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                pages.append({"page": index, "section_title": "", "content": text})
        if not pages:
            warnings.append("Tidak ada teks yang dapat diekstrak; kemungkinan PDF hasil scan dan membutuhkan OCR.")
        elif len(pages) < max(1, round(len(reader.pages) * 0.5)):
            warnings.append("Banyak halaman tidak memiliki teks hasil ekstraksi; verifikasi OCR diperlukan.")
        return pages, warnings, len(reader.pages)

    if suffix == ".docx" or "wordprocessingml.document" in mime_type:
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("python-docx belum terpasang. Tambahkan python-docx ke requirements.txt.") from exc
        doc = Document(BytesIO(file_bytes))
        parts: list[str] = []
        for paragraph in doc.paragraphs:
            txt = _clean_text(paragraph.text)
            if txt:
                parts.append(txt)
        for table_index, table in enumerate(doc.tables, start=1):
            parts.append(f"[Tabel {table_index}]")
            for row in table.rows:
                cells = [_clean_text(cell.text).replace("|", "/") for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        content = "\n".join(parts).strip()
        if content:
            pages.append({"page": None, "section_title": "Isi dokumen DOCX", "content": content})
        else:
            warnings.append("Dokumen DOCX tidak menghasilkan teks.")
        warnings.append("Nomor halaman DOCX tidak dapat dipetakan secara andal; halaman ditandai NR.")
        return pages, warnings, None

    if suffix in {".txt", ".md"} or mime_type in {"text/plain", "text/markdown"}:
        try:
            content = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = file_bytes.decode("utf-8", errors="replace")
            warnings.append("Ada karakter yang diganti saat decoding; verifikasi dokumen.")
        content = _clean_text(content)
        if content:
            pages.append({"page": None, "section_title": "Isi dokumen", "content": content})
        else:
            warnings.append("Dokumen tidak menghasilkan teks.")
        return pages, warnings, None

    raise ValueError(f"Format belum didukung untuk indexing otomatis: {mime_type or suffix}")


def chunk_pages(pages: list[dict[str, Any]], max_chars: int = 1400, overlap: int = 180) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    max_chars = max(400, int(max_chars))
    overlap = max(0, min(int(overlap), max_chars // 3))
    for item in pages:
        text = _clean_text(str(item.get("content") or ""))
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + max_chars)
            if end < len(text):
                boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
                if boundary > start + max_chars // 2:
                    end = boundary + 1
            part = text[start:end].strip()
            if len(part) >= 30:
                chunks.append({
                    "page_start": item.get("page"),
                    "page_end": item.get("page"),
                    "section_title": item.get("section_title") or None,
                    "content": part,
                })
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks
