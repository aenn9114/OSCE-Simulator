"""Ekstraksi dan peringkasan materi CSL untuk OSCE Simulator."""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Iterable


def _extract_text(uploaded_file) -> tuple[str, str | None]:
    name = getattr(uploaded_file, "name", "file_upload")
    ext = Path(name).suffix.lower()
    raw = uploaded_file.getvalue()
    if ext in {".txt", ".md"}:
        return raw.decode("utf-8", errors="replace").strip(), None
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            return "\n".join(page.extract_text() or "" for page in reader.pages).strip(), None
        except Exception as exc:
            return "", f"{name}: gagal membaca PDF ({exc})"
    if ext == ".docx":
        try:
            from docx import Document
            doc = Document(io.BytesIO(raw))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    paragraphs.append(" | ".join(cell.text.strip() for cell in row.cells))
            return "\n".join(paragraphs).strip(), None
        except Exception as exc:
            return "", f"{name}: gagal membaca DOCX ({exc})"
    return "", f"{name}: format tidak didukung; gunakan TXT, MD, PDF, atau DOCX."


def _summarize_with_gemini(text: str, max_chars: int) -> str:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY belum tersedia.")
    from google import genai
    from google.genai import types
    model = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip().removeprefix("models/")
    client = genai.Client(api_key=api_key)
    prompt = f"""Ubah materi CSL berikut menjadi inti poin untuk bank kasus OSCE dokter umum.
Pertahankan fakta, angka, dosis, kriteria diagnosis, red flags, pemeriksaan, tatalaksana, kontraindikasi, dan indikasi rujukan yang tertulis.
Jangan menambahkan informasi yang tidak ada dalam sumber. Jika bagian tidak tersedia, jangan mengarang.
Gunakan Bahasa Indonesia, heading ringkas, dan bullet yang mudah diedit. Maksimal sekitar {max_chars} karakter.
Jika ada beberapa topik, pisahkan dengan format: === KASUS: Nama Topik ===.

MATERI SUMBER:
{text[:60000]}
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    result = (response.text or "").strip()
    if not result:
        raise RuntimeError("Model tidak mengembalikan ringkasan.")
    return result[:max_chars]


def konversi_upload_csl_ke_inti(uploaded_files: Iterable, max_karakter_per_file: int = 2200) -> tuple[str, list[str]]:
    """Ekstrak lalu ringkas tiap file; jika AI gagal, gunakan teks sumber terpotong."""
    outputs: list[str] = []
    warnings: list[str] = []
    for file in uploaded_files or []:
        name = getattr(file, "name", "file_upload")
        source, warning = _extract_text(file)
        if warning:
            warnings.append(warning)
            continue
        if not source:
            warnings.append(f"{name}: tidak ditemukan teks yang dapat diekstrak.")
            continue
        try:
            summary = _summarize_with_gemini(source, max_karakter_per_file)
        except Exception as exc:
            summary = source[:max_karakter_per_file]
            warnings.append(f"{name}: ringkasan AI tidak tersedia; teks sumber dipotong. Detail: {exc}")
        outputs.append(f"=== KASUS: {Path(name).stem} ===\n{summary}")
    return "\n\n".join(outputs).strip(), warnings
