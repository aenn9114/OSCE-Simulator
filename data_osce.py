import io
from pathlib import Path
from typing import Dict, Iterable, List

BASE_DIR = Path(__file__).parent
MATERI_FILE = BASE_DIR / "materi_osce.txt"
MATERI_DIR = BASE_DIR / "materi"

DEFAULT_MATERI_DROP = """
Ketik Materi Yang Anda Inginkan
""".strip()


def muat_materi_dari_disk() -> str:
    """Membaca materi_osce.txt dan file .txt/.md di folder materi/ jika ada."""
    bagian: List[str] = []

    if MATERI_FILE.exists():
        isi = MATERI_FILE.read_text(encoding="utf-8").strip()
        if isi:
            bagian.append(f"[Sumber: {MATERI_FILE.name}]\n{isi}")

    if MATERI_DIR.exists() and MATERI_DIR.is_dir():
        for path in sorted(MATERI_DIR.iterdir()):
            if path.suffix.lower() in {".txt", ".md"} and path.is_file():
                isi = path.read_text(encoding="utf-8").strip()
                if isi:
                    bagian.append(f"[Sumber: materi/{path.name}]\n{isi}")

    return "\n\n---\n\n".join(bagian)


def ekstrak_teks_file_upload(uploaded_files: Iterable) -> str:
    """Mengekstrak teks dari file yang di-drop/diunggah (.txt, .md, .pdf, .docx)."""
    hasil: List[str] = []

    for f in uploaded_files or []:
        nama = getattr(f, "name", "file_drop")
        ext = Path(nama).suffix.lower()
        raw = f.getvalue()
        teks = ""

        if ext in {".txt", ".md"}:
            teks = raw.decode("utf-8", errors="replace")
        elif ext == ".pdf":
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw))
                teks = "\n".join((page.extract_text() or "") for page in reader.pages)
            except Exception as exc:
                teks = f"[Gagal membaca PDF {nama}: {exc}]"
        elif ext == ".docx":
            try:
                from docx import Document

                doc = Document(io.BytesIO(raw))
                teks = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            except Exception as exc:
                teks = f"[Gagal membaca DOCX {nama}: {exc}]"
        else:
            teks = f"[Format {ext or 'tidak dikenal'} belum didukung; gunakan .txt, .md, .pdf, atau .docx]"

        teks = teks.strip()
        if teks:
            hasil.append(f"[File Drop: {nama}]\n{teks}")

    return "\n\n---\n\n".join(hasil)


def pecah_materi_ke_kasus(materi_drop: str) -> Dict[str, dict]:
    """Memecah materi drop menjadi 1 atau beberapa blok referensi (pisahkan dengan '=== KASUS: Judul ===')."""
    teks = (materi_drop or "").strip() or DEFAULT_MATERI_DROP
    blok_kasus: Dict[str, str] = {}

    judul_aktif = "Materi Drop Utama (Kompetensi Dokter Umum)"
    penampung: List[str] = []

    for baris in teks.splitlines():
        baris_strip = baris.strip()
        if baris_strip.upper().startswith("=== KASUS:") and baris_strip.endswith("==="):
            if penampung:
                blok_kasus[judul_aktif] = "\n".join(penampung).strip()
                penampung = []
            judul_aktif = baris_strip[len("=== KASUS:") : -3].strip() or f"Blok {len(blok_kasus) + 1}"
        else:
            penampung.append(baris)

    if penampung or not blok_kasus:
        blok_kasus[judul_aktif] = "\n".join(penampung).strip()

    hasil: Dict[str, dict] = {}
    for judul, isi in blok_kasus.items():
        hasil[judul] = {
            "kompetensi": "Kompetensi Dokter Umum (berbasis materi drop)",
            "materi": isi,
            "tips": [
                "Buka konsultasi dengan salam, perkenalan sebagai dokter, identitas pasien, dan izin anamnesis.",
                "Gunakan alur terarah (keluhan utama, RPS, RPD, RPK, obat/alergi, faktor risiko, red flags) agar tidak memicu reminder menyimpang.",
                "Sesuaikan pemeriksaan fisik, diagnosis kerja/banding, tatalaksana, dan edukasi dengan batas kompetensi dokter umum.",
            ],
        }
    return hasil