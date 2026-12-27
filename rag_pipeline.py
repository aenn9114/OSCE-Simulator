from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


MATERI_17_BAGIAN: tuple[tuple[str, str], ...] = (
    ("definisi", "1. Definisi"),
    ("epidemiologi", "2. Epidemiologi"),
    ("etiologi", "3. Etiologi"),
    ("faktor_risiko", "4. Faktor Risiko"),
    ("klasifikasi", "5. Klasifikasi"),
    ("patofisiologi", "6. Patofisiologi"),
    ("manifestasi_klinis", "7. Manifestasi Klinis"),
    ("anamnesis_osce", "8. Anamnesis Terarah (OSCE)"),
    ("pemeriksaan_fisik", "9. Pemeriksaan Fisik"),
    ("diagnosis_kerja", "10. Diagnosis Kerja"),
    ("diagnosis_banding", "11. Diagnosis Banding"),
    ("pemeriksaan_penunjang", "12. Pemeriksaan Penunjang"),
    ("tatalaksana_farmakologi", "13. Tatalaksana Farmakologi"),
    ("tatalaksana_non_farmakologi", "14. Tatalaksana Non-Farmakologi"),
    ("komplikasi", "15. Komplikasi"),
    ("prognosis", "16. Prognosis"),
    ("edukasi_red_flags_rujukan", "17. Edukasi, Red Flags & Rujukan"),
)


class MedicalLibraryRetriever(Protocol):
    def retrieve_chunks(
        self,
        *,
        dataset_id: str,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.2,
    ) -> list[dict[str, Any]]: ...


@dataclass
class SourceReference:
    document_name: str
    document_id: str = ""
    chunk_id: str = ""
    page: str = ""
    similarity: float | None = None

    def format_label(self) -> str:
        base = self.document_name or "Dokumen Medical Library"
        if self.page:
            return f"{base} (hal. {self.page})"
        return base


@dataclass
class PipelineResult:
    intent: str
    used_retrieval: bool
    content: str
    sections_17: dict[str, str] = field(default_factory=dict)
    sources: list[SourceReference] = field(default_factory=list)
    from_cache: bool = False


_GREETING_OR_CHITCHAT_RE = re.compile(
    r"^\s*(halo|hai|hi|hello|assalamu'?alaikum|pagi|siang|sore|malam|makasih|terima kasih|oke|ok|sip|mantap|tes|ping)\b[.!?\s]*$",
    re.IGNORECASE,
)

_CLINICAL_KEYWORDS = (
    "osce", "skdi", "anamnesis", "pemfis", "diagnosis", "banding", "terapi", "obat", "dosis",
    "red flag", "rujukan", "patofisiologi", "etiologi", "komplikasi", "prognosis", "lab", "ekg",
    "rontgen", "nyeri", "demam", "sesak", "batuk", "asma", "hipertensi", "diabetes", "stroke",
    "infark", "jantung", "ginjal", "hati", "kehamilan", "anak", "bayi", "fraktur", "trauma",
)


def classify_discussion_intent(query: str) -> str:
    """
    Intent gate Diskusi AI:
    - 'chitchat': sapaan/konfirmasi singkat -> tidak memicu retrieval.
    - 'general_meta': pertanyaan format/aturan/UI -> tidak memicu retrieval.
    - 'clinical_rag': pertanyaan medis/OSCE -> memicu retrieval 3-5 chunks.
    """
    text = (query or "").strip()
    if not text:
        return "chitchat"
    if len(text) <= 24 and _GREETING_OR_CHITCHAT_RE.match(text):
        return "chitchat"

    lowered = text.lower()
    if any(k in lowered for k in _CLINICAL_KEYWORDS):
        return "clinical_rag"

    meta_markers = (
        "cara pakai", "menu apa", "tombol", "tema gelap", "tema terang", "reset",
        "siapa kamu", "bisa apa", "format jawaban",
    )
    if any(m in lowered for m in meta_markers):
        return "general_meta"

    # Default aman untuk konteks OSCE: anggap klinis bila panjang/berisi pertanyaan substansial.
    return "clinical_rag" if len(text.split()) >= 3 else "chitchat"


def _parse_json_obj(raw: str) -> dict[str, Any]:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                pass
        return {}


def _build_sources(chunks: list[dict[str, Any]]) -> list[SourceReference]:
    seen: set[tuple[str, str, str]] = set()
    sources: list[SourceReference] = []
    for ch in chunks:
        doc_name = str(ch.get("document_name") or "Dokumen Medical Library").strip()
        doc_id = str(ch.get("document_id") or "").strip()
        chunk_id = str(ch.get("chunk_id") or "").strip()
        page_raw = ch.get("page")
        page = str(page_raw).strip() if page_raw not in (None, "", "None", "null") else ""
        sim = ch.get("similarity")
        sim_val = float(sim) if isinstance(sim, (int, float)) else None

        dedup_key = (doc_name.lower(), doc_id, page)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        sources.append(
            SourceReference(
                document_name=doc_name,
                document_id=doc_id,
                chunk_id=chunk_id,
                page=page,
                similarity=sim_val,
            )
        )
    return sources


def _format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "(Belum ada potongan dokumen yang ditemukan di Medical Library.)"
    blocks: list[str] = []
    for idx, ch in enumerate(chunks[:5], 1):
        doc_name = str(ch.get("document_name") or "Dokumen Medical Library").strip()
        page = str(ch.get("page") or "").strip()
        loc = f"{doc_name}, hal. {page}" if page else doc_name
        content = str(ch.get("content") or "").strip()
        blocks.append(f"[Sumber {idx}: {loc}]\n{content}")
    return "\n\n".join(blocks)


def _normalize_17_sections(topic: str, data: dict[str, Any]) -> dict[str, str]:
    raw_sections = data.get("sections") if isinstance(data.get("sections"), dict) else data
    out: dict[str, str] = {}
    for key, label in MATERI_17_BAGIAN:
        val = raw_sections.get(key) if isinstance(raw_sections, dict) else ""
        if isinstance(val, list):
            text = "\n".join(f"- {str(x).strip()}" for x in val if str(x).strip())
        else:
            text = str(val or "").strip()
        out[key] = text or f"Belum tercantum spesifik pada konteks untuk {label} ({topic}); verifikasi dengan pedoman klinis terbaru."
    return out


def format_17_sections_markdown(topic: str, sections: dict[str, str], sources: list[SourceReference]) -> str:
    lines = [f"### Materi OSCE 17 Bagian: {topic}"]
    for key, label in MATERI_17_BAGIAN:
        body = sections.get(key, "").strip()
        lines.append(f"**{label}**\n\n{body}")

    if sources:
        ref_items = ", ".join(s.format_label() for s in sources)
        lines.append(f"**Source Reference**\n\n{ref_items}")
    else:
        lines.append("**Source Reference**\n\nPengetahuan umum klinis (belum ada chunk Medical Library yang cocok/tersedia).")
    return "\n\n".join(lines)


class RagOscePipeline:
    """
    Pipeline RAG untuk OSCE Simulator:
    - Retrieval dibatasi 3-5 chunks per query/topik.
    - Cache per topik untuk materi 17 bagian.
    - Intent gate pada Diskusi AI agar sapaan/umum hemat token.
    """

    def __init__(
        self,
        *,
        llm_caller: Callable[..., str],
        retriever: MedicalLibraryRetriever | None = None,
        dataset_id: str = "",
        top_k: int = 4,
        similarity_threshold: float = 0.2,
    ) -> None:
        self.llm_caller = llm_caller
        self.retriever = retriever
        self.dataset_id = (dataset_id or "").strip()
        self.top_k = max(3, min(int(top_k), 5))
        self.similarity_threshold = float(similarity_threshold)
        self._materi_cache: dict[str, PipelineResult] = {}

    def _retrieve_bounded(self, query: str) -> tuple[list[dict[str, Any]], list[SourceReference]]:
        if self.retriever is None:
            return [], []
        try:
            chunks = self.retriever.retrieve_chunks(
                dataset_id=self.dataset_id,
                query=query,
                top_k=self.top_k,
                similarity_threshold=self.similarity_threshold,
            )
        except Exception:
            return [], []
        bounded = chunks[: self.top_k]
        return bounded, _build_sources(bounded)

    def build_materi_17_bagian(self, topic: str, *, force_refresh: bool = False) -> PipelineResult:
        clean_topic = (topic or "").strip()
        cache_key = clean_topic.lower()
        if not force_refresh and cache_key in self._materi_cache:
            cached = self._materi_cache[cache_key]
            return PipelineResult(
                intent="materi_17_bagian",
                used_retrieval=cached.used_retrieval,
                content=cached.content,
                sections_17=dict(cached.sections_17),
                sources=list(cached.sources),
                from_cache=True,
            )

        chunks, sources = self._retrieve_bounded(f"Materi OSCE lengkap {clean_topic} diagnosis tatalaksana red flags")
        context_block = _format_chunks_for_prompt(chunks)

        keys_spec = ", ".join(f'"{k}": "ringkasan padat akurat"' for k, _ in MATERI_17_BAGIAN)
        prompt = (
            f"Susun materi OSCE dokter umum untuk topik: '{clean_topic}'.\n"
            f"Gunakan potongan referensi Medical Library berikut jika relevan (jangan mengarang nomor halaman):\n{context_block}\n\n"
            "Jika konteks kosong atau tidak mendukung suatu bagian, jangan mengklaim bahwa bagian itu berasal dari dokumen. Tandai perlunya verifikasi.\n"
            f"Keluarkan HANYA JSON valid dengan keys: {{{keys_spec}}}"
        )

        raw = self.llm_caller(
            system_instruction=(
                "Kamu pembimbing OSCE dokter umum. Jawab ringkas, akurat, berbasis bukti, "
                "dan tidak mengarang sitasi halaman."
            ),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            json_mode=True,
            purpose="materi_17_bagian",
        )
        parsed = _parse_json_obj(raw)
        sections = _normalize_17_sections(clean_topic, parsed)
        markdown_out = format_17_sections_markdown(clean_topic, sections, sources)

        result = PipelineResult(
            intent="materi_17_bagian",
            used_retrieval=bool(chunks),
            content=markdown_out,
            sections_17=sections,
            sources=sources,
            from_cache=False,
        )
        self._materi_cache[cache_key] = result
        return result

    def answer_diskusi_ai(
        self,
        *,
        query: str,
        active_topic: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> PipelineResult:
        clean_q = (query or "").strip()
        intent = classify_discussion_intent(clean_q)

        if intent == "chitchat":
            reply = (
                "Halo! Silakan tanyakan topik klinis, alur anamnesis, diagnosis banding, "
                "atau tatalaksana OSCE yang ingin didiskusikan."
            )
            return PipelineResult(intent=intent, used_retrieval=False, content=reply)

        if intent == "general_meta":
            sys_meta = (
                "Jawab singkat dan jelas pertanyaan penggunaan aplikasi OSCE Simulator "
                "tanpa melakukan retrieval dokumen medis."
            )
            reply = self.llm_caller(
                system_instruction=sys_meta,
                messages=[{"role": "user", "content": clean_q}],
                temperature=0.3,
                json_mode=False,
                purpose="diskusi_meta",
            )
            return PipelineResult(intent=intent, used_retrieval=False, content=reply.strip())

        retrieval_query = f"{active_topic} - {clean_q}".strip(" -")
        chunks, sources = self._retrieve_bounded(retrieval_query)
        context_block = _format_chunks_for_prompt(chunks)

        trimmed_hist = (history or [])[-6:]
        hist_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in trimmed_hist
        )

        prompt = (
            f"Topik aktif: {active_topic or '(tidak ada)'}\n"
            f"Riwayat singkat:\n{hist_text or '(kosong)'}\n\n"
            f"Konteks Medical Library (maks 5 chunk):\n{context_block}\n\n"
            f"Pertanyaan mahasiswa: {clean_q}\n\n"
            "Jawab terstruktur untuk kompetensi dokter umum. Jika konteks kosong, nyatakan bahwa referensi Medical Library belum ditemukan dan pisahkan penjelasan umum dari informasi bersumber. "
            "Jangan mengarang nama dokumen, kutipan, atau nomor halaman. Untuk dosis obat dan keputusan klinis berisiko tinggi, nyatakan perlunya verifikasi pada pedoman resmi bila sumber tidak tersedia."
        )
        answer = self.llm_caller(
            system_instruction=(
                "Kamu mentor klinis OSCE dokter umum. Prioritaskan konteks Medical Library bila tersedia. "
                "Jangan mengklaim jawaban bersumber dari dokumen jika retrieval tidak menemukan sumber. "
                "Nyatakan batas ketidakpastian dengan jujur dan hindari fabrikasi referensi maupun nomor halaman."
            ),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            json_mode=False,
            purpose="diskusi_rag",
        ).strip()

        if sources:
            ref_line = ", ".join(s.format_label() for s in sources)
            if "source reference" not in answer.lower():
                answer = f"{answer}\n\n**Source Reference:** {ref_line}"

        return PipelineResult(
            intent=intent,
            used_retrieval=bool(chunks),
            content=answer,
            sources=sources,
            from_cache=False,
        )