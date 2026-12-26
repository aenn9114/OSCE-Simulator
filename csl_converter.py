import json
import os
import random
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
import streamlit as st

from csl_converter import konversi_upload_csl_ke_inti
from data_osce import (
    DEFAULT_MATERI_DROP,
    MATERI_FILE,
    muat_materi_dari_disk,
    pecah_materi_ke_kasus,
)

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
raw_model = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
MODEL_NAME = raw_model.removeprefix("models/") or "gemini-3.5-flash-lite"
if "2.5" in MODEL_NAME:
    MODEL_NAME = "gemini-3.5-flash-lite"

st.set_page_config(page_title="Simulasi Ujian OSCE", page_icon="🩺", layout="wide")

if not API_KEY:
    st.error("GEMINI_API_KEY belum ditemukan. Isi di file `.env` pada folder `D:\\OSCE Simulator`.")
    st.stop()

client = genai.Client(api_key=API_KEY)

for key, val in [
    ("materi_drop", None),
    ("skenario_aktif", None),
    ("chat_history", []),
    ("reminder_logs", []),
    ("last_reminder", None),
    ("csl_draft", None),
    ("csl_warnings", []),
    ("editor_nonce", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = val

if st.session_state.materi_drop is None:
    materi_disk = muat_materi_dari_disk()
    st.session_state.materi_drop = materi_disk if materi_disk else DEFAULT_MATERI_DROP

if st.session_state.csl_draft is None:
    st.session_state.csl_draft = st.session_state.materi_drop


def _parse_json_aman(teks: str, fallback: dict) -> dict:
    bersih = (teks or "").strip()
    if bersih.startswith("```"):
        lines = bersih.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        bersih = "\n".join(lines).strip()
    try:
        return json.loads(bersih)
    except Exception:
        awal = bersih.find("{")
        akhir = bersih.rfind("}")
        if awal != -1 and akhir != -1 and akhir > awal:
            try:
                return json.loads(bersih[awal : akhir + 1])
            except Exception:
                pass
        return fallback


def generate_skenario_random(materi_referensi: str, fokus_blok: str, seed_nonce: int, model_name: str) -> dict:
    gaya_komunikasi = random.choice([
        "agak cemas dan banyak bercerita melantur sedikit sebelum ke inti",
        "singkat, sopan, tapi baru ingat detail penting kalau ditanya ulang",
        "kritis/hati-hati karena khawatir dengan gejala yang dirasakan",
        "tenang namun kurang paham istilah medis sehingga perlu bahasa awam",
    ])
    latar_sosial = random.choice([
        "pekerja kantoran / shift",
        "mahasiswa / perantau",
        "ibu rumah tangga",
        "pedagang / pekerja lapangan",
        "pensiunan / lansia aktif",
    ])

    prompt_gen = f"""
Buatkan SATU skenario ujian OSCE acak untuk kompetensi DOKTER UMUM (layanan primer) yang berakar kuat pada MATERI DROP berikut.
Variasi acak sesi: nonce={seed_nonce}, nuansa_pasien="{gaya_komunikasi}", latar_pekerjaan="{latar_sosial}".

MATERI DROP / BLOK ({fokus_blok}):
{materi_referensi}

Keluarkan HANYA JSON valid (tanpa markdown fence) dengan struktur:
{{
  "judul_station": "string",
  "tingkat_kompetensi": "string (mis. SKDI 4A / 3B - Dokter Umum)",
  "skenario_publik": "1-2 kalimat pembuka untuk dokter (tanpa membocorkan diagnosis)",
  "profil_pasien": {{
    "nama": "string",
    "usia": 0,
    "jenis_kelamin": "Laki-laki/Perempuan",
    "pekerjaan": "string",
    "gaya_bicara": "string"
  }},
  "rahasia_klinis": {{
    "keluhan_utama": "string",
    "rps": "string",
    "rpd_rpk_obat_alergi": "string",
    "faktor_risiko_sosial": "string",
    "temuan_pemfis_terarah": "string",
    "diagnosis_kerja": "string",
    "diagnosis_banding": ["string"],
    "red_flags": ["string"],
    "tatalaksana_dokter_umum": "string",
    "edukasi_inti": "string"
  }},
  "target_alur_anamnesis": ["keluhan utama", "onset/durasi/karakteristik", "faktor pencetus/pemberat/peredaan", "riwayat penyakit/obat/alergi", "red flags"]
}}
""".strip()

    resp = client.models.generate_content(
        model=model_name,
        contents=prompt_gen,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Kamu adalah penyusun soal OSCE dokter umum. Hasilkan skenario realistis, variatif, "
                "dan konsisten dengan materi drop. Output wajib JSON valid."
            ),
            temperature=0.85,
            response_mime_type="application/json",
        ),
    )
    fallback = {
        "judul_station": f"Station Umum - {fokus_blok}",
        "tingkat_kompetensi": "SKDI 4A - Dokter Umum",
        "skenario_publik": "Pasien datang ke praktik dokter umum dengan keluhan yang perlu digali secara sistematis.",
        "profil_pasien": {
            "nama": "Budi",
            "usia": 32,
            "jenis_kelamin": "Laki-laki",
            "pekerjaan": latar_sosial,
            "gaya_bicara": gaya_komunikasi,
        },
        "rahasia_klinis": {},
        "target_alur_anamnesis": ["keluhan utama", "RPS", "RPD/RPK/alergi", "red flags"],
    }
    data = _parse_json_aman(resp.text or "", fallback)
    data["fokus_blok"] = fokus_blok
    data["dibuat_pada"] = datetime.now().strftime("%H:%M:%S")
    return data


def respon_pasien_dan_cek_alur(skenario: dict, riwayat: list, model_name: str) -> dict:
    contents = []
    for m in riwayat:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))

    sys_inst = f"""
Kamu berperan sebagai PASIEN dalam simulasi OSCE dokter umum. Lawan bicaramu (user) adalah DOKTER.

ATURAN PERAN MUTLAK:
- Jangan pernah bertukar peran atau memberi diagnosis/resep medis langsung kepada dokter.
- Jawab dialog pasien secara NATURAL, BERVARIASI, dan manusiawi sesuai profil & gaya bicara pasien.
- Jangan membocorkan diagnosis secara polos; jawab sesuai fakta skenario. Jika di luar skenario, akui tidak tahu/tidak ingat secara wajar.

DETEKSI ALUR ANAMNESIS & REMINDER:
- Nilai apakah pertanyaan terakhir dokter masih relevan/mengarah ke penegakan diagnosis kompetensi dokter umum pada skenario ini, atau MENYIMPANG JAUH.
- Jika menyimpang jauh, set `menyimpang_jauh: true` dan tulis `reminder_notif` singkat, tegas, dan membangun. Jika masih relevan, set `menyimpang_jauh: false` dan `reminder_notif: ""`.

KONTEKS SKENARIO (RAHASIA PASIEN):
{json.dumps(skenario, ensure_ascii=False)}

Keluarkan HANYA JSON valid:
{{
  "dialog_pasien": "string",
  "menyimpang_jauh": false,
  "reminder_notif": "string",
  "aspek_tergali": "string singkat"
}}
""".strip()

    resp = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=0.75,
            response_mime_type="application/json",
        ),
    )
    fallback = {
        "dialog_pasien": (resp.text or "").strip() or "Maaf dok, bisa diulang pertanyaannya?",
        "menyimpang_jauh": False,
        "reminder_notif": "",
        "aspek_tergali": "",
    }
    return _parse_json_aman(resp.text or "", fallback)


# --- SIDEBAR ---
st.sidebar.title("🩺 OSCE Simulator")
st.sidebar.caption("Peran: **Anda = Dokter** | **AI = Pasien & Penguji**")

model_input = st.sidebar.text_input("Model Gemini", value=MODEL_NAME)
MODEL_ACTIVE = (model_input or "gemini-3.5-flash-lite").strip().removeprefix("models/")
if "2.5" in MODEL_ACTIVE:
    MODEL_ACTIVE = "gemini-3.5-flash-lite"
st.sidebar.caption(f"Model aktif: `{MODEL_ACTIVE}`")

with st.sidebar.expander("📥 Drop / Edit Materi OSCE", expanded=False):
    dropped_files = st.file_uploader(
        "Drop / pilih file CSL (.txt, .md, .pdf, .docx)",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
        key="osce_file_drop",
    )
    mode_gabung = st.radio(
        "Mode saat file di-drop (ke draft editor):",
        ["Gabungkan dengan draft/materi", "Ganti total draft dengan file drop"],
    )
    max_chars_csl = st.slider(
        "Batas karakter inti per file (hemat token)",
        min_value=800,
        max_value=4500,
        value=2200,
        step=200,
    )

    if dropped_files and st.button("Konversi CSL ke Inti Poin (Draft)", use_container_width=True):
        inti_baru, warnings = konversi_upload_csl_ke_inti(
            dropped_files, max_karakter_per_file=max_chars_csl
        )
        st.session_state.csl_warnings = warnings
        if inti_baru:
            if mode_gabung == "Ganti total draft dengan file drop":
                st.session_state.csl_draft = inti_baru
            else:
                dasar = (st.session_state.csl_draft or "").strip()
                st.session_state.csl_draft = f"{dasar}\n\n{inti_baru}" if dasar else inti_baru
            st.session_state.editor_nonce += 1
            st.success("Inti materi CSL siap diedit sebelum dikirim ke LLM.")
            st.rerun()
        else:
            st.warning("Tidak ada teks inti yang berhasil diekstrak.")

    for w in st.session_state.csl_warnings:
        st.caption(f"⚠️ {w}")

    materi_input = st.text_area(
        "Review & edit inti materi CSL (pisah blok: `=== KASUS: Judul ===`)",
        value=st.session_state.csl_draft,
        height=200,
        key=f"csl_editor_{st.session_state.editor_nonce}",
    )
    st.caption(f"Perkiraan panjang draft: ~{len(materi_input)} karakter")

    c1, c2 = st.columns(2)
    if c1.button("Terapkan ke LLM", type="primary", use_container_width=True):
        final_materi = materi_input.strip() or DEFAULT_MATERI_DROP
        st.session_state.csl_draft = final_materi
        st.session_state.materi_drop = final_materi
        st.session_state.skenario_aktif = None
        st.session_state.chat_history = []
        st.session_state.reminder_logs = []
        st.session_state.last_reminder = None
        st.rerun()
    if c2.button("Simpan .txt", use_container_width=True):
        final_materi = materi_input.strip() or DEFAULT_MATERI_DROP
        MATERI_FILE.write_text(final_materi, encoding="utf-8")
        st.session_state.csl_draft = final_materi
        st.session_state.materi_drop = final_materi
        st.session_state.skenario_aktif = None
        st.session_state.chat_history = []
        st.session_state.reminder_logs = []
        st.session_state.last_reminder = None
        st.success("Tersimpan ke materi_osce.txt")
        st.rerun()

kasus_map = pecah_materi_ke_kasus(st.session_state.materi_drop)
menu = st.sidebar.radio(
    "Pilih Menu:",
    ["Daftar Kompetensi & Materi", "Tips & Trik OSCE", "Simulasi Ujian (AI)"],
)
blok_dipilih = st.sidebar.selectbox("Blok Materi Drop:", list(kasus_map.keys()))
data_blok = kasus_map[blok_dipilih]

if menu == "Daftar Kompetensi & Materi":
    st.title("📚 Daftar Kompetensi & Materi OSCE")
    st.info(f"**Standar:** {data_blok['kompetensi']}")
    st.markdown(data_blok["materi"])

elif menu == "Tips & Trik OSCE":
    st.title("💡 Tips & Trik Lulus OSCE (Dokter Umum)")
    for i, tip in enumerate(data_blok["tips"], 1):
        st.success(f"**{i}.** {tip}")

elif menu == "Simulasi Ujian (AI)":
    st.title("⏱️ Simulasi Ujian OSCE Interaktif (Random Skenario)")

    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        if st.button("🎲 Generate Skenario Acak Baru (Kompetensi Dokter Umum)", type="primary", use_container_width=True):
            try:
                with st.spinner(f"Menyusun skenario pasien acak ({MODEL_ACTIVE})..."):
                    nonce = random.randint(1000, 999999)
                    st.session_state.skenario_aktif = generate_skenario_random(
                        data_blok["materi"], blok_dipilih, nonce, MODEL_ACTIVE
                    )
                    st.session_state.chat_history = []
                    st.session_state.reminder_logs = []
                    st.session_state.last_reminder = None
                    st.rerun()
            except Exception as exc:
                st.error(f"Gagal membuat skenario: {exc}")
    with col_btn2:
        if st.button("Reset Chat & Reminder", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.reminder_logs = []
            st.session_state.last_reminder = None
            st.rerun()

    if st.session_state.skenario_aktif is None:
        try:
            with st.spinner(f"Menyiapkan skenario awal ({MODEL_ACTIVE})..."):
                st.session_state.skenario_aktif = generate_skenario_random(
                    data_blok["materi"], blok_dipilih, random.randint(1, 9999), MODEL_ACTIVE
                )
        except Exception as exc:
            st.error(f"Gagal menyiapkan skenario dengan `{MODEL_ACTIVE}`: {exc}")
            st.stop()

    skenario = st.session_state.skenario_aktif
    profil = skenario.get("profil_pasien", {})

    st.markdown(f"### {skenario.get('judul_station', 'Station OSCE')}")
    st.caption(
        f"Kompetensi: {skenario.get('tingkat_kompetensi', 'Dokter Umum')} | "
        f"Pasien: {profil.get('nama', '-')}, {profil.get('usia', '-')} th ({profil.get('jenis_kelamin', '-')}, {profil.get('pekerjaan', '-')})"
    )
    st.warning(f"**Skenario:** {skenario.get('skenario_publik', '')}")

    if st.session_state.last_reminder:
        st.error(f"🔔 **Reminder Alur Anamnesis:** {st.session_state.last_reminder}")

    tab_anamnesis, tab_formulir = st.tabs(
        ["1. Anamnesis (Anda = Dokter, AI = Pasien)", "2. Pemfis, Diagnosis, Tatalaksana & Edukasi"]
    )

    with tab_anamnesis:
        for msg in st.session_state.chat_history:
            label = "Dokter (Anda)" if msg["role"] == "user" else "Pasien (AI)"
            with st.chat_message(msg["role"]):
                st.caption(label)
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ajukan pertanyaan anamnesis sebagai Dokter..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.caption("Dokter (Anda)")
                st.markdown(prompt)

            try:
                with st.spinner("Pasien merespons & mengecek alur..."):
                    hasil = respon_pasien_dan_cek_alur(skenario, st.session_state.chat_history, MODEL_ACTIVE)
            except Exception as exc:
                st.error(f"Gagal memanggil model: {exc}")
                st.stop()

            dialog = hasil.get("dialog_pasien", "")
            menyimpang = bool(hasil.get("menyimpang_jauh", False))
            reminder = (hasil.get("reminder_notif") or "").strip()

            st.session_state.chat_history.append({"role": "assistant", "content": dialog})
            with st.chat_message("assistant"):
                st.caption("Pasien (AI)")
                st.markdown(dialog)

            if menyimpang and reminder:
                st.session_state.last_reminder = reminder
                st.session_state.reminder_logs.append({"pertanyaan": prompt, "notif": reminder})
                st.toast(f"Reminder OSCE: {reminder}", icon="🔔")
                st.rerun()

        if st.session_state.reminder_logs:
            with st.expander(f"📋 Riwayat Reminder Menyimpang ({len(st.session_state.reminder_logs)})"):
                for idx, item in enumerate(st.session_state.reminder_logs, 1):
                    st.write(f"{idx}. **Pertanyaan:** {item['pertanyaan']} → **Notif:** {item['notif']}")

    with tab_formulir:
        with st.form("form_osce"):
            pemfis = st.text_area("Pemeriksaan Fisik (yang dilakukan & perkiraan temuan):", height=105)
            diagnosis = st.text_input("Diagnosis Kerja & Diagnosis Banding:")
            tatalaksana = st.text_area("Tatalaksana (Kompetensi Dokter Umum):", height=105)
            edukasi = st.text_area("Edukasi Pasien & Red Flags:", height=105)
            submit = st.form_submit_button("Kumpulkan & Nilai dengan Penguji AI")

        if submit:
            riwayat_txt = "\n".join(
                [
                    f"{'Dokter' if m['role'] == 'user' else 'Pasien'}: {m['content']}"
                    for m in st.session_state.chat_history
                ]
            )
            prompt_eval = f"""
SKENARIO & KUNCI INTERNAL (KOMPETENSI DOKTER UMUM):
{json.dumps(skenario, ensure_ascii=False)}

RIWAYAT REMINDER MENYIMPANG:
{json.dumps(st.session_state.reminder_logs, ensure_ascii=False)}

RIWAYAT ANAMNESIS:
{riwayat_txt or '(Kosong)'}

JAWABAN DOKTER:
- Pemfis: {pemfis or '(Kosong)'}
- Diagnosis: {diagnosis or '(Kosong)'}
- Tatalaksana: {tatalaksana or '(Kosong)'}
- Edukasi: {edukasi or '(Kosong)'}

Nilai secara objektif:
1. Skor (0-100) & kelayakan kompetensi dokter umum.
2. Evaluasi per aspek (Anamnesis + dampak reminder menyimpang, Pemfis, Diagnosis, Tatalaksana, Edukasi).
3. Poin penting yang terlewat & saran perbaikan konkret.
""".strip()
            try:
                with st.spinner("Penguji AI sedang mengevaluasi..."):
                    eval_resp = client.models.generate_content(
                        model=MODEL_ACTIVE,
                        contents=prompt_eval,
                        config=types.GenerateContentConfig(
                            system_instruction="Kamu adalah Penguji OSCE dokter umum yang tegas, objektif, dan edukatif.",
                            temperature=0.3,
                        ),
                    )
                st.markdown("### 📝 Hasil Evaluasi Penguji AI")
                st.markdown(eval_resp.text)
            except Exception as exc:
                st.error(f"Gagal menilai: {exc}")