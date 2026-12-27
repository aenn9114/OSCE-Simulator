from __future__ import annotations

import secrets
from typing import Any

import streamlit as st

from google_drive_service import GoogleDriveService
from medical_rag import NeonMedicalRag


def _handle_oauth_callback(drive_service: GoogleDriveService) -> None:
    params = st.query_params
    code = params.get("code")
    state = params.get("state")
    if not code:
        return
    expected_state = st.session_state.get("gdrive_oauth_state")
    if expected_state and state and state != expected_state:
        st.error("State OAuth Google Drive tidak cocok. Coba hubungkan ulang.")
        return
    try:
        tokens = drive_service.exchange_code_for_tokens(str(code))
        if tokens.get("access_token"):
            st.session_state["gdrive_access_token"] = tokens["access_token"]
        if tokens.get("refresh_token"):
            st.session_state["gdrive_refresh_token"] = tokens["refresh_token"]
        st.session_state.pop("gdrive_oauth_state", None)
        st.query_params.clear()
        st.success("Google Drive berhasil dihubungkan.")
    except Exception as exc:
        st.error(f"Gagal menghubungkan Google Drive: {exc}")


def render_medical_library_page(*, drive_service: GoogleDriveService, database_url: str) -> None:
    db = NeonMedicalRag(database_url)
    _handle_oauth_callback(drive_service)

    access_token = str(st.session_state.get("gdrive_access_token", "")).strip()
    refresh_token = str(st.session_state.get("gdrive_refresh_token", "")).strip()

    st.markdown("### Medical Library Cloud")
    st.caption("Google Drive sebagai sumber dokumen · Neon sebagai database indeks dan pencarian.")

    try:
        health = db.health() if db.configured else None
        connected = bool(health)
    except Exception as exc:
        health = None
        connected = False
        db_error = str(exc)
    else:
        db_error = ""

    c1, c2, c3 = st.columns(3)
    c1.metric("Neon Database", "Terhubung" if connected else "Belum terhubung")
    c2.metric("Google Drive", "Terhubung" if access_token else "Belum login")
    c3.metric("pgvector", health.get("pgvector_version", "Tidak terdeteksi") if health else "—")
    if connected:
        st.caption(
            f"Database: `{health['database_name']}` · Role: `{health['database_role']}` · "
            f"Dokumen: {health['document_count']} · Chunks: {health['chunk_count']}"
        )
        if not health.get("application_role_ok"):
            st.warning("Koneksi berhasil, tetapi role bukan osce_medical_library_app. Gunakan connection string role aplikasi dengan hak akses terbatas.")
    elif not db.configured:
        st.warning("DATABASE_URL belum ditemukan. Tambahkan ke Streamlit Secrets.")
    else:
        st.error(f"Koneksi Neon gagal: {db_error}")

    st.caption("Catatan keamanan: token OAuth Drive hanya disimpan di session Streamlit dan tidak ditulis ke file. Setelah session atau runtime berakhir, hubungkan ulang Google Drive. Penyimpanan refresh token terenkripsi di database akan ditambahkan sebelum sinkronisasi otomatis terjadwal.")

    with st.expander("Koneksi Google Drive", expanded=not access_token):
        if not drive_service.is_configured:
            st.warning("Konfigurasi GOOGLE_OAUTH_CLIENT_ID, GOOGLE_OAUTH_CLIENT_SECRET, dan GOOGLE_OAUTH_REDIRECT_URI belum lengkap.")
        else:
            oauth_state = st.session_state.get("gdrive_oauth_state") or secrets.token_urlsafe(24)
            st.session_state["gdrive_oauth_state"] = oauth_state
            st.link_button("Hubungkan Google Drive (OAuth)", drive_service.build_authorization_url(state=oauth_state))
        col_refresh, col_disconnect = st.columns(2)
        with col_refresh:
            if st.button("Refresh token Drive", disabled=not refresh_token):
                try:
                    refreshed = drive_service.refresh_access_token(refresh_token)
                    if refreshed.get("access_token"):
                        st.session_state["gdrive_access_token"] = refreshed["access_token"]
                    if refreshed.get("refresh_token"):
                        st.session_state["gdrive_refresh_token"] = refreshed["refresh_token"]
                    st.success("Access token Google Drive diperbarui.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal refresh token: {exc}")
        with col_disconnect:
            if st.button("Putuskan Drive", disabled=not access_token):
                st.session_state.pop("gdrive_access_token", None)
                st.session_state.pop("gdrive_refresh_token", None)
                st.rerun()

    st.markdown("#### Sinkronisasi metadata Google Drive")
    st.info(
        "Scan menyimpan metadata file ke Neon. Tombol pemrosesan berikutnya mengekstrak teks dari PDF berbasis teks, DOCX, TXT, dan Markdown di runtime Streamlit Cloud. "
        "PDF scan ditandai untuk OCR lanjutan; embedding cloud akan ditambahkan pada tahap berikutnya."
    )
    default_folder = drive_service.default_folder_name
    folder_name = st.text_input("Nama folder Drive", value=st.session_state.get("gdrive_folder_name", default_folder))
    folder_id = st.text_input("Folder ID (opsional)", value=st.session_state.get("gdrive_folder_id", ""))
    st.session_state["gdrive_folder_name"] = folder_name
    st.session_state["gdrive_folder_id"] = folder_id

    if st.button("Scan folder dan simpan metadata", type="primary", disabled=not (connected and access_token)):
        try:
            with st.spinner("Membaca daftar file Google Drive dan menyimpan metadata ke Neon..."):
                report = db.scan_drive_metadata(drive_service, access_token, folder_id, folder_name)
            st.success(
                f"Scan selesai: {report['total_seen']} file · {report['inserted']} baru · "
                f"{report['changed']} berubah · {report['unchanged']} tidak berubah."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Gagal scan Google Drive: {exc}")

    if connected and access_token:
        if st.button("Proses dokumen pending (maks. 3 file)", help="Ekstraksi teks pada runtime Streamlit Cloud. PDF scan ditandai untuk OCR lanjutan."):
            try:
                with st.spinner("Mengunduh dan mengekstrak teks dokumen di cloud..."):
                    indexing_report = db.index_pending_drive_files(drive_service, access_token, max_files=3)
                st.success(
                    f"Batch selesai: {indexing_report['processed']} diproses · "
                    f"{indexing_report['needs_review']} perlu review · {indexing_report['failed']} gagal · "
                    f"{indexing_report['chunks']} chunks dibuat."
                )
                for message in indexing_report["messages"]:
                    st.warning(message)
                st.rerun()
            except Exception as exc:
                st.error(f"Pemrosesan dokumen gagal: {exc}")

    if connected:
        try:
            documents = db.list_documents(limit=200)
            st.markdown("#### Dokumen terdaftar")
            if documents:
                st.dataframe(
                    [{
                        "Nama dokumen": d["file_name"],
                        "Tipe": d["mime_type"],
                        "Status indexing": d["processing_status"],
                        "Terakhir diubah di Drive": d["drive_modified_time"],
                        "Halaman": d["page_count"],
                    } for d in documents],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Belum ada dokumen. Hubungkan Drive lalu scan folder Medical Library.")
        except Exception as exc:
            st.error(f"Gagal membaca daftar dokumen: {exc}")

        st.markdown("#### Uji pencarian referensi")
        query = st.text_input("Kata kunci medis", placeholder="Contoh: kejang demam kompleks")
        if st.button("Cari di Medical Library", disabled=not query.strip()):
            try:
                hits = db.search_keyword(query, top_k=5)
                if not hits:
                    st.info("Belum ada potongan teks terindeks yang cocok. Dokumen perlu diproses dan diindeks terlebih dahulu.")
                for hit in hits:
                    title = f"{hit['document_name']} · halaman {hit.get('page') or 'NR'}"
                    with st.expander(title):
                        st.write(hit["content"])
                        if hit.get("source_url"):
                            st.link_button("Buka dokumen di Google Drive", hit["source_url"])
            except Exception as exc:
                st.error(f"Pencarian gagal: {exc}")
