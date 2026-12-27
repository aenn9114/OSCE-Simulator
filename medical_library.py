from __future__ import annotations

import secrets
import time
from typing import Any

import streamlit as st

from google_drive_service import GoogleDriveService
from medical_rag import NeonMedicalRag


def _handle_oauth_callback(drive_service: GoogleDriveService) -> None:
    code = st.query_params.get("code")
    state = st.query_params.get("state")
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
            st.session_state["gdrive_token_expires_at"] = time.time() + int(tokens.get("expires_in", 3600)) - 90
        if tokens.get("refresh_token"):
            st.session_state["gdrive_refresh_token"] = tokens["refresh_token"]
        st.session_state.pop("gdrive_oauth_state", None)
        st.query_params.clear()
        st.success("Google Drive berhasil dihubungkan.")
    except Exception as exc:
        st.error(f"Gagal menghubungkan Google Drive: {exc}")


def _get_valid_access_token(drive_service: GoogleDriveService) -> str:
    access_token = str(st.session_state.get("gdrive_access_token", "")).strip()
    refresh_token = str(st.session_state.get("gdrive_refresh_token", "")).strip()
    expires_at = float(st.session_state.get("gdrive_token_expires_at", 0) or 0)
    if access_token and expires_at > time.time():
        return access_token
    # Jika expiry tidak tercatat (misalnya sesi berasal dari versi aplikasi lama),
    # refresh satu kali bila refresh token tersedia agar tidak memakai access token usang.
    if not refresh_token:
        if access_token and expires_at == 0:
            return access_token
        raise RuntimeError("Access token Google Drive kedaluwarsa dan refresh token tidak tersedia. Hubungkan Drive kembali.")
    refreshed = drive_service.refresh_access_token(refresh_token)
    access_token = str(refreshed.get("access_token") or "").strip()
    if not access_token:
        raise RuntimeError("Google tidak mengembalikan access token baru. Hubungkan Drive kembali.")
    st.session_state["gdrive_access_token"] = access_token
    st.session_state["gdrive_refresh_token"] = str(refreshed.get("refresh_token") or refresh_token)
    st.session_state["gdrive_token_expires_at"] = time.time() + int(refreshed.get("expires_in", 3600)) - 90
    return access_token


def _set_selected_folder(folder: dict[str, Any]) -> None:
    st.session_state["gdrive_folder_name"] = str(folder.get("name", ""))
    st.session_state["gdrive_folder_id"] = str(folder.get("id", ""))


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
        health, connected, db_error = None, False, str(exc)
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
            st.warning("Koneksi berhasil, tetapi role bukan osce_medical_library_app. Periksa DATABASE_URL Streamlit Secrets.")
    elif not db.configured:
        st.warning("DATABASE_URL belum ditemukan. Tambahkan ke Streamlit Secrets.")
    else:
        st.error(f"Koneksi Neon gagal: {db_error}")

    st.caption("Token OAuth disimpan di session Streamlit. Refresh token digunakan untuk memperbarui access token bila sudah kedaluwarsa; hubungkan ulang jika Google mencabut izin atau refresh token kedaluwarsa.")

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
                    st.session_state["gdrive_access_token"] = refreshed["access_token"]
                    st.session_state["gdrive_refresh_token"] = refreshed.get("refresh_token") or refresh_token
                    st.session_state["gdrive_token_expires_at"] = time.time() + int(refreshed.get("expires_in", 3600)) - 90
                    st.success("Access token Google Drive diperbarui.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal refresh token: {exc}")
        with col_disconnect:
            if st.button("Putuskan Drive", disabled=not access_token):
                for key in ("gdrive_access_token", "gdrive_refresh_token", "gdrive_token_expires_at", "gdrive_about"):
                    st.session_state.pop(key, None)
                st.rerun()

    if access_token:
        st.markdown("#### Diagnostik akses Google Drive")
        if st.button("Uji akses akun Google", key="gdrive_test_access"):
            try:
                token = _get_valid_access_token(drive_service)
                about = drive_service.get_account_info(token)
                user = about.get("user", {})
                email = user.get("emailAddress", "Email tidak tersedia")
                display_name = user.get("displayName", "")
                st.session_state["gdrive_about"] = {"email": email, "display_name": display_name}
                st.success(f"Google Drive API dapat diakses sebagai {display_name} ({email}).")
            except Exception as exc:
                st.error(f"Tes Google Drive gagal: {exc}")
        about = st.session_state.get("gdrive_about")
        if about:
            st.caption(f"Akun terhubung: **{about.get('email', '—')}**")

    previous_scan = st.session_state.get("gdrive_last_scan_report")
    if previous_scan:
        st.success(
            f"Scan terakhir: {previous_scan.get('total_seen', 0)} file didukung · "
            f"{previous_scan.get('inserted', 0)} baru · {previous_scan.get('changed', 0)} berubah · "
            f"{previous_scan.get('unchanged', 0)} tidak berubah."
        )
        st.caption(
            f"Folder: {previous_scan.get('folder_name', '—')} · "
            f"{previous_scan.get('folders_scanned', 0)} folder diperiksa · "
            f"{previous_scan.get('unsupported_count', 0)} file tidak didukung."
        )
        if previous_scan.get("total_seen", 0) == 0:
            st.warning(
                "Folder dapat diakses, tetapi belum ada file dengan format yang didukung. "
                "Periksa subfolder, format dokumen, atau izin akses akun Google."
            )
        if previous_scan.get("unsupported_names"):
            with st.expander("File/jenis yang belum didukung"):
                st.write(previous_scan["unsupported_names"])
        if previous_scan.get("folder_errors"):
            for err in previous_scan["folder_errors"]:
                st.warning(err)
        if st.button("Hapus laporan scan", key="gdrive_clear_scan_report"):
            st.session_state.pop("gdrive_last_scan_report", None)
            st.rerun()

    previous_index = st.session_state.get("gdrive_last_index_report")
    if previous_index:
        st.info(
            f"Batch indexing terakhir: {previous_index.get('processed', 0)} diproses · "
            f"{previous_index.get('needs_review', 0)} perlu review · "
            f"{previous_index.get('failed', 0)} gagal · {previous_index.get('chunks', 0)} chunks."
        )
        for message in previous_index.get("messages", []):
            st.warning(message)
        if st.button("Hapus laporan indexing", key="gdrive_clear_index_report"):
            st.session_state.pop("gdrive_last_index_report", None)
            st.rerun()

    st.markdown("#### Pilih folder sumber dokumen")
    st.caption("Pemindaian sekarang mendukung My Drive dan Shared Drives, termasuk subfolder di dalam folder Medical Library.")
    folder_name = st.text_input(
        "Nama folder Drive",
        value=st.session_state.get("gdrive_folder_name", drive_service.default_folder_name),
        key="gdrive_folder_name_input",
    )
    # Keep input mirrored to existing session key without changing widget state later in the same run.
    st.session_state["gdrive_folder_name"] = folder_name
    folder_id = st.text_input(
        "Folder ID (opsional, paling akurat)",
        value=st.session_state.get("gdrive_folder_id", ""),
        key="gdrive_folder_id_input",
        help="Salin ID dari URL Google Drive: drive.google.com/drive/folders/ID. Kosongkan untuk mencari berdasarkan nama.",
    )
    st.session_state["gdrive_folder_id"] = folder_id
    if st.session_state.get("gdrive_folder_id"):
        st.caption(
            f"Folder terpilih: **{st.session_state.get('gdrive_folder_name', '—')}** · "
            f"ID: `{st.session_state.get('gdrive_folder_id')}`"
        )
        if st.button("Hapus pilihan folder tersimpan", key="gdrive_clear_selected_folder"):
            st.session_state.pop("gdrive_folder_id", None)
            st.session_state.pop("gdrive_folder_name", None)
            st.session_state.pop("gdrive_folder_matches", None)
            st.rerun()

    if access_token:
        col_find, col_list = st.columns(2)
        with col_find:
            if st.button("Cari folder berdasarkan nama", key="gdrive_find_folder"):
                try:
                    token = _get_valid_access_token(drive_service)
                    matches = drive_service.find_folders_by_name(token, folder_name)
                    st.session_state["gdrive_folder_matches"] = matches
                    if matches:
                        st.success(f"Ditemukan {len(matches)} folder dengan nama '{folder_name}'. Pilih yang benar di bawah.")
                    else:
                        st.warning(f"Tidak ditemukan folder bernama '{folder_name}'. Coba lihat folder yang dapat diakses atau isi Folder ID.")
                except Exception as exc:
                    st.error(f"Gagal mencari folder: {exc}")
        with col_list:
            if st.button("Lihat folder yang dapat diakses", key="gdrive_list_folders"):
                try:
                    token = _get_valid_access_token(drive_service)
                    folders = drive_service.list_accessible_folders(token, limit=200)
                    st.session_state["gdrive_folder_matches"] = folders
                    st.success(f"Ditemukan {len(folders)} folder yang dapat diakses (maksimal 200 ditampilkan).")
                except Exception as exc:
                    st.error(f"Gagal membaca daftar folder: {exc}")

    matches = st.session_state.get("gdrive_folder_matches", [])
    if matches:
        options = {
            f"{x.get('name', 'Tanpa nama')} · ID {x.get('id')} · {'Shared Drive' if x.get('driveId') else 'My Drive'}": x
            for x in matches
        }
        selected_label = st.selectbox("Pilih folder yang benar", list(options.keys()), key="gdrive_folder_selected")
        selected = options[selected_label]
        if st.button("Gunakan folder ini", key="gdrive_use_folder"):
            _set_selected_folder(selected)
            st.success(f"Folder dipilih: {selected.get('name')} · ID {selected.get('id')}")
            st.rerun()

    selected_folder_id = str(st.session_state.get("gdrive_folder_id", "")).strip()
    if access_token and (folder_id.strip() or selected_folder_id):
        if st.button("Pratinjau isi folder", key="gdrive_preview_folder"):
            try:
                token = _get_valid_access_token(drive_service)
                effective_id = folder_id.strip() or selected_folder_id
                folder_info = drive_service.get_folder_info(token, effective_id)
                preview = drive_service.inspect_medical_folder(token, effective_id, recursive=True)
                st.success(
                    f"Folder ditemukan: {folder_info.get('name')} · "
                    f"{preview['supported_count']} file didukung · "
                    f"{preview['subfolder_count']} subfolder · {preview['unsupported_count']} file tidak didukung."
                )
                if preview["files"]:
                    st.dataframe(
                        [{"Nama file": x.get("name"), "MIME type": x.get("mimeType"), "Drive ID": x.get("id")} for x in preview["files"][:100]],
                        use_container_width=True,
                        hide_index=True,
                    )
                elif preview["unsupported"]:
                    st.warning("Folder terbaca, tetapi isinya hanya file dengan format yang belum didukung.")
                else:
                    st.warning("Folder terbaca, tetapi tidak ditemukan file yang dapat diindeks. Periksa subfolder dan izin akses.")
                for err in preview["folder_errors"]:
                    st.warning(err)
            except Exception as exc:
                st.error(f"Gagal membaca folder: {exc}")
                st.exception(exc)

    st.markdown("#### Sinkronisasi metadata Google Drive")
    st.info(
        "Klik Uji akses dan Cari folder terlebih dahulu. Scan akan menelusuri folder dan subfolder, "
        "termasuk Shared Drives. PDF, DOCX, TXT, Markdown, dan Google Docs didukung untuk tahap indexing teks."
    )
    can_scan = bool(connected and access_token)
    if st.button("Scan folder dan simpan metadata", type="primary", disabled=not can_scan, key="gdrive_scan_folder"):
        try:
            token = _get_valid_access_token(drive_service)
            effective_folder_id = folder_id.strip() or str(st.session_state.get("gdrive_folder_id", "")).strip()
            with st.spinner("Memeriksa folder, subfolder, dan file Google Drive..."):
                report = db.scan_drive_metadata(drive_service, token, effective_folder_id, folder_name)
            st.session_state["gdrive_last_scan_report"] = report
            st.rerun()
        except Exception as exc:
            st.error(f"Gagal scan Google Drive: {exc}")
            st.exception(exc)

    if connected and access_token:
        if st.button("Proses dokumen pending (maks. 3 file)", help="Ekstraksi teks pada runtime Streamlit Cloud. PDF scan ditandai untuk OCR lanjutan."):
            try:
                token = _get_valid_access_token(drive_service)
                with st.spinner("Mengunduh dan mengekstrak teks dokumen di cloud..."):
                    indexing_report = db.index_pending_drive_files(drive_service, token, max_files=3)
                st.session_state["gdrive_last_index_report"] = indexing_report
                st.rerun()
            except Exception as exc:
                st.error(f"Pemrosesan dokumen gagal: {exc}")
                st.exception(exc)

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
                        "Error": d.get("error_message"),
                    } for d in documents],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Belum ada dokumen. Cari/pilih folder Drive lalu lakukan scan metadata.")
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
