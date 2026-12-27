from __future__ import annotations

from typing import Any, Callable
import streamlit as st

from google_drive_service import DriveMappingEntry, GoogleDriveService


def _status_badge(status: str) -> str:
    s = (status or "").lower()
    if s in ("synced", "updated", "indexed", "ready"):
        return f'<span class="osce-chip">✅ {status}</span>'
    if s == "deleted":
        return '<span class="osce-chip">🗑️ deleted</span>'
    if s == "error":
        return '<span class="osce-chip">⚠️ error</span>'
    return f'<span class="osce-chip">⏳ {status or "pending"}</span>'


def render_medical_library_page(
    *,
    drive_service: GoogleDriveService,
    ragflow_connected: bool,
    ragflow_status_text: str,
    dataset_id: str,
    on_sync_now: Callable[[str, str], tuple[dict[str, DriveMappingEntry], dict[str, Any]]],
) -> None:
    """Halaman Medical Library dengan gaya Dark Glassmorphism + Medical Teal OSCE Simulator."""
    state_store_raw = drive_service.store.load() if drive_service.store else {}
    mappings: dict[str, DriveMappingEntry] = drive_service.load_mappings()

    access_token = str(st.session_state.get("gdrive_access_token") or "").strip()
    refresh_token = str(st.session_state.get("gdrive_refresh_token") or "").strip()

    drive_connected = False
    drive_status_text = "Belum terhubung"
    if access_token:
        drive_connected, drive_status_text = drive_service.check_connection(access_token)
        if not drive_connected and refresh_token and drive_service.is_oauth_configured():
            try:
                tok = drive_service.refresh_access_token(refresh_token)
                new_token = str(tok.get("access_token") or "").strip()
                if new_token:
                    st.session_state["gdrive_access_token"] = new_token
                    access_token = new_token
                    drive_connected, drive_status_text = drive_service.check_connection(access_token)
            except Exception:
                pass

    total_docs = len([m for m in mappings.values() if m.sync_status != "deleted"])
    indexed_docs = len(
        [m for m in mappings.values() if m.ragflow_document_id and m.sync_status in ("synced", "updated")]
    )
    last_sync = str(state_store_raw.get("last_sync_at") or "-")
    last_error = str(state_store_raw.get("last_error") or "")

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Dokumen", total_docs)
    k2.metric("Terindeks di RAGFlow", indexed_docs)
    k3.metric("Google Drive", "Connected" if drive_connected else "Disconnected")
    k4.metric("RAGFlow", "Connected" if ragflow_connected else "Disconnected")

    # Status Panel (Glassmorphism)
    st.markdown('<div class="osce-panel"><div class="osce-kicker">Koneksi & Sinkronisasi</div>', unsafe_allow_html=True)
    c_info, c_act = st.columns([3, 1.4])
    with c_info:
        folder_name = str(
            st.session_state.get("gdrive_folder_name")
            or state_store_raw.get("folder_name")
            or drive_service.default_folder_name
        )
        st.markdown(f"**Folder Sumber:** `{folder_name}` · **Dataset RAGFlow:** `{dataset_id or 'Belum diatur'}`")
        st.caption(f"Drive: {drive_status_text} · RAGFlow: {ragflow_status_text} · Sinkronisasi terakhir: {last_sync}")
    with c_act:
        b1, b2 = st.columns(2)
        sync_clicked = b1.button("🔄 Sync Now", type="primary", use_container_width=True, key="ml_sync_now")
        refresh_clicked = b2.button("↻ Refresh", use_container_width=True, key="ml_refresh")
    st.markdown("</div>", unsafe_allow_html=True)

    if last_error:
        st.error(f"⚠️ **Indikator Error Sinkronisasi:** {last_error}")

    # OAuth 2.0 & Folder Selector
    with st.expander("🔐 Koneksi Google Drive (OAuth 2.0) & Pilih Folder", expanded=not drive_connected):
        if drive_service.is_oauth_configured():
            auth_url = drive_service.build_auth_url(state="osce-medical-library", prefer_scoped=True)
            st.link_button("Hubungkan Google Drive", auth_url, use_container_width=False)
            auth_code = st.text_input(
                "Tempel Authorization Code (setelah redirect OAuth)",
                type="password",
                key="gdrive_auth_code_input",
            )
            if st.button("Tukar Code & Simpan Token Sesi", key="gdrive_exchange_btn"):
                try:
                    tokens = drive_service.exchange_code_for_tokens(auth_code)
                    if tokens.get("access_token"):
                        st.session_state["gdrive_access_token"] = tokens["access_token"]
                    if tokens.get("refresh_token"):
                        st.session_state["gdrive_refresh_token"] = tokens["refresh_token"]
                    st.success("Token Google Drive berhasil disimpan pada sesi ini.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal menukar token OAuth: {exc}")
        else:
            st.info(
                "Set `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, dan `GOOGLE_OAUTH_REDIRECT_URI` "
                "di Secrets/env untuk login OAuth penuh."
            )

        if drive_connected:
            try:
                folders = drive_service.list_folders(access_token)
                if folders:
                    labels = [f"{f['name']} ({f['id'][:8]}...)" for f in folders]
                    id_map = {labels[i]: folders[i] for i in range(len(folders))}
                    current_id = st.session_state.get("gdrive_folder_id") or state_store_raw.get("folder_id")
                    default_idx = 0
                    for idx, f in enumerate(folders):
                        if f["id"] == current_id or f["name"].lower() == drive_service.default_folder_name.lower():
                            default_idx = idx
                            break
                    chosen = st.selectbox("Folder Sumber Medical Library", labels, index=default_idx, key="ml_folder_select")
                    sel = id_map[chosen]
                    st.session_state["gdrive_folder_id"] = sel["id"]
                    st.session_state["gdrive_folder_name"] = sel["name"]
            except Exception as exc:
                st.warning(f"Gagal memuat daftar folder Drive: {exc}")

    # Eksekusi Sync Now
    if sync_clicked:
        folder_id = str(st.session_state.get("gdrive_folder_id") or state_store_raw.get("folder_id") or "").strip()
        folder_name = str(
            st.session_state.get("gdrive_folder_name")
            or state_store_raw.get("folder_name")
            or drive_service.default_folder_name
        )
        if not drive_connected:
            st.warning("Hubungkan Google Drive terlebih dahulu sebelum menjalankan Sync Now.")
        elif not ragflow_connected or not dataset_id:
            st.warning("Koneksi RAGFlow atau Dataset ID belum siap.")
        else:
            try:
                with st.spinner("Menyinkronkan dokumen incremental ke RAGFlow..."):
                    if not folder_id:
                        resolved = drive_service.resolve_library_folder(access_token)
                        folder_id, folder_name = resolved["id"], resolved["name"]
                        st.session_state["gdrive_folder_id"] = folder_id
                        st.session_state["gdrive_folder_name"] = folder_name
                    mappings, report = on_sync_now(folder_id, folder_name)
                st.success(
                    f"Sinkronisasi selesai: +{report.get('uploaded', 0)} baru, "
                    f"~{report.get('updated', 0)} diperbarui, "
                    f"={report.get('skipped', 0)} dilewati, "
                    f"-{report.get('deleted_or_disabled', 0)} dihapus/nonaktif."
                )
                if report.get("errors"):
                    st.warning("Beberapa item gagal: " + "; ".join(report["errors"][:3]))
                st.rerun()
            except Exception as exc:
                st.error(f"Sinkronisasi gagal: {exc}")

    if refresh_clicked:
        st.rerun()

    # Daftar Dokumen
    st.markdown('<div class="osce-panel"><div class="osce-kicker">Daftar Dokumen Medical Library</div>', unsafe_allow_html=True)
    if not mappings:
        st.info("Belum ada dokumen yang tercatat. Hubungkan Google Drive lalu klik **Sync Now**.")
    else:
        categories = sorted({m.category for m in mappings.values() if m.category})
        filter_cat = st.selectbox("Filter Kategori", ["Semua"] + categories, key="ml_cat_filter")
        rows = []
        for m in mappings.values():
            if filter_cat != "Semua" and m.category != filter_cat:
                continue
            size_kb = round((m.size_bytes or 0) / 1024, 1)
            rows.append({
                "Nama File": m.name,
                "Kategori": m.category,
                "Ukuran (KB)": size_kb,
                "Modified": m.modified_time or "-",
                "RAGFlow Doc ID": (m.ragflow_document_id[:12] + "…") if m.ragflow_document_id else "-",
                "Status": m.sync_status,
            })
        st.table(rows)
    st.markdown("</div>", unsafe_allow_html=True)