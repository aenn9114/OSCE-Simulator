# OSCE Simulator — Medical Library Cloud (RAG v1)

This branch integrates the existing Streamlit application with the Neon development branch.

## What's included

- Neon PostgreSQL connection through `DATABASE_URL` (supports top-level Streamlit Secret or `[neon].DATABASE_URL`).
- Medical Library page: Neon health check, Google Drive OAuth, metadata scan, document processing, and keyword search.
- Drive metadata sync to `medical_library.medical_documents`.
- Text extraction from text-based PDF, DOCX, TXT, and Markdown in the hosted Streamlit runtime.
- Chunk storage in `medical_library.medical_chunks` with page metadata.
- PostgreSQL full-text retrieval connected to the existing `RagOscePipeline` for Diskusi AI and Materi 17 Bagian.
- RAGFlow references removed from Python modules.

## Important scope notes

This is the first cloud-connected milestone, not the complete multimodal RAG pipeline:

- Current retrieval is PostgreSQL full-text/phrase search. The vector column (384 dimensions) and HNSW index are provisioned, but embedding generation and vector retrieval are not yet active.
- Scanned PDFs are marked `needs_review`; OCR with MinerU/PaddleOCR cloud processing is a subsequent step.
- Indexing currently processes at most 3 files per button click and each file is capped at 20 MB to avoid exhausting Streamlit Community Cloud resources.
- Google Drive OAuth tokens are held only in Streamlit session state and are not persisted unencrypted. Reconnect Drive after the session/runtime expires. A secure encrypted refresh-token vault must be implemented before unattended scheduled sync.
- Do not use the database owner credentials in the app. Use role `osce_medical_library_app` on branch `medical-library-rag-dev`.

## Streamlit Secrets

Either format is supported:

```toml
DATABASE_URL = "postgresql://..."
```

or:

```toml
[neon]
DATABASE_URL = "postgresql://..."
```

Use the connection string for database `neondb`, branch `medical-library-rag-dev`, role `osce_medical_library_app`, preferably with Neon's pooled host for application traffic and `sslmode=require`.

Never commit `.env` or `.streamlit/secrets.toml` to GitHub.

## Deploy

1. Replace the corresponding files in the GitHub repository connected to Streamlit with this package's files.
2. Keep other project assets if they are not present in this ZIP; this package includes the complete ten Python/source files from the provided archive plus the new RAG modules.
3. Ensure `requirements.txt` is updated.
4. Commit and push to the tracked GitHub branch.
5. Streamlit Community Cloud will redeploy the app.
6. Open Medical Library. Confirm Neon shows `Terhubung` and role `osce_medical_library_app`.
7. Connect Google Drive, scan the `OSCE Medical Library` folder, then process pending documents.
8. Search a phrase from one of the processed files.

## Database schema

The migration used for the development branch is in `migrations/001_medical_library.sql`. The live development branch already has the `medical_library` schema, `medical_documents`, `medical_chunks`, and pgvector 0.8.7 enabled.
