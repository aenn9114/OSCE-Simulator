-- Initial schema for OSCE Simulator Medical Library.
-- Run only on the Neon development branch, not production.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS medical_library;

CREATE TABLE IF NOT EXISTS medical_library.medical_documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    drive_file_id TEXT NOT NULL UNIQUE,
    file_name TEXT NOT NULL,
    mime_type TEXT,
    drive_web_view_link TEXT,
    file_size_bytes BIGINT,
    drive_modified_time TIMESTAMPTZ,
    content_hash TEXT,
    processing_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (processing_status IN ('pending','processing','processed','needs_review','failed')),
    parser_name TEXT,
    parser_version TEXT,
    page_count INTEGER,
    error_message TEXT,
    indexed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS medical_library.medical_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES medical_library.medical_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    section_title TEXT,
    content TEXT NOT NULL,
    embedding public.vector(384),
    content_tsv TSVECTOR GENERATED ALWAYS AS
        (to_tsvector('simple', COALESCE(content, ''))) STORED,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_medical_documents_status
    ON medical_library.medical_documents(processing_status);
CREATE INDEX IF NOT EXISTS idx_medical_documents_modified
    ON medical_library.medical_documents(drive_modified_time DESC);
CREATE INDEX IF NOT EXISTS idx_medical_chunks_document
    ON medical_library.medical_chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_medical_chunks_tsv
    ON medical_library.medical_chunks USING GIN(content_tsv);
CREATE INDEX IF NOT EXISTS idx_medical_chunks_embedding_hnsw
    ON medical_library.medical_chunks USING hnsw (embedding public.vector_cosine_ops)
    WHERE embedding IS NOT NULL;

-- Least-privilege application access. Role is provisioned separately in Neon.
GRANT CONNECT ON DATABASE neondb TO osce_medical_library_app;
GRANT USAGE ON SCHEMA medical_library TO osce_medical_library_app;
GRANT SELECT, INSERT, UPDATE, DELETE
    ON ALL TABLES IN SCHEMA medical_library TO osce_medical_library_app;
GRANT USAGE, SELECT
    ON ALL SEQUENCES IN SCHEMA medical_library TO osce_medical_library_app;
