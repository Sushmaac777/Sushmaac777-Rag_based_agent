-- RAG Database Schema

-- 1. Enable pgvector if available
DO $$ 
BEGIN
    CREATE EXTENSION IF NOT EXISTS vector;
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'pgvector extension not found. Enabling fallback storage mode.';
END $$;

-- 2. Documents table
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL UNIQUE,
    metadata JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Chunks table
CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding vector(384),
    fts_tokens tsvector, -- Full-Text Search tokens
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 4. Indexes
-- HNSW Vector Index
DO $$ 
BEGIN
    IF EXISTS (SELECT 1 FROM pg_type WHERE typname = 'vector') THEN
        CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw 
        ON chunks USING hnsw (embedding vector_cosine_ops);
    END IF;
END $$;

-- GIN Index for Full-Text Search
CREATE INDEX IF NOT EXISTS idx_chunks_fts ON chunks USING GIN (fts_tokens);

-- 5. Trigger to automatically update fts_tokens
CREATE OR REPLACE FUNCTION chunks_fts_trigger() RETURNS trigger AS $$
begin
  new.fts_tokens := to_tsvector('english', new.content);
  return new;
end
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_chunks_fts ON chunks;
CREATE TRIGGER trg_chunks_fts BEFORE INSERT OR UPDATE
    ON chunks FOR EACH ROW EXECUTE FUNCTION chunks_fts_trigger();
