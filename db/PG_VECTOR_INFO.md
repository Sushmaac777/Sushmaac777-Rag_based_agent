# Database Schema and pgvector Explanation

## Schema Design

We need two primary tables:
1. `documents`: Stores the source material at a high level (filename, metadata).
2. `chunks`: Stores the actual text segments and their corresponding vector embeddings.

### `documents` Table
```sql
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    metadata JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

### `chunks` Table
```sql
CREATE TABLE chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding vector(1536), -- 1536 is standard for OpenAI; adjust for other models
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

---

## Vector Indexing in pgvector

### How it works
Standard B-Tree indexes are for exact matches or range queries on 1D data. Vectors are multi-dimensional. We use **Approximate Nearest Neighbor (ANN)** indexing to find "close enough" vectors without scanning the entire table.

### Index Types: HNSW vs IVFFlat

- **IVFFlat (Inverted File with Flat Compression)**:
    - Splits vectors into clusters (lists).
    - Faster build time, lower memory usage.
    - Requires training with data for optimal performance.
- **HNSW (Hierarchical Navigable Small Worlds)**:
    - Creates a graph-based structure where nodes are vectors.
    - **Recommended for most production RAG systems**.
    - Faster search (higher query throughput) and better recall (accuracy).
    - Higher memory usage and slower build time than IVFFlat.

**We will use HNSW because it provides the best performance/accuracy trade-off for retrieval.**

---

## Setup SQL

```sql
-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create tables (as defined above)
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    metadata JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding vector(1536), 
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Create HNSW Index
-- We use cosine distance (vector_cosine_ops) for RAG as it's scale-invariant.
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
```
