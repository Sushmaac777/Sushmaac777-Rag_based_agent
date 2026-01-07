import psycopg2
from psycopg2.extras import execute_values
from config import settings

class Database:
    """
    Handles connections and SQL operations for the RAG system.
    """
    def __init__(self):
        try:
            self.conn = psycopg2.connect(
                dbname=settings.DB_NAME,
                user=settings.DB_USER,
                password=settings.DB_PASS,
                host=settings.DB_HOST,
                port=settings.DB_PORT
            )
            self.conn.autocommit = True
            self.has_vector = self._check_vector_extension()
        except Exception as e:
            print(f"Error connecting to database: {e}")
            self.conn = None
            self.has_vector = False

    def _check_vector_extension(self):
        """Checks if the 'vector' type is available in the database."""
        with self.conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_type WHERE typname = 'vector'")
            return cur.fetchone() is not None

    def initialize_schema(self, schema_file="db/schema.sql"):
        """Reads the schema.sql file and executes it to set up tables and pgvector."""
        if not self.conn:
            return
        
        try:
            with open(schema_file, "r", encoding="utf-8") as f:
                schema_sql = f.read()
            
            with self.conn.cursor() as cur:
                cur.execute(schema_sql)
                print("✓ Database schema initialized successfully.")
        except Exception as e:
            print(f"Error initializing schema: {e}")

    def insert_document(self, filename, metadata=None):
        """Inserts a document record and returns the document_id."""
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (filename, metadata) VALUES (%s, %s) ON CONFLICT (filename) DO UPDATE SET metadata = EXCLUDED.metadata RETURNING id",
                (filename, metadata)
            )
            return cur.fetchone()[0]

    def insert_chunks(self, document_id, chunks, embeddings):
        """Inserts multiple chunks and their embeddings in a single batch. Clears old chunks first."""
        data = [
            (document_id, chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
        ]
        with self.conn.cursor() as cur:
            # Clear existing chunks for this document to avoid duplicates
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            
            execute_values(
                cur,
                "INSERT INTO chunks (document_id, content, embedding) VALUES %s",
                data
            )

    def search_similar_chunks(self, query_vector, limit=5):
        """
        Retrieves the most similar chunks.
        """
        if not self.has_vector:
            return self._fallback_search(limit)

        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.content, 1 - (c.embedding <=> %s::vector) AS similarity, d.filename
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (query_vector, query_vector, limit)
            )
            return cur.fetchall()

    def search_hybrid(self, query_text, query_vector, limit=5):
        """
        Combines Semantic Search (Vector) and Keyword Search (FTS) 
        using Reciprocal Rank Fusion (RRF).
        """
        if not self.has_vector:
            return self._fallback_search(limit)

        sql = """
        WITH vector_search AS (
            SELECT c.id, c.content, c.document_id, (c.embedding <=> %s::vector) as distance, row_number() OVER (ORDER BY c.embedding <=> %s::vector) as rank
            FROM chunks c
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        ),
        keyword_search AS (
            SELECT c.id, c.content, c.document_id, NULL::float as distance, row_number() OVER (ORDER BY ts_rank_cd(c.fts_tokens, websearch_to_tsquery('english', %s)) DESC) as rank
            FROM chunks c
            WHERE c.fts_tokens @@ websearch_to_tsquery('english', %s)
            ORDER BY ts_rank_cd(c.fts_tokens, websearch_to_tsquery('english', %s)) DESC
            LIMIT %s
        )
        SELECT 
            COALESCE(vs.content, ks.content) as content,
            (COALESCE(1.0 / (60 + vs.rank), 0.0) + COALESCE(1.0 / (60 + ks.rank), 0.0)) as rrf_score,
            d.filename,
            vs.distance
        FROM vector_search vs
        FULL OUTER JOIN keyword_search ks ON vs.id = ks.id
        JOIN documents d ON COALESCE(vs.document_id, ks.document_id) = d.id
        ORDER BY rrf_score DESC
        LIMIT %s
        """
        with self.conn.cursor() as cur:
            # Added extra query_vector for the distance calculation placeholder
            cur.execute(sql, (query_vector, query_vector, query_vector, limit*2, query_text, query_text, query_text, limit*2, limit))
            return cur.fetchall()

    def _fallback_search(self, limit):
        print("⚠️ WARNING: pgvector extension not found. Returning first N chunks as fallback context.")
        with self.conn.cursor() as cur:
            # Return matching columns: content, score, filename, vector_distance
            cur.execute("SELECT content, 0.0, 'unknown', NULL::float FROM chunks LIMIT %s", (limit,))
            return cur.fetchall()

    def close(self):
        if self.conn:
            self.conn.close()
