from ingestion.loader import load_documents
from ingestion.chunker import chunk_text
from embedding.embedder import Embedder
from db.database import Database

def run_ingestion_pipeline(docs_dir="data"):
    """
    Orchestrates the full ingestion process:
    1. Load text files
    2. Chunk them
    3. Generate embeddings
    4. Store in PostgreSQL
    """
    db = Database()
    if not db.conn:
        print("Pipeline aborted: Could not connect to database.")
        return

    embedder = Embedder()
    documents = load_documents(docs_dir)

    for doc in documents:
        filename = doc["filename"]
        content = doc["content"]

        print(f"Processing {filename}...")
        
        # Step 1: Insert document record (or update if exists)
        doc_id = db.insert_document(filename)

        # Step 2: Create chunks
        chunks = chunk_text(content)

        # Step 3: Generate embeddings for each chunk
        embeddings = [embedder.get_embedding(chunk) for chunk in chunks]

        # Step 4: Save chunks to DB
        db.insert_chunks(doc_id, chunks, embeddings)
        print(f"Successfully ingested {len(chunks)} chunks from {filename}.")

    db.close()

if __name__ == "__main__":
    run_ingestion_pipeline()
