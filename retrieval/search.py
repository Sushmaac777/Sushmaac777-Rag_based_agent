from embedding.embedder import Embedder
from db.database import Database

def retrieve_context(query, limit=5, embedder=None):
    # ... docstring ...
    
    db = Database()
    if embedder is None:
        embedder = Embedder()

    # 1. Convert user question to a vector
    query_vector = embedder.get_embedding(query)

    # 2. Perform hybrid search (Sense + Keywords)
    results = db.search_hybrid(query, query_vector, limit=limit)
    
    db.close()
    
    # Return objects with content, score (RRF), source, and vector_distance
    # Defensive check: ensure row has enough columns
    return [{
        "content": row[0], 
        "score": row[1] if len(row) > 1 else 0.0, 
        "source": row[2] if len(row) > 2 else "unknown", 
        "vector_distance": row[3] if len(row) > 3 else None
    } for row in results]

if __name__ == "__main__":
    # Test retrieval
    query = "How many days of leave do I get?"
    context = retrieve_context(query)
    print(f"Query: {query}")
    print("Retrieved Context:")
    for i, chunk in enumerate(context):
        print(f"[{i+1}] {chunk}")
