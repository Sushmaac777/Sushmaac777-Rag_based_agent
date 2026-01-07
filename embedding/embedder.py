from sentence_transformers import SentenceTransformer
from config import settings

class Embedder:
    """
    Handles converting text strings into vector embeddings using SentenceTransformers.
    This runs 100% locally and is free.
    """
    def __init__(self):
        self.model_name = settings.EMBEDDING_MODEL
        self.dimensions = settings.EMBEDDING_DIMENSIONS
        print(f"Loading embedding model: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)

    def get_embedding(self, text):
        """
        Generates an embedding for the given text using the local model.
        """
        embedding = self.model.encode([text])[0]
        return embedding.tolist()

if __name__ == "__main__":
    embedder = Embedder()
    v = embedder.get_embedding("hello world")
    print(f"Embedding length: {len(v)}")
    print(f"First 5 dimensions: {v[:5]}")
