# Learning RAG: Common Beginner Mistakes

Building a RAG agent seems simple, but getting it "production-ready" is where the nuances lie. Here are common pitfalls to avoid:

## 1. Bad Chunking Strategy
- **Mistake**: Using a fixed character count for chunks that cuts off sentences in the middle.
- **Result**: Semantic meaning is lost because the vector embedding only sees half a thought.
- **Fix**: Use recursive character splitting or sentence-aware splitting, and always use **overlap**.

## 2. Ignoring Re-ranking
- **Mistake**: Relying solely on vector similarity for the final context.
- **Result**: Sometimes the most "similar" vector (mathematically) isn't the most "relevant" for the answer (semantically).
- **Fix**: Retrieve top 20 results via vector search, then use a "Cross-Encoder" or "Re-ranker" model to pick the best top 3 for the LLM.

## 3. Poor Grounding
- **Mistake**: Asking the LLM "What do you think about X?" without forcing it to use the context.
- **Result**: The LLM uses its training data (which might be outdated) instead of your HR policies.
- **Fix**: Use strict system prompts: "Use ONLY the provided context. If it's not there, say you don't know."

## 4. Vector Distance Confusion
- **Mistake**: Using L2 distance (Euclidean) for embeddings that were trained for Cosine similarity.
- **Result**: Unpredictable retrieval results.
- **Fix**: Always check your embedding provider's documentation. OpenAI recommends **Cosine Similarity**.

## 5. Over-reliance on vector search
- **Mistake**: Using vector search for "lookup" queries (e.g., "Find the policy named 2024-LEAVE-FINAL").
- **Result**: Vector search might fail on specific IDs or codes.
- **Fix**: Use hybrid search (keyword search + vector search) for precise lookups.

---

# How to Test This Agent

To test each step independently, you can run the `if __name__ == "__main__":` blocks I've added to each file:

1. **Ingestion**: `python -m rag.ingestion.loader` -> Check if files are read.
2. **Chunking**: `python -m rag.ingestion.chunker` -> Check if overlap works.
3. **Database**: `python -m rag.db.database` -> Check if connection and queries work.
4. **Agent**: `python -m rag.agent` -> Run the full end-to-end loop.
