from retrieval.search import retrieve_context
from reasoning.engine import ReasoningEngine
from embedding.embedder import Embedder

class RAGAgent:
    """
    The Orchestrator.
    
    This class ties together the retrieval and reasoning steps.
    """
    def __init__(self):
        self.reasoning_engine = ReasoningEngine()
        self.embedder = Embedder() # Initialize once to avoid reloading model
        self.history = []  # Stores recent exchanges: {"role": "user/assistant", "content": "..."}

    def ask(self, user_question):
        """
        The Agent Flow:
        1. User question enters.
        2. [RAG START] -> Query converted to vector.
        3. [RAG MID] -> Similarity search in PostgreSQL.
        4. [RAG END] -> Relevant chunks (context) fetched.
        5. [REASONING START] -> Context + Question wrapped in prompt.
        6. [REASONING MID] -> LLM processes prompt.
        7. [REASONING END] -> Final answer.
        
        WHERE RAG ENDS AND AGENT REASONING BEGINS:
        - RAG ends as soon as the relevant documents are on the agent's "desk" 
          (as Python strings).
        - Reasoning begins when the agent decides *how* to use those strings 
          to form a coherent answer for the user.
        """
        print(f"--- Agent received question: {user_question} ---")
        
        # 0. Contextualize Query (Fix pronouns using History)
        if self.history:
            print("Step 0: Contextualizing query...")
            # We rewrite the query for search, but keep the original for the user to see
            search_query = self.reasoning_engine.contextualize_query(user_question, self.history)
        else:
            search_query = user_question

        # 1. Retrieval
        # 1. Initial Retrieval
        print(f"Step 1: Retrieving context for: '{search_query}'")
        chunks = retrieve_context(search_query, embedder=self.embedder, limit=5)
        
        # Helper to get best distance from a list of chunks
        def get_best_distance(chunk_list):
            if not chunk_list: return float('inf')
            # Filter out None distances
            dists = [c.get('vector_distance') for c in chunk_list if c.get('vector_distance') is not None]
            return min(dists) if dists else float('inf')

        best_dist = get_best_distance(chunks)
        print(f"DEBUG: Best Initial Distance: {best_dist}")

        # 2. Check Logic & Expand if needed
        # Threshold: > 0.55 is considered WEAK or NO MATCH. 
        # If so, we should try to expand the query to find better chunks.
        if best_dist > 0.55:
            print(f"   Initial match weak ({best_dist:.4f} > 0.55). Expanding query...")
            queries = self.reasoning_engine.expand_query(search_query)
            
            # Add original query to ensure we don't lose it
            search_queries = [search_query] + queries
            
            all_chunks = []
            seen_content = set()
            
            print("Step 1b: Retrieving for expanded queries...")
            for q in search_queries:
                new_chunks = retrieve_context(q, embedder=self.embedder, limit=3)
                for chunk in new_chunks:
                    if chunk['content'] not in seen_content:
                        all_chunks.append(chunk)
                        seen_content.add(chunk['content'])
            
            # Update chunks with the expanded set (top 10 unique)
            chunks = all_chunks[:10]
            best_dist = get_best_distance(chunks)
            print(f"DEBUG: Best Expanded Distance: {best_dist}")

        if not chunks:
             return "I don't know the answer based on the provided documents."

        # Debug Logs
        print("DEBUG: Final Selected Chunks:")
        for idx, c in enumerate(chunks[:3]): # Log top 3
             dist_val = c.get('vector_distance')
             dist_str = f"{dist_val:.5f}" if dist_val is not None else "None"
             snippet = c['content'][:30].replace('\n', ' ')
             print(f"  [{idx}] Distance: {dist_str} | Content: {snippet}...")

        # FINAL CONFIDENCE CHECK
        # Relaxed Thresholds for HR Agent (More permissive)
        # Strong: < 0.78 (Similarity > 0.22) - Accepts 0.74 match
        # Weak: 0.78 - 0.85
        # No Match: > 0.85
        
        # Keyword-only match (distance is None) -> Trust the keyword hit.
        if best_dist is None or best_dist == float('inf'):
             print("DEBUG: Confidence Band: STRONG_MATCH (Keyword/RRF)")
             context_chunks = chunks

        elif best_dist < 0.78:
            print("DEBUG: Confidence Band: STRONG_MATCH")
            context_chunks = chunks
        
        # Weak: 0.78 - 0.85
        elif 0.78 <= best_dist <= 0.85:
            print("DEBUG: Confidence Band: WEAK_MATCH")
            return "The documents discuss related topics, but don't explicitly answer your specific question. Could you clarify what you're looking for?"
            
        # No Match: > 0.85
        else:
            print("DEBUG: Confidence Band: NO_MATCH")
            return "I don't know the answer based on the provided documents."

        # 2. Reasoning (The 'G' in RAG, powered by Agent logic)
        print(f"Step 2: Reasoning with {len(context_chunks)} chunks of context...")
        answer = self.reasoning_engine.generate_answer(user_question, context_chunks, self.history)
        
        # 3. Update History (Keep last 5 exchanges to avoid prompt bloat)
        self.history.append({"role": "user", "content": user_question})
        self.history.append({"role": "assistant", "content": answer})
        self.history = self.history[-10:]  # 5 turns = 10 messages
        
        return answer

if __name__ == "__main__":
    agent = RAGAgent()
    
    # Example queries
    queries = [
        "How many leave days can I carry over?",
        "What is the policy for working from home?",
        "When do performance reviews happen?"
    ]
    
    for q in queries:
        ans = agent.ask(q)
        print(f"ANSWER: {ans}\n")
