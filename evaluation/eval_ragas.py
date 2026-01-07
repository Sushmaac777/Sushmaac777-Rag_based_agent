import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agent import RAGAgent
from evaluation.ragas_wrapper import RagasGroqLLM, RagasEmbeddings
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset

def run_evaluation():
    print("--- Starting RAG Evaluation (RAGAS) ---")
    
    # 1. Setup Agent and Test Data
    agent = RAGAgent()
    
    questions = [
        "How many days of annual leave do I get?",
        "What is the policy for working from home?",
        "When does the performance review happen?",
        "Can I carry over my leave?",
        "Who is responsible for internet connection when working from home?"
    ]
    
    print(f"Generatng answers for {len(questions)} questions...")
    
    data = {
        "question": [],
        "answer": [],
        "contexts": []
    }
    
    # 2. Collect Data
    for q in questions:
        print(f"Processing: {q}")
        
        # We need to capture the retrieved chunks. 
        # The current agent.ask() returns string, so we'll inspect the internals slightly or update agent to return context.
        # For this script, let's just peek at agent.embedder interaction or better yet, verify via a slightly modified call.
        # Ideally, we update agent.ask to return (answer, context).
        # For now, let's manually call retrieval + reasoning to get the context list.
        
        # A. Expand Query (Replicating Agent Logic)
        queries = agent.reasoning_engine.expand_query(q)
        if q not in queries: queries.append(q)
        
        # B. Retrieve
        all_chunks = []
        seen = set()
        from retrieval.search import retrieve_context
        for sq in queries:
            chunks = retrieve_context(sq, embedder=agent.embedder, limit=3)
            for c in chunks:
                if c['content'] not in seen:
                    all_chunks.append(c)
                    seen.add(c['content'])
        
        context_chunks = all_chunks[:7]
        context_texts = [c['content'] for c in context_chunks] # Ragas needs list of strings
        
        # C. Generate Answer
        answer = agent.reasoning_engine.generate_answer(q, context_chunks, agent.history)
        
        data["question"].append(q)
        data["answer"].append(answer)
        data["contexts"].append(context_texts)

    # 3. Create Dataset
    dataset = Dataset.from_dict(data)
    
    # 4. Initialize Judges
    print("Initializing Judges (using Groq Llama-3)...")
    groq_llm = RagasGroqLLM()
    embeddings = RagasEmbeddings()
    
    # 5. Run Evaluation
    print("Running Ragas Evaluation...")
    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=groq_llm,
        embeddings=embeddings
    )
    
    print("\n--- Evaluation Results ---")
    print(results)
    
    # Save results
    df = results.to_pandas()
    df.to_csv("evaluation/results.csv", index=False)
    print("Results saved to evaluation/results.csv")

if __name__ == "__main__":
    run_evaluation()
