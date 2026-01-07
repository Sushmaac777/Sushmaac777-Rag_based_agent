from ingestion.pipeline import run_ingestion_pipeline
from agent import RAGAgent
from db.database import Database

def main():
    """
    Main entry point for the RAG Agent Demo.
    
    This script:
    1. Runs the ingestion pipeline (Loading -> Chunking -> Embedding -> Database).
    2. Initializes the RAG Agent.
    3. Executes sample queries using the agent.
    """
    
    print("------------------------------------------")
    print("   RAG AGENT: STARTING FULL DEMO   ")
    print("------------------------------------------\n")

    # Step 1: Ingestion
    print("--- PHASE 0: INITIALIZING DATABASE ---")
    db_init = Database()
    if db_init.conn:
        db_init.initialize_schema()
        db_init.close()
    else:
        print(" Could not connect to database for initialization.")
        return

    # Step 1: Ingestion
    print("\n--- PHASE 1: INGESTING DOCUMENTS ---")
    try:
        run_ingestion_pipeline()
    except Exception as e:
        print(f" Ingestion failed: {e}")
        print("💡 Make sure your PostgreSQL database is running and schema is applied.")
        return

    print("\n--- PHASE 2: INITIALIZING AGENT ---")
    agent = RAGAgent()

    # Step 2: Querying
    print("\n--- PHASE 3: RUNNING QUERIES ---")
    queries = [
        "How many days of annual leave do I get?",
        "Tell me about the Work from Home policy.",
        "When is the performance review?"
    ]

    for q in queries:
        answer = agent.ask(q)
        print(f"Q: {q}")
        print(f"A: {answer}\n")
        print("-" * 40)

    print("\n==========================================")
    print("       RAG AGENT DEMO COMPLETED      ")
    print("==========================================")

if __name__ == "__main__":
    main()
