# RAG Agent Architecture

This document explains the responsibility of each folder in this project.

## Project Structure

- **`config/`**: Contains configuration files and environment settings (e.g., database credentials, LLM API keys). It keeps sensitive and variable data out of the core logic.
- **`db/`**: Responsible for the database layer. This includes the SQL schema for PostgreSQL, connection pooling logic, and any migration scripts.
- **`data/`**: The local storage for raw source documents (e.g., `.txt` files) that will be processed into the RAG system.
- **`ingestion/`**: Contains the pipeline for reading raw documents, cleaning them, and splitting them into smaller, manageable "chunks".
- **`embedding/`**: Handles the conversion of text chunks into numerical vectors (embeddings) using LLM models.
- **`retrieval/`**: Logic for searching the database. It takes a user query, converts it to a vector, and uses `pgvector` to find the most relevant chunks in PostgreSQL.
- **`reasoning/`**: The "brain" of the agent. It takes the retrieved context and the user's question, constructs a grounded prompt, and interacts with the LLM to generate an answer.
- **`tests/`**: Contains test scripts to verify each component of the pipeline independently.
- **`agent.py`**: The orchestration script that ties all these components together into a single user-facing flow.
