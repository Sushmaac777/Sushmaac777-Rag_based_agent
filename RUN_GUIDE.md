# How to Run the RAG Agent

Follow these steps to get your RAG agent up and running.

## 1. Database Setup (PostgreSQL + pgvector)

Ensure you have PostgreSQL installed. **IMPORTANT:** Your error shows that `pgvector` is missing. You have two options to fix this:

### Option A: Use Docker (Easiest)
If you have Docker installed, run this command to get a PostgreSQL instance with `pgvector` pre-installed:
```bash
docker run --name pgvector-container -e POSTGRES_PASSWORD=password -p 5432:5432 -v pgvector-data:/var/lib/postgresql/data -d pgvector/pgvector:pg16
```
> [!NOTE]
> I corrected your `-p 5432:543` to `-p 5432:5432` and password to `password` to match your latest setup.

### Option B: Install pgvector on Windows (Manual)
1.  Download the latest release DLLs from [pgvector releases](https://github.com/pgvector/pgvector/releases).
2.  Copy the `vector.dll` to your PostgreSQL `lib` folder (e.g., `C:\Program Files\PostgreSQL\16\lib`).
3.  Copy the `vector.control` and `.sql` files to your PostgreSQL `share/extension` folder.
4.  Restart PostgreSQL.

### Option C: Plan B (No pgvector)
If you just want to see the ingestion work without similarity search, you can modify `db/schema.sql` to use `float8[]` instead of `vector(1536)`, but note that the search logic in `database.py` will then need to be converted to a mathematical function in SQL.

## 2. Environment Setup

1.  **Install Python Dependencies**:
    You'll need `psycopg2`, `numpy`, and `python-dotenv`.
    ```bash
    pip install psycopg2-binary numpy python-dotenv
    ```

2.  **Configure Environment Variables**:
    - Copy `.env.example` to `.env`.
    - Update the database credentials in `.env`. I have already updated your `.env` to:
      - `DB_NAME=vectordb`
      - `DB_PASS=password`

## 3. Run the Ingestion Pipeline

This step will read your HR documents from `data/`, chunk them, and store them in PostgreSQL.

```bash
python -m ingestion.pipeline
```

## 4. Run the Full Flow (Automated)

To re-ingest documents and run a test query:
```bash
python main.py
```

## 5. Ask Your Own Questions (Interactive)

To talk to the agent and ask your own questions:
```bash
python cli.py
```

## 6. Real AI Answers (Setup)

The system now uses **Local Embeddings** (free) but needs a "Brain" (LLM) for reasoning. You have two free options:

### Option A: Groq (Fast & Free API) - Recommended
1. Go to [Groq Console](https://console.groq.com/keys) and get a free API key.
2. Open your `.env` file and update:
   ```env
   LLM_PROVIDER=groq
   GROQ_API_KEY=your_key_here
   ```

### Option B: Ollama (100% Local)
1. Download and install [Ollama](https://ollama.com/).
2. Run `ollama run llama3` in your terminal to download the model.
3. Update your `.env`:
   ```env
   LLM_PROVIDER=ollama
   ```
