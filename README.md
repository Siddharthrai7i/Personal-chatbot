# ⚡ Sid — Local Codebase RAG & Synchronization Engine

**Sid** is a developer-first local codebase RAG (Retrieval-Augmented Generation) and synchronization engine. It transforms your local repository into an intelligent, vector-indexed knowledge graph using AST (Abstract Syntax Tree) code parsing, Google Gemini vector embeddings, ChromaDB, and Groq's high-speed LLaMA 3.1 inference.

Designed for CLI-driven workflows and developer tooling, Sid understands code structure, functions, classes, dependencies, and call chains, providing precise code references down to exact file paths and line numbers.

---

## 🚀 Tech Stack

- **CLI & Core:** Python 3.9+ with Python `ast` syntax tree parsing
- **API Server:** FastAPI (Asynchronous REST API + Server-Sent Events)
- **Vector Database:** ChromaDB (`langchain-chroma`)
- **Embeddings:** Google Gemini API (`models/gemini-embedding-001`)
- **LLM Engine:** Groq API (`llama-3.1-8b-instant`) with LangChain LCEL
- **Code Parser:** AST-based function/class extraction for Python + multi-language structural chunking

---

## 📁 Repository Structure

```text
├── sid.py                  # Developer CLI (sync, query, stats, files, reset, serve)
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI Routers (health, codebase, query)
│   │   ├── core/           # Core Engine Modules
│   │   │   ├── code_parser.py     # AST-based Python parser & language chunker
│   │   │   ├── codebase_sync.py   # Codebase scanner, hasher & synchronizer
│   │   │   ├── vector_store.py    # ChromaDB wrapper with code metadata
│   │   │   ├── embeddings.py      # Google Gemini embedding generator
│   │   │   ├── llm_handler.py     # Groq LLaMA 3.1 developer copilot handler
│   │   │   └── retriever.py       # Codebase RAG retrieval & SSE streaming
│   │   ├── models/         # Pydantic schemas (CodeQueryRequest, SyncResponse, etc.)
│   │   ├── config.py       # Centralized engine configuration
│   │   └── main.py         # FastAPI application entry point
│   ├── requirements.txt    # Backend dependencies
│   └── reset_db.py         # Database reset utility
├── Data/                   # ChromaDB vectors and sync manifest (gitignored)
├── .env                    # Local environment variables
└── README.md               # Documentation
```

---

## 🛠️ Installation & Setup

### 1. Clone & Setup Virtual Environment
```bash
git clone https://github.com/Siddharthrai7i/Personal-chatbot.git
cd Personal-chatbot

python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r backend/requirements.txt
```

### 2. Configure Environment Variables
Create or verify your `.env` file in the root directory:
```ini
GOOGLE_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
EMBEDDING_MODEL=models/gemini-embedding-001
LLM_MODEL=llama-3.1-8b-instant
CHROMA_DB_PATH=./Data/chroma_db
COLLECTION_NAME=sid_codebase
```

---

## 💻 CLI Usage

Sid includes a CLI tool (`sid.py`) for developers:

### 1. Synchronize / Index Codebase
Scans repository, detects files, parses AST nodes, generates embeddings, and saves state.
```bash
# Sync current repository
python sid.py sync

# Sync a specific path
python sid.py sync /path/to/project

# Force re-index all files ignoring hash cache
python sid.py sync --force
```

### 2. Query Your Codebase
Ask architectural or implementation questions from your terminal:
```bash
python sid.py query "How is the ChromaDB vector store initialized?"

# Restrict context to a specific file
python sid.py query "What does the lifespan function do?" --file backend/app/main.py
```

### 3. Check Codebase Stats & Files
```bash
# View summary stats (total chunks, files, languages)
python sid.py stats

# List all currently indexed files
python sid.py files
```

### 4. Start the REST API Server
```bash
python sid.py serve --port 8000
```
Interactive API docs are available at `http://localhost:8000/docs`.

---

## 🔌 REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/codebase/sync` | Trigger codebase scan and synchronization |
| `GET` | `/codebase/stats` | Retrieve indexed files, chunks, and language stats |
| `GET` | `/codebase/files` | List all indexed files in ChromaDB |
| `DELETE` | `/codebase/files/{path}` | Purge a specific file and its vectors from index |
| `POST` | `/codebase/reset` | Clear the entire codebase vector index |
| `POST` | `/query` | Synchronous RAG query returning answer and file citations |
| `POST` | `/query/stream` | Server-Sent Events (SSE) streaming query response |
| `GET` | `/health` | System health check and index stats |
