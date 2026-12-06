# ⚡ Sid — Local Codebase RAG & Synchronization Engine Documentation

Welcome to the comprehensive technical documentation for **Sid** — a local codebase RAG and synchronization engine for developers.

---

## 📋 Table of Contents
1. [Overview & Pivot Context](#-overview--pivot-context)
2. [Core Architecture & Data Flow](#-core-architecture--data-flow)
3. [AST-Based Code Parsing](#-ast-based-code-parsing)
4. [Incremental Codebase Synchronization](#-incremental-codebase-synchronization)
5. [Developer CLI (`sid.py`)](#-developer-cli-sidpy)
6. [API Endpoints Reference](#-api-endpoints-reference)
7. [Environment Configuration](#-environment-configuration)
8. [Installation & Setup](#-installation--setup)

---

## 🌐 Overview & Pivot Context

**Sid** is designed for software developers who want an intelligent, local, low-latency copilot for their codebases. Unlike generic document chatbots that treat files as flat text paragraphs, Sid:
- Analyzes code structure using Python's **Abstract Syntax Tree (AST)** and language-aware chunking.
- Understands function signatures, class boundaries, decorators, docstrings, imports, and call dependencies.
- Maintains line number attribution (`file_path:start_line-end_line`) for every indexed symbol.
- Detects file additions, modifications, and deletions through file content hashing (SHA256).
- Provides an intuitive CLI interface (`sid.py`) and a FastAPI REST API with real-time SSE streaming.

---

## 🏗️ Core Architecture & Data Flow

```text
[ Developer CLI / REST API ]
             │
             ▼
  ┌───────────────────────┐
  │  FastAPI Backend / CLI │
  └──────────┬────────────┘
             │
     ┌───────┴────────┐
     ▼                ▼
[ Codebase Sync ]  [ Code RAG Query ]
     │                │
File Tree Walk     Query Embeddings
(.gitignore aware) (Gemini Embeddings)
     │                │
AST Code Parser       ▼
(Functions/Classes) Similarity Search
     │             (ChromaDB Top-K)
     ▼                │
Vector Embeddings     ▼
(Gemini Embeddings)Prompt Construction
     │             (Exact File & Line Context)
     ▼                │
ChromaDB Store ───────┤
                      ▼
               Groq LLaMA 3.1 LLM
                      │
               SSE / Direct Stream
                      │
                      ▼
               Developer Terminal / Client
```

---

## 🧩 AST-Based Code Parsing (`code_parser.py`)

For Python files, the engine utilizes Python's built-in `ast` module:
- **Functions & Async Functions (`ast.FunctionDef`, `ast.AsyncFunctionDef`)**:
  - Extracts full source text, starting and ending lines (`lineno`, `end_lineno`), arguments, and docstrings.
- **Classes (`ast.ClassDef`)**:
  - Compact classes are indexed as single units.
  - Large classes are subdivided into class header definitions and individual method chunks (`ClassName.method_name`).
- **Module Preamble**:
  - Extracts module-level docstrings, imports, and configuration.
- **Multi-Language Support**:
  - Supports JS, TS, Go, Rust, Java, C/C++, HTML, CSS, JSON, YAML, SQL, Shell, Markdown with block boundary preservation.

---

## 🔄 Incremental Codebase Synchronization (`codebase_sync.py`)

- **Change Detection**: Computes SHA256 hashes of each file and compares against `./Data/sid_manifest.json`.
- **Skip Unchanged Files**: Avoids redundant API calls and re-embedding.
- **Purge Obsolete Vectors**: Automatically deletes old vectors when a file is modified or deleted from the repo.
- **Respects Ignore Rules**: Automatically ignores `.git`, `node_modules`, `venv`, `dist`, `build`, `__pycache__`, and `.gitignore` patterns.

---

## 💻 Developer CLI (`sid.py`)

| Command | Usage | Description |
| :--- | :--- | :--- |
| `sync` | `python sid.py sync [path] [--force]` | Scans and synchronizes codebase directory |
| `query` | `python sid.py query "<question>" [--top-k 5] [--file path]` | Queries the codebase and prints answer with line citations |
| `stats` | `python sid.py stats [-v]` | Displays total chunks, files, languages, and symbols |
| `files` | `python sid.py files` | Lists all indexed files in the codebase |
| `reset` | `python sid.py reset` | Clears vector store and sync manifest |
| `serve` | `python sid.py serve [--port 8000]` | Starts the FastAPI server |

---

## 🔌 API Endpoints Reference

### 1. Codebase Management
- `POST /codebase/sync`: Synchronizes a codebase directory (request: `{ "path": ".", "force_reindex": false }`).
- `GET /codebase/stats`: Returns codebase index stats (files, chunks, languages, symbols).
- `GET /codebase/files`: Returns list of indexed files.
- `DELETE /codebase/files/{file_path:path}`: Purges a file's vectors from ChromaDB.
- `POST /codebase/reset`: Wipes the vector database and manifest.

### 2. Code Querying
- `POST /query`: Synchronous RAG query returning answers and `CodeSourceInfo` metadata.
- `POST /query/stream`: Server-Sent Events (SSE) streaming query endpoint.

### 3. System
- `GET /health`: Health status, DB connectivity, and index statistics.
- `GET /`: Root endpoint with engine metadata.

---

## ⚙️ Environment Configuration

```ini
GOOGLE_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
EMBEDDING_MODEL=models/gemini-embedding-001
LLM_MODEL=llama-3.1-8b-instant
CHROMA_DB_PATH=./Data/chroma_db
COLLECTION_NAME=sid_codebase
```
