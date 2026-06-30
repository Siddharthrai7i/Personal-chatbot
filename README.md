# 💬 Personal RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot designed to act as a personal knowledge assistant. This application allows you to upload documents (PDF and TXT), processes and indexes them into a vector store, and enables conversations backed by your specific documents with streaming responses.

---

## 🚀 Tech Stack

- **Backend:** FastAPI (Python)
- **Frontend:** Streamlit (with a custom dark-mode, WhatsApp-inspired UI)
- **Vector Database:** ChromaDB
- **Embeddings:** Google Gemini API (`models/gemini-embedding-001`)
- **LLM Engine:** Groq API (`llama-3.1-8b-instant`)

---

## 📁 Repository Structure

```text
├── backend/
│   ├── app/
│   │   ├── api/            # API Endpoints (health, upload, query)
│   │   ├── core/           # Core Logic (vector store, embeddings, retriever, LLM handler)
│   │   ├── models/         # Pydantic schemas for requests/responses
│   │   ├── prompts/        # Prompt templates for RAG
│   │   ├── utils/          # Helper files (file handling, password manager)
│   │   └── main.py         # Backend API startup
│   ├── requirements.txt    # Backend python dependencies
│   └── reset_db.py         # CLI tool to reset the database
├── Frontend/
│   ├── chat_app.py         # Streamlit Chat Interface
│   └── requirements.txt    # Frontend python dependencies
├── Data/                   # Local storage for ChromaDB, uploads, and logs (gitignored)
├── .env                    # Local environment variables
└── README.md               # This file
```

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Siddharthrai7i/Personal-chatbot.git
cd Personal-chatbot
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory (based on `.env.prduction` or template below):
```ini
# API Keys
GOOGLE_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here

# Model Selection
EMBEDDING_MODEL=models/gemini-embedding-001
LLM_MODEL=llama-3.1-8b-instant

# Database Configuration
CHROMA_DB_PATH=./Data/chroma_db
COLLECTION_NAME=personal_knowledge

# Storage Settings
UPLOAD_DIR=./Data/uploads
LOG_DIR=./Data/logs

# Chunking Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Retrieval settings
TOP_K_RESULTS=5

# Server
PORT=8000
```

---

## 🏃 Running the Application

### Running the Backend (FastAPI)
1. Navigate to the backend folder:
   ```bash
   cd backend
   ```
2. Create and activate a python virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install backend dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the backend server:
   ```bash
   python app/main.py
   ```
   The API will be available at `http://localhost:8000`. You can view the API documentation at `http://localhost:8000/docs`.

### Running the Frontend (Streamlit)
1. Open a new terminal and navigate to the Frontend directory:
   ```bash
   cd Frontend
   ```
2. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run chat_app.py
   ```
   The UI will open in your browser at `http://localhost:8501`.

---

## 🔑 Key API Endpoints

- **`POST /upload`**: Upload and index a PDF/TXT document. Text is automatically chunked, embedded, and saved to ChromaDB.
- **`POST /query/stream`**: Query the chatbot. Responses are streamed via Server-Sent Events (SSE) with RAG context injected.
- **`GET /documents`**: Retrieve a list of all documents currently indexed in the database.
- **`DELETE /document/{filename}`**: Delete a document and its corresponding vector embeddings.
- **`POST /reset-database`**: Clear all collections and reset ChromaDB.
