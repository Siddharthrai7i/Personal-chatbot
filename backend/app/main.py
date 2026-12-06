import logging

# NumPy 2.x compatibility patch for ChromaDB
import numpy as np
for _alias, _target in [
    ('float_', np.float64),
    ('uint', np.uint64),
    ('int_', np.int64),
    ('complex_', np.complex128),
]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _target)

from contextlib import asynccontextmanager
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Configure logging format and level
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s:%(lineno)s] - %(message)s"
)
logger = logging.getLogger("sid")

# Import configuration
from app.config import (
    GOOGLE_API_KEY, GROQ_API_KEY, CHROMA_DB_PATH, COLLECTION_NAME,
    TOP_K_RESULTS, EMBEDDING_MODEL, LLM_MODEL, MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS, MANIFEST_PATH, BACKEND_HOST, BACKEND_PORT,
    ensure_directories, log_config
)

# Import core components
from app.core.vector_store import VectorStore
from app.core.embeddings import EmbeddingGenerator
from app.core.llm_handler import LLMHandler
from app.core.retriever import Retriever
from app.core.code_parser import CodeParser
from app.core.codebase_sync import CodebaseSynchronizer

# Import API routers
from app.api import health, query, codebase

# Global components
vector_store = None
retriever = None
code_parser = None
synchronizer = None
embedding_generator = None
llm_handler = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle management for Sid."""
    logger.info("Initializing Sid - Local Codebase RAG & Synchronization Engine...")
    load_dotenv(override=True)
    ensure_directories()
    log_config()

    global vector_store, retriever, code_parser, synchronizer, embedding_generator, llm_handler

    # 1. Initialize embeddings generator
    embedding_generator = EmbeddingGenerator(
        api_key=GOOGLE_API_KEY,
        model_name=EMBEDDING_MODEL
    )

    # 2. Initialize ChromaDB vector store
    vector_store = VectorStore(
        db_path=CHROMA_DB_PATH,
        collection_name=COLLECTION_NAME,
        embedding_generator=embedding_generator
    )

    # 3. Initialize Groq LLM handler for developer queries
    llm_handler = LLMHandler(
        api_key=GROQ_API_KEY,
        model_name=LLM_MODEL
    )

    # 4. Initialize code retriever
    retriever = Retriever(
        vector_store=vector_store,
        embedding_generator=embedding_generator,
        llm_handler=llm_handler,
        top_k=TOP_K_RESULTS
    )

    # 5. Initialize AST code parser
    code_parser = CodeParser(
        max_chunk_chars=MAX_CHUNK_CHARS,
        min_chunk_chars=MIN_CHUNK_CHARS
    )

    # 6. Initialize Codebase Synchronizer
    synchronizer = CodebaseSynchronizer(
        vector_store=vector_store,
        embedding_generator=embedding_generator,
        code_parser=code_parser,
        manifest_path=MANIFEST_PATH
    )

    # 7. Wire dependencies into routers
    health.set_vector_store(vector_store)
    query.set_retriever(retriever)
    codebase.set_dependencies(synchronizer, vector_store)

    logger.info("Sid engine components initialized successfully!")
    yield
    logger.info("Shutting down Sid engine...")


# Create FastAPI application
app = FastAPI(
    title="Sid - Local Codebase RAG & Sync Engine",
    description="Developer-first local codebase RAG, AST code parsing, and synchronization engine.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router)
app.include_router(codebase.router)
app.include_router(query.router)


@app.get("/")
async def root():
    """Root endpoint showing Sid status."""
    return {
        "engine": "Sid - Local Codebase RAG & Sync Engine",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "active"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=BACKEND_HOST, port=BACKEND_PORT, log_level="info")