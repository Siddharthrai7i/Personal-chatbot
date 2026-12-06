from typing import List, Dict, Optional, Generator, Any
import json
import logging
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

from app.core.vector_store import VectorStore
from app.core.embeddings import EmbeddingGenerator
from app.core.llm_handler import LLMHandler

logger = logging.getLogger(__name__)


def format_code_docs(docs) -> str:
    """Formats retrieved code documents with clear file and line headers for the LLM."""
    formatted_blocks = []
    for doc in docs:
        meta = doc.metadata or {}
        file_path = meta.get("file_path", meta.get("source_file", "unknown"))
        start_line = meta.get("start_line", "?")
        end_line = meta.get("end_line", "?")
        code_type = meta.get("code_type", "snippet")
        name = meta.get("name", "")
        lang = meta.get("language", "")

        header = f"### File: {file_path} (Lines {start_line}-{end_line}) | {code_type}: {name}"
        block = f"{header}\n```{lang}\n{doc.page_content}\n```"
        formatted_blocks.append(block)

    return "\n\n".join(formatted_blocks)


class Retriever:
    """
    Codebase RAG pipeline: retrieves AST code chunks and generates developer answers
    via LangChain LCEL.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_generator: EmbeddingGenerator,
        llm_handler: LLMHandler,
        top_k: int = 5
    ):
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.llm_handler = llm_handler
        self.top_k = top_k
        logger.info(f"Sid Code Retriever initialized. Top-K: {top_k}")

    def retrieve_and_generate(
        self, 
        query: str,
        top_k: Optional[int] = None,
        file_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """Synchronously retrieves relevant code snippets and generates an answer."""
        if not query or not query.strip():
            return {
                "success": False,
                "answer": None,
                "error": "Empty query provided",
                "sources": [],
                "chunks_used": 0
            }

        k = top_k or self.top_k
        logger.info(f"Querying codebase: '{query}' (top_k={k})")

        try:
            search_kwargs: Dict[str, Any] = {"k": k}
            if file_filter:
                search_kwargs["filter"] = {"source_file": file_filter}

            chroma_retriever = self.vector_store.db.as_retriever(search_kwargs=search_kwargs)

            # Retrieve documents
            docs = chroma_retriever.invoke(query)
            context_text = format_code_docs(docs)

            # Generate answer
            answer = self.llm_handler.generate_rag_response(query, [context_text])

            sources = []
            for doc in docs:
                meta = doc.metadata or {}
                sources.append({
                    "file_path": meta.get("file_path", meta.get("source_file", "unknown")),
                    "name": meta.get("name", "unknown"),
                    "code_type": meta.get("code_type", "snippet"),
                    "start_line": meta.get("start_line", 1),
                    "end_line": meta.get("end_line", 1),
                    "language": meta.get("language", "text"),
                    "code_snippet": doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else ""),
                    "similarity_score": 1.0
                })

            return {
                "success": True,
                "answer": answer,
                "sources": sources,
                "chunks_used": len(docs),
                "error": None
            }

        except Exception as e:
            logger.error(f"Error in codebase retrieve_and_generate: {e}")
            return {
                "success": False,
                "answer": None,
                "error": str(e),
                "sources": [],
                "chunks_used": 0
            }

    def retrieve_and_generate_stream(
        self,
        query: str,
        top_k: Optional[int] = None,
        file_filter: Optional[str] = None
    ) -> Generator[str, None, None]:
        """Streaming codebase RAG pipeline emitting SSE events."""
        if not query or not query.strip():
            yield f'data: {json.dumps({"error": "Empty query provided"})}\n\n'
            yield 'data: [DONE]\n\n'
            return

        k = top_k or self.top_k

        try:
            search_kwargs: Dict[str, Any] = {"k": k}
            if file_filter:
                search_kwargs["filter"] = {"source_file": file_filter}

            chroma_retriever = self.vector_store.db.as_retriever(search_kwargs=search_kwargs)
            docs = chroma_retriever.invoke(query)
            context_text = format_code_docs(docs)

            sources = []
            for doc in docs:
                meta = doc.metadata or {}
                sources.append({
                    "file_path": meta.get("file_path", meta.get("source_file", "unknown")),
                    "name": meta.get("name", "unknown"),
                    "code_type": meta.get("code_type", "snippet"),
                    "start_line": meta.get("start_line", 1),
                    "end_line": meta.get("end_line", 1),
                    "language": meta.get("language", "text"),
                    "code_snippet": doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else "")
                })

            # Stream LLM tokens
            for token in self.llm_handler.generate_rag_response_stream(query, [context_text]):
                yield f"data: {token}\n\n"

            # Send source metadata JSON
            yield f'data: {json.dumps({"sources": sources, "chunks_used": len(sources)})}\n\n'
            yield 'data: [DONE]\n\n'

        except Exception as e:
            logger.error(f"Error in retrieve_and_generate_stream: {e}")
            yield f'data: {json.dumps({"error": str(e)})}\n\n'
            yield 'data: [DONE]\n\n'

    def retrieve_only(
        self, 
        query: str,
        top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """Retrieves raw code chunks without invoking the LLM."""
        k = top_k or self.top_k
        try:
            chroma_retriever = self.vector_store.db.as_retriever(search_kwargs={"k": k})
            docs = chroma_retriever.invoke(query)
            return {
                "success": True,
                "count": len(docs),
                "chunks": [d.page_content for d in docs],
                "metadatas": [d.metadata for d in docs]
            }
        except Exception as e:
            logger.error(f"Error in retrieve_only: {e}")
            return {"success": False, "error": str(e), "chunks": [], "count": 0}