import uuid
from datetime import datetime
from typing import List, Dict, Optional, Any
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

from langchain_chroma import Chroma

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Manages ChromaDB vector operations for storing, searching, and deleting 
    AST-parsed code chunks and developer symbols.
    """

    def __init__(
        self, 
        db_path: str, 
        collection_name: str = "sid_codebase",
        embedding_generator = None
    ):
        """
        Initialize LangChain Chroma client for codebase symbols.
        """
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_function = embedding_generator.embeddings if embedding_generator else None
        
        self.db = Chroma(
            persist_directory=db_path,
            collection_name=collection_name,
            embedding_function=self.embedding_function
        )
        logger.info(f"Sid Chroma VectorStore initialized at: {db_path}, Collection: {collection_name}")

    def add_documents(
        self, 
        chunks: List[Dict[str, Any]],
        embeddings: Optional[List[List[float]]] = None
    ) -> bool:
        """
        Add AST code chunks with rich code metadata to ChromaDB.
        """
        if not chunks:
            logger.warning("No code chunks provided")
            return False
            
        if embeddings and len(chunks) != len(embeddings):
            logger.error(f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings")
            return False

        try:
            texts = []
            metadatas = []
            ids = []

            for chunk in chunks:
                texts.append(chunk["text"])
                ids.append(str(uuid.uuid4()))

                file_path = chunk.get("file_path", chunk.get("source_file", "unknown"))
                metadata = {
                    "source_file": file_path,
                    "file_path": file_path,
                    "language": chunk.get("language", "unknown"),
                    "code_type": chunk.get("code_type", "code_block"),
                    "name": chunk.get("name", "unknown"),
                    "start_line": int(chunk.get("start_line", 1)),
                    "end_line": int(chunk.get("end_line", 1)),
                    "docstring": str(chunk.get("docstring", ""))[:250],
                    "content_hash": chunk.get("content_hash", ""),
                    "chunk_size": int(chunk.get("chunk_size", len(chunk["text"]))),
                    "created_at": chunk.get("created_at", datetime.now().isoformat())
                }
                metadatas.append(metadata)

            if embeddings:
                self.db.add_texts(
                    texts=texts,
                    metadatas=metadatas,
                    ids=ids,
                    embeddings=embeddings
                )
            else:
                self.db.add_texts(
                    texts=texts,
                    metadatas=metadatas,
                    ids=ids
                )

            logger.info(f"Indexed {len(chunks)} code chunks in ChromaDB")
            return True

        except Exception as e:
            logger.error(f"Error adding code chunks to vector store: {e}")
            return False

    def search(
        self, 
        query_embedding: List[float], 
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Search for similar code chunks using precomputed query embedding.
        """
        try:
            results = self.db.similarity_search_with_score_by_vector(
                embedding=query_embedding,
                k=top_k,
                filter=filter_dict
            )

            documents = []
            metadatas = []
            distances = []

            for doc, score in results:
                documents.append(doc.page_content)
                metadatas.append(doc.metadata)
                distances.append(score)

            return {
                "documents": documents,
                "metadatas": metadatas,
                "distances": distances,
                "count": len(documents)
            }

        except Exception as e:
            logger.error(f"Error searching code vector store: {e}")
            return {"documents": [], "metadatas": [], "distances": [], "count": 0}

    def delete_by_source(self, source_file: str) -> bool:
        """
        Delete all indexed code chunks for a specific file.
        """
        try:
            results = self.db.get(where={"source_file": source_file})
            if not results or not results.get("ids"):
                return False

            self.db.delete(ids=results["ids"])
            logger.info(f"Deleted {len(results['ids'])} chunks for {source_file}")
            return True
        except Exception as e:
            logger.error(f"Error deleting chunks for {source_file}: {e}")
            return False

    def list_sources(self) -> List[str]:
        """
        Get sorted list of all unique file paths in the codebase index.
        """
        try:
            results = self.db.get()
            if not results or not results.get("metadatas"):
                return []

            sources = set()
            for meta in results["metadatas"]:
                if meta and "source_file" in meta:
                    sources.add(meta["source_file"])

            return sorted(list(sources))
        except Exception as e:
            logger.error(f"Error listing sources: {e}")
            return []

    def get_stats(self) -> Dict[str, Any]:
        """
        Returns codebase statistics (chunks, files, languages).
        """
        try:
            total_chunks = self.db._collection.count()
            results = self.db.get()
            
            sources = set()
            languages = set()
            symbols = set()

            if results and results.get("metadatas"):
                for meta in results["metadatas"]:
                    if meta:
                        if "source_file" in meta:
                            sources.add(meta["source_file"])
                        if "language" in meta:
                            languages.add(meta["language"])
                        if "name" in meta:
                            symbols.add(meta["name"])

            return {
                "total_chunks": total_chunks,
                "total_files": len(sources),
                "files": sorted(list(sources)),
                "languages": sorted(list(languages)),
                "total_symbols": len(symbols),
                "collection_name": self.collection_name
            }
        except Exception as e:
            logger.error(f"Error getting codebase stats: {e}")
            return {}

    def reset(self) -> bool:
        """
        Completely resets and clears the codebase vector store.
        """
        try:
            self.db.delete_collection()
            self.db = Chroma(
                persist_directory=self.db_path,
                collection_name=self.collection_name,
                embedding_function=self.embedding_function
            )
            logger.info("ChromaDB codebase collection reset successfully")
            return True
        except Exception as e:
            logger.error(f"Error resetting database: {e}")
            return False