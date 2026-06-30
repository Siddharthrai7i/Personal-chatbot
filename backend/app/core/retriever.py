from typing import List, Dict, Optional, Generator
import json
import logging
from app.core.vector_store import VectorStore
from app.core.embeddings import EmbeddingGenerator
from app.core.llm_handler import LLMHandler

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant information and generates responses
    Combines VectorStore, Embeddings, and LLM
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        embedding_generator: EmbeddingGenerator,
        llm_handler: LLMHandler,
        top_k: int = 5
    ):
        """
        Initialize the retriever
        
        Args:
            vector_store: ChromaDB vector store
            embedding_generator: Embedding generator
            llm_handler: LLM handler for generating responses
            top_k: Number of chunks to retrieve
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.llm_handler = llm_handler
        self.top_k = top_k
        
        logger.info(f"Retriever initialized. Top-K: {top_k}")
    
    def retrieve_and_generate(
        self, 
        query: str,
        top_k: Optional[int] = None
    ) -> Dict:
        """
        Main RAG pipeline: Retrieve relevant chunks and generate answer
        
        Args:
            query: User's question
            top_k: Override default top_k if provided
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        if not query or not query.strip():
            return {
                'success': False,
                'answer': None,
                'error': 'Empty query provided',
                'sources': [],
                'chunks_used': 0
            }
        
        top_k = top_k or self.top_k
        
        logger.info(f"Processing query: {query}")
        
        # Step 1: Generate query embedding
        logger.info("Step 1: Generating query embedding...")
        query_embedding = self.embedding_generator.generate_query_embedding(query)
        
        if not query_embedding:
            return {
                'success': False,
                'answer': None,
                'error': 'Failed to generate query embedding',
                'sources': [],
                'chunks_used': 0
            }
        
        logger.info("Query embedding generated successfully")
        
        # Step 2: Search vector database
        logger.info(f"Step 2: Searching database (top-{top_k})...")
        search_results = self.vector_store.search(query_embedding, top_k=top_k)
        
        if search_results['count'] == 0:
            return {
                'success': True,
                'answer': "I don't have any information to answer that question. Please make sure you've uploaded relevant documents.",
                'sources': [],
                'chunks_used': 0
            }
        
        logger.info(f"Found {search_results['count']} relevant chunks")
        
        # Step 3: Extract chunks and metadata
        logger.info("Step 3: Extracting context...")
        chunks = search_results['documents']
        metadatas = search_results['metadatas']
        distances = search_results['distances']
        
        # Prepare sources information
        sources = []
        for i, (chunk, metadata, distance) in enumerate(zip(chunks, metadatas, distances)):
            sources.append({
                'chunk_text': chunk[:100] + "..." if len(chunk) > 100 else chunk,
                'source_file': metadata.get('source_file', 'unknown'),
                'chunk_index': metadata.get('chunk_index', 0),
                'similarity_score': 1 - distance  # Convert distance to similarity
            })
        
        logger.info(f"Extracted {len(chunks)} chunks")
        
        # Step 4: Generate response using LLM
        logger.info("Step 4: Generating response...")
        answer = self.llm_handler.generate_rag_response(
            query=query,
            context_chunks=chunks
        )
        
        if not answer:
            return {
                'success': False,
                'answer': None,
                'error': 'Failed to generate response',
                'sources': sources,
                'chunks_used': len(chunks)
            }
        
        logger.info("Response generated successfully")
        
        return {
            'success': True,
            'answer': answer,
            'sources': sources,
            'chunks_used': len(chunks),
            'error': None
        }

    def retrieve_and_generate_stream(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> Generator:
        """
        Streaming RAG pipeline: Retrieve chunks and stream the LLM response as SSE events.
        
        Yields:
            SSE-formatted strings: 'data: <token>\n\n' for each chunk,
            then 'data: {"sources": [...]}\n\n' and finally 'data: [DONE]\n\n'
        """
        if not query or not query.strip():
            yield f'data: {json.dumps({"error": "Empty query provided"})}\n\n'
            yield 'data: [DONE]\n\n'
            return
        
        top_k = top_k or self.top_k
        
        # Step 1: Generate query embedding
        query_embedding = self.embedding_generator.generate_query_embedding(query)
        
        if not query_embedding:
            yield f'data: {json.dumps({"error": "Failed to generate query embedding"})}\n\n'
            yield 'data: [DONE]\n\n'
            return
        
        # Step 2: Search vector database
        search_results = self.vector_store.search(query_embedding, top_k=top_k)
        
        if search_results['count'] == 0:
            yield 'data: I don\'t have any information to answer that question. Please make sure you\'ve uploaded relevant documents.\n\n'
            yield 'data: [DONE]\n\n'
            return
        
        # Step 3: Extract chunks and metadata
        chunks = search_results['documents']
        metadatas = search_results['metadatas']
        distances = search_results['distances']
        
        sources = []
        for i, (chunk, metadata, distance) in enumerate(zip(chunks, metadatas, distances)):
            sources.append({
                'chunk_text': chunk[:100] + "..." if len(chunk) > 100 else chunk,
                'source_file': metadata.get('source_file', 'unknown'),
                'chunk_index': metadata.get('chunk_index', 0),
                'similarity_score': round(1 - distance, 4)
            })
        
        # Step 4: Stream LLM response
        for text_chunk in self.llm_handler.generate_rag_response_stream(
            query=query,
            context_chunks=chunks
        ):
            yield f'data: {text_chunk}\n\n'
        
        # Send sources as a JSON event at the end
        yield f'data: {json.dumps({"sources": sources, "chunks_used": len(chunks)})}\n\n'
        yield 'data: [DONE]\n\n'

    def retrieve_only(
        self, 
        query: str,
        top_k: Optional[int] = None
    ) -> Dict:
        """
        Only retrieve relevant chunks without generating response
        
        Args:
            query: User's question
            top_k: Override default top_k
            
        Returns:
            Dictionary with retrieved chunks
        """
        top_k = top_k or self.top_k
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_query_embedding(query)
        
        if not query_embedding:
            return {
                'success': False,
                'chunks': [],
                'error': 'Failed to generate query embedding'
            }
        
        # Search
        search_results = self.vector_store.search(query_embedding, top_k=top_k)
        
        return {
            'success': True,
            'chunks': search_results['documents'],
            'metadatas': search_results['metadatas'],
            'distances': search_results['distances'],
            'count': search_results['count']
        }

