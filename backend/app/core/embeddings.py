import google.generativeai as genai
from typing import List, Optional
import time
import logging

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates embeddings using Google's Gemini API
    """
    
    def __init__(self, api_key: str, model_name: str = "models/gemini-embedding-001"):
        """
        Initialize the embedding generator
        
        Args:
            api_key: Google API key
            model_name: Name of the embedding model
        """
        self.api_key = api_key
        self.model_name = model_name
        
        # Configure Google API
        genai.configure(api_key=api_key)
        
        logger.info(f"Embedding generator initialized. Model: {model_name}")
    
    def generate_embedding(self, text: str, retry_count: int = 3) -> Optional[List[float]]:
        """
        Generate embedding for a single text
        
        Args:
            text: Text to embed
            retry_count: Number of retries on failure
            
        Returns:
            Embedding vector or None if failed
        """
        if not text or not text.strip():
            logger.warning("Empty text provided")
            return None
        
        for attempt in range(retry_count):
            try:
                # Generate embedding
                result = genai.embed_content(
                    model=self.model_name,
                    content=text,
                    task_type="retrieval_document"
                )
                
                embedding = result['embedding']
                
                # Verify embedding dimensions
                if len(embedding) != 3072:
                    logger.warning(f"Unexpected embedding dimension: {len(embedding)}")
                
                return embedding
                
            except Exception as e:
                logger.error(f"Attempt {attempt + 1}/{retry_count} failed: {str(e)}")
                
                if attempt < retry_count - 1:
                    # Wait before retrying (exponential backoff)
                    wait_time = 2 ** attempt
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error("All retry attempts failed")
                    return None
        
        return None
    
    def generate_embeddings_batch(
        self, 
        texts: List[str], 
        show_progress: bool = True
    ) -> List[Optional[List[float]]]:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress
            
        Returns:
            List of embedding vectors (None for failed ones)
        """
        embeddings = []
        total = len(texts)
        
        logger.info(f"Generating embeddings for {total} texts...")
        
        for idx, text in enumerate(texts, 1):
            if show_progress and idx % 5 == 0:
                logger.info(f"Progress: {idx}/{total}")
            
            embedding = self.generate_embedding(text)
            embeddings.append(embedding)
            
            # Small delay to avoid rate limiting
            if idx < total:
                time.sleep(0.1)
        
        successful = sum(1 for e in embeddings if e is not None)
        logger.info(f"Generated {successful}/{total} embeddings successfully")
        
        return embeddings
    
    def generate_query_embedding(self, query: str) -> Optional[List[float]]:
        """
        Generate embedding for a query (optimized for search)
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector or None
        """
        if not query or not query.strip():
            logger.warning("Empty query provided")
            return None
        
        try:
            result = genai.embed_content(
                model=self.model_name,
                content=query,
                task_type="retrieval_query"  # Optimized for queries
            )
            
            return result['embedding']
            
        except Exception as e:
            logger.error(f"Error generating query embedding: {str(e)}")
            return None


# Convenience functions
def create_embedding(text: str, api_key: str) -> Optional[List[float]]:
    """
    Quick function to create a single embedding
    
    Args:
        text: Text to embed
        api_key: Google API key
        
    Returns:
        Embedding vector or None
    """
    generator = EmbeddingGenerator(api_key)
    return generator.generate_embedding(text)

