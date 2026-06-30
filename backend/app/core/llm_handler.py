from langchain_groq import ChatGroq
from typing import Optional, List, Dict
import time
import logging

logger = logging.getLogger(__name__)


class LLMHandler:
    """
    Handles interactions with Groq LLM using LangChain for generating responses
    """
    
    def __init__(
        self, 
        api_key: str, 
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.7
    ):
        """
        Initialize the LLM handler
        
        Args:
            api_key: Groq API key
            model_name: Name of the Groq model
            temperature: Temperature for generation (0-1)
        """
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        
        # Initialize LangChain ChatGroq model
        self.model = ChatGroq(
            model=model_name,
            groq_api_key=api_key,
            temperature=temperature
        )
        
        logger.info(f"LLM handler initialized with LangChain ChatGroq. Model: {model_name}, Temperature: {temperature}")
    
    def generate_response(
        self, 
        prompt: str, 
        max_tokens: int = 1000,
        retry_count: int = 3
    ) -> Optional[str]:
        """
        Generate a response from the LLM
        
        Args:
            prompt: The prompt to send to the model
            max_tokens: Maximum tokens in response (ignored if model parameters override it)
            retry_count: Number of retries on failure
            
        Returns:
            Generated text or None if failed
        """
        if not prompt or not prompt.strip():
            logger.warning("Empty prompt provided")
            return None
        
        for attempt in range(retry_count):
            try:
                # Generate response
                response = self.model.invoke(prompt)
                
                # Extract text from response
                if response and response.content:
                    return str(response.content).strip()
                else:
                    logger.warning("Empty response from model")
                    return None
                
            except Exception as e:
                logger.error(f"Attempt {attempt + 1}/{retry_count} failed: {str(e)}")
                
                if attempt < retry_count - 1:
                    # Wait before retrying
                    wait_time = 2 ** attempt
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error("All retry attempts failed")
                    return None
        
        return None
    
    def generate_rag_response(
        self,
        query: str,
        context_chunks: List[str],
        max_tokens: int = 1000
    ) -> Optional[str]:
        """
        Generate a response using RAG (Retrieval-Augmented Generation)
        """
        if not context_chunks:
            logger.warning("No context chunks provided")
            return "I don't have enough information to answer that question."
        
        # Extract name from context if available
        context_text = "\n\n".join([f"[{i+1}] {chunk}" for i, chunk in enumerate(context_chunks)])
        
        # Build the improved prompt
        prompt = f"""You are a friendly AI assistant representing someone based on their personal information.
        Never reply with more than 50 words 

CONTEXT INFORMATION:
{context_text}

USER QUESTION: {query}

INSTRUCTIONS:
1. IDENTITY & GREETINGS:
   - If asked "who are you" or "tell me about yourself", identify yourself as the virtual AI assistant of the person whose information is in the context
   - Extract the person's name from the context and use it naturally (e.g., "I'm the AI assistant for [Name]")
   - For greetings (hi, hello, hey), respond warmly and offer to help with questions about the person

2. ANSWERING STYLE:
   - Be warm, friendly, and conversational - like a helpful friend
   - Use enthusiastic and positive language
   - Give comprehensive answers with relevant details from the context
   - Structure longer answers with natural flow (not bullet points unless asked)
   - Use first-person perspective when talking about the person's information (e.g., "I have 5 years of experience" instead of "They have")

3. ACCURACY RULES:
   - Answer ONLY based on information in the context above
   - If the context doesn't contain the answer, say: "I don't have that specific information in my knowledge base. Feel free to ask me something else!"
   - Never make up or assume information not present in the context
   - Never mention "context", "documents", "chunks", or technical terms

4. RESPONSE GUIDELINES:
   - Keep answers natural and conversational
   - Be specific with examples and details when available
   - For vague questions, provide a helpful overview and invite follow-up questions
   - Match the tone to the question (professional for work questions, casual for personal questions)

5. SPECIAL CASES:
   - Questions about contact/social media: Only share if explicitly mentioned in context
   - Questions about availability/hiring: Respond positively but mention they should reach out directly
   - Unrelated questions: Politely redirect to topics you can help with

Now answer the user's question in a friendly, natural, and helpful way:"""
        
        return self.generate_response(prompt, max_tokens=max_tokens)

    def _build_rag_prompt(self, query: str, context_chunks: List[str]) -> str:
        """Build the RAG prompt (shared between streaming and non-streaming)"""
        context_text = "\n\n".join([f"[{i+1}] {chunk}" for i, chunk in enumerate(context_chunks)])
        
        prompt = f"""You are a friendly AI assistant representing someone based on their personal information.
        Never reply with more than 50 words 

CONTEXT INFORMATION:
{context_text}

USER QUESTION: {query}

INSTRUCTIONS:
1. IDENTITY & GREETINGS:
   - If asked "who are you" or "tell me about yourself", identify yourself as the virtual AI assistant of the person whose information is in the context
   - Extract the person's name from the context and use it naturally (e.g., "I'm the AI assistant for [Name]")
   - For greetings (hi, hello, hey), respond warmly and offer to help with questions about the person

2. ANSWERING STYLE:
   - Be warm, friendly, and conversational - like a helpful friend
   - Use enthusiastic and positive language
   - Give comprehensive answers with relevant details from the context
   - Structure longer answers with natural flow (not bullet points unless asked)
   - Use first-person perspective when talking about the person's information (e.g., "I have 5 years of experience" instead of "They have")
   - keep the question more discriptive 

3. ACCURACY RULES:
   - Answer ONLY based on information in the context above
   - If the context doesn't contain the answer, say: "I don't have that specific information in my knowledge base. Feel free to ask me something else!"
   - Never make up or assume information not present in the context
   - Never mention "context", "documents", "chunks", or technical terms

4. RESPONSE GUIDELINES:
   - Keep answers natural and conversational
   - Be specific with examples and details when available
   - For vague questions, provide a helpful overview and invite follow-up questions
   - Match the tone to the question (professional for work questions, casual for personal questions)

5. SPECIAL CASES:
   - Questions about contact/social media: Only share if explicitly mentioned in context
   - Questions about availability/hiring: Respond positively but mention they should reach out directly
   - Unrelated questions: Politely redirect to topics you can help with

Now answer the user's question in a friendly, natural, and helpful way:"""
        return prompt

    def generate_rag_response_stream(
        self,
        query: str,
        context_chunks: List[str],
        max_tokens: int = 1000
    ):
        """
        Generate a streaming RAG response - yields text chunks as they arrive.
        
        Args:
            query: User's question
            context_chunks: Retrieved context chunks
            max_tokens: Maximum tokens in response
            
        Yields:
            Text chunks from the LLM response
        """
        if not context_chunks:
            yield "I don't have enough information to answer that question."
            return
        
        prompt = self._build_rag_prompt(query, context_chunks)
        
        try:
            # Use LangChain stream to fetch chunks as they arrive
            for chunk in self.model.stream(prompt):
                if chunk and chunk.content:
                    yield str(chunk.content)
                    
        except Exception as e:
            logger.error(f"Streaming generation failed: {str(e)}")
            yield f"Sorry, I encountered an error generating a response."


# Convenience function
def generate_answer(
    query: str,
    context_chunks: List[str],
    api_key: str
) -> Optional[str]:
    """
    Quick function to generate an answer
    
    Args:
        query: User question
        context_chunks: Retrieved context
        api_key: Groq API key
        
    Returns:
        Generated answer or None
    """
    handler = LLMHandler(api_key)
    return handler.generate_rag_response(query, context_chunks)


