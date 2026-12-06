from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Optional, List, Dict, Generator
import time
import logging

logger = logging.getLogger(__name__)


class LLMHandler:
    """
    Handles interactions with Groq LLM using LangChain LCEL for 
    developer codebase RAG queries, code analysis, and refactoring assistance.
    """

    def __init__(
        self, 
        api_key: str, 
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.2
    ):
        """
        Initialize the LLM handler for developer codebase queries.
        Lower temperature (0.2) is preferred for code accuracy and factual grounding.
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

        # Developer-focused system prompt for 'Sid'
        self.prompt_template = ChatPromptTemplate.from_template(
            """You are "Sid", an expert developer copilot and local codebase RAG intelligence engine.
Your purpose is to help developers understand, navigate, refactor, and query their codebase with extreme precision.

CODEBASE CONTEXT:
----------------------------------------
{context}
----------------------------------------

DEVELOPER QUESTION: {question}

INSTRUCTIONS & RULES:
1. Grounding & Code References:
   - Base your answer strictly on the provided codebase context above.
   - When referencing classes, functions, or files, cite the exact file path and line numbers when available (e.g. `path/to/file.py:L12-L34`).
   - If the provided context does not contain enough information to answer definitively, state:
     "I could not locate this implementation in the currently indexed codebase snippets. Please ensure the relevant files are synced."

2. Developer Answering Style:
   - Provide direct, concise, and technically accurate explanations.
   - Focus on architecture, call chains, dependencies, and implementation details.
   - Use markdown syntax highlighting for code snippets, types, and terminal commands.
   - Avoid generic small talk and fluff; get straight to the code and solution.

3. Suggestions & Diffs:
   - When suggesting code changes, provide clear diffs or complete replacement functions.
   - Ensure suggested code matches the style, patterns, and conventions observed in the context.

Answer the developer's question:"""
        )

        # Construct LCEL chain
        self.chain = self.prompt_template | self.model | StrOutputParser()
        logger.info(f"Sid LLMHandler initialized with model: {model_name}, temp: {temperature}")

    def generate_response(
        self, 
        prompt: str, 
        max_tokens: int = 1500,
        retry_count: int = 3
    ) -> Optional[str]:
        """Generate response directly without context template."""
        if not prompt or not prompt.strip():
            return None

        for attempt in range(retry_count):
            try:
                response = self.model.invoke(prompt)
                if response and response.content:
                    return str(response.content).strip()
            except Exception as e:
                logger.error(f"Attempt {attempt + 1}/{retry_count} failed: {e}")
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)

        return None

    def generate_rag_response(
        self,
        query: str,
        context_chunks: List[str]
    ) -> Optional[str]:
        """Generate a contextual response for a codebase query."""
        if not context_chunks:
            return "No relevant code snippets were found in the codebase index for this query."

        context_text = "\n\n".join(context_chunks)
        try:
            response = self.chain.invoke({
                "context": context_text,
                "question": query
            })
            return response.strip()
        except Exception as e:
            logger.error(f"Error generating RAG response via LCEL: {e}")
            return None

    def generate_rag_response_stream(
        self,
        query: str,
        context_chunks: List[str]
    ) -> Generator[str, None, None]:
        """Stream code explanation tokens in real-time."""
        if not context_chunks:
            yield "No relevant code snippets found in the codebase index for this query."
            return

        context_text = "\n\n".join(context_chunks)
        try:
            for chunk in self.chain.stream({
                "context": context_text,
                "question": query
            }):
                yield chunk
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            yield f"Error during generation: {e}"