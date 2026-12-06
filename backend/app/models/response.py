from pydantic import BaseModel
from typing import List, Optional, Dict, Any


class CodeSourceInfo(BaseModel):
    """Information about an AST or code chunk source."""
    file_path: str
    name: str
    code_type: str
    start_line: int
    end_line: int
    language: str
    code_snippet: str
    similarity_score: Optional[float] = 1.0


class CodeQueryResponse(BaseModel):
    """Response model for codebase query endpoint."""
    success: bool
    answer: Optional[str] = None
    sources: List[CodeSourceInfo] = []
    chunks_used: int = 0
    error: Optional[str] = None


class SyncResponse(BaseModel):
    """Response model for codebase synchronization endpoint."""
    success: bool
    message: str
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    files_deleted: int = 0
    chunks_created: int = 0
    languages: List[str] = []
    duration_seconds: float = 0.0
    error: Optional[str] = None


class CodebaseStatsResponse(BaseModel):
    """Statistics about the indexed codebase in ChromaDB."""
    total_files: int
    total_chunks: int
    total_symbols: int = 0
    languages: List[str] = []
    files: List[str] = []
    collection_name: str


class HealthResponse(BaseModel):
    """System health and codebase index status."""
    status: str
    database_connected: bool
    total_files: int
    total_chunks: int
    languages: List[str] = []
    files: List[str] = []


class ErrorResponse(BaseModel):
    """Generic error response model."""
    success: bool = False
    error: str
    detail: Optional[str] = None