from pydantic import BaseModel, Field
from typing import Optional


class CodeQueryRequest(BaseModel):
    """Request model for querying the codebase."""
    query: str = Field(..., min_length=1, description="Developer question about the codebase")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of code chunks to retrieve")
    file_filter: Optional[str] = Field(None, description="Optional path to filter code context to a single file")
    language: Optional[str] = Field(None, description="Optional programming language filter")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "How is authentication handled in this repository?",
                "top_k": 5
            }
        }


class SyncRequest(BaseModel):
    """Request model for synchronizing a local codebase directory."""
    path: str = Field(".", description="Path to the repository/directory to synchronize")
    force_reindex: bool = Field(False, description="Whether to bypass hash check and force reindexing")

    class Config:
        json_schema_extra = {
            "example": {
                "path": ".",
                "force_reindex": False
            }
        }