import logging
from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from app.models.request import SyncRequest
from app.models.response import SyncResponse, CodebaseStatsResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/codebase", tags=["Codebase"])

synchronizer = None
vector_store = None


def set_dependencies(sync_engine, store):
    """Set synchronizer and vector store instances."""
    global synchronizer, vector_store
    synchronizer = sync_engine
    vector_store = store


@router.post("/sync", response_model=SyncResponse)
async def sync_codebase(request: SyncRequest):
    """
    Synchronizes a local codebase directory with ChromaDB:
    - Scans files while respecting .gitignore and default ignore sets.
    - Uses AST parsing for Python and structural chunking for other languages.
    - Embeds and stores chunks with rich code metadata.
    - Skips unmodified files via content hashing.
    """
    if not synchronizer:
        raise HTTPException(status_code=500, detail="Codebase synchronizer not initialized")

    try:
        result = synchronizer.sync(
            codebase_path=request.path,
            force_reindex=request.force_reindex
        )
        return SyncResponse(**result)
    except Exception as e:
        logger.error(f"Sync error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", response_model=CodebaseStatsResponse)
async def get_codebase_stats():
    """Returns statistics about indexed files, code symbols, and chunks."""
    if not vector_store:
        raise HTTPException(status_code=500, detail="Vector store not initialized")

    try:
        stats = vector_store.get_stats()
        return CodebaseStatsResponse(
            total_files=stats.get("total_files", 0),
            total_chunks=stats.get("total_chunks", 0),
            total_symbols=stats.get("total_symbols", 0),
            languages=stats.get("languages", []),
            files=stats.get("files", []),
            collection_name=stats.get("collection_name", "sid_codebase")
        )
    except Exception as e:
        logger.error(f"Error fetching stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/files")
async def list_indexed_files():
    """Lists all files currently indexed in the codebase vector store."""
    if not vector_store:
        raise HTTPException(status_code=500, detail="Vector store not initialized")

    try:
        files = vector_store.list_sources()
        return {
            "success": True,
            "total_files": len(files),
            "files": files
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/files/{file_path:path}")
async def delete_file_from_index(file_path: str):
    """Deletes an indexed file and all its AST chunks from ChromaDB."""
    if not vector_store:
        raise HTTPException(status_code=500, detail="Vector store not initialized")

    try:
        success = vector_store.delete_by_source(file_path)
        if synchronizer and file_path in synchronizer.manifest:
            del synchronizer.manifest[file_path]
            synchronizer._save_manifest()

        if success:
            return {"success": True, "message": f"Purged '{file_path}' from codebase index"}
        else:
            return {"success": False, "message": f"File '{file_path}' not found in index"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/reset")
async def reset_codebase_database():
    """Wipes the entire codebase vector collection and manifest."""
    if not vector_store:
        raise HTTPException(status_code=500, detail="Vector store not initialized")

    try:
        vector_store.reset()
        if synchronizer:
            synchronizer.manifest = {}
            synchronizer._save_manifest()

        return {
            "success": True,
            "message": "Codebase index and sync manifest reset successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
