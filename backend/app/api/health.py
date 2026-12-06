from fastapi import APIRouter
from app.models.response import HealthResponse

router = APIRouter(tags=["Health"])

vector_store = None


def set_vector_store(store):
    """Set the vector store instance."""
    global vector_store
    vector_store = store


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Check system health and return codebase indexing statistics.
    """
    try:
        if not vector_store:
            return HealthResponse(
                status="error",
                database_connected=False,
                total_files=0,
                total_chunks=0,
                languages=[],
                files=[]
            )

        stats = vector_store.get_stats()

        return HealthResponse(
            status="healthy",
            database_connected=True,
            total_files=stats.get("total_files", 0),
            total_chunks=stats.get("total_chunks", 0),
            languages=stats.get("languages", []),
            files=stats.get("files", [])
        )

    except Exception:
        return HealthResponse(
            status="error",
            database_connected=False,
            total_files=0,
            total_chunks=0,
            languages=[],
            files=[]
        )