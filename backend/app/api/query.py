from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.models.request import CodeQueryRequest
from app.models.response import CodeQueryResponse, CodeSourceInfo

router = APIRouter(tags=["Query"])

retriever = None


def set_retriever(ret):
    """Set the retriever instance."""
    global retriever
    retriever = ret


@router.post("/query", response_model=CodeQueryResponse)
async def query_codebase(request: CodeQueryRequest):
    """
    Query the codebase with a technical question.
    Returns generated answer with exact file and line number citations.
    """
    if not retriever:
        raise HTTPException(status_code=500, detail="Retriever not initialized")

    try:
        result = retriever.retrieve_and_generate(
            query=request.query,
            top_k=request.top_k,
            file_filter=request.file_filter
        )

        sources = [CodeSourceInfo(**source) for source in result.get("sources", [])]

        return CodeQueryResponse(
            success=result["success"],
            answer=result.get("answer"),
            sources=sources,
            chunks_used=result.get("chunks_used", 0),
            error=result.get("error")
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query/stream")
async def query_codebase_stream(request: CodeQueryRequest):
    """
    Query the codebase with real-time streaming response (Server-Sent Events).
    Tokens are sent as 'data: <token>\n\n' events, followed by source metadata JSON
    and 'data: [DONE]\n\n'.
    """
    if not retriever:
        raise HTTPException(status_code=500, detail="Retriever not initialized")

    return StreamingResponse(
        retriever.retrieve_and_generate_stream(
            query=request.query,
            top_k=request.top_k,
            file_filter=request.file_filter
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )
