from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.api.dependencies import get_embedding_service, get_llm_service, get_qdrant_repository
from app.models.api_models import HealthResponse, ReadyResponse
from app.repositories.qdrant_repository import QdrantRepository
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", request_id=request.state.request_id)


@router.get("/health/ready", response_model=ReadyResponse)
async def readiness(
    request: Request,
    llm_service: LLMService = Depends(get_llm_service),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    repository: QdrantRepository = Depends(get_qdrant_repository),
):
    qdrant_ready = repository.is_ready()
    ollama_ready = llm_service.is_ready() and embedding_service.is_ready()
    status = "ok" if qdrant_ready and ollama_ready else "not_ready"
    payload = ReadyResponse(
        status=status,
        qdrant=qdrant_ready,
        ollama=ollama_ready,
        request_id=request.state.request_id,
    )

    if status == "ok":
        return payload

    return JSONResponse(status_code=503, content=payload.model_dump())
