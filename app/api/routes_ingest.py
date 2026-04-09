import time

from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.api.dependencies import get_document_management_service, get_settings
from app.api.upload_utils import cleanup_temp_upload, save_upload_temporarily
from app.core.logging import get_logger, log_event
from app.models.api_models import IngestResponse
from app.services.document_management_service import DocumentManagementService

router = APIRouter(tags=["ingest"])
logger = get_logger(__name__)


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    settings=Depends(get_settings),
    document_management_service: DocumentManagementService = Depends(get_document_management_service),
) -> IngestResponse:
    safe_name, file_bytes, temp_dir, temp_path = await save_upload_temporarily(
        request_id=request.state.request_id,
        file=file,
        documents_dir=settings.documents_dir,
    )

    log_event(
        logger,
        "info",
        "ingest_started",
        source_name=safe_name,
        document_size=len(file_bytes),
    )
    started = time.perf_counter()
    try:
        operation = document_management_service.ingest_upload(
            file_path=temp_path,
            original_file_name=safe_name,
        )
    except Exception:
        cleanup_temp_upload(temp_path=temp_path, temp_dir=temp_dir)
        raise

    cleanup_temp_upload(temp_path=temp_path, temp_dir=temp_dir)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    log_event(
        logger,
        "info",
        "ingest_completed",
        source_name=safe_name,
        document_size=len(file_bytes),
        number_of_chunks=operation.ingest.chunks_indexed,
        document_id=operation.ingest.document_id,
        document_version=operation.ingest.document_version,
        response_latency_ms=latency_ms,
    )

    return IngestResponse(
        status=operation.ingest.status,
        source=operation.ingest.source,
        document_id=operation.ingest.document_id,
        document_version=operation.ingest.document_version,
        chunks_indexed=operation.ingest.chunks_indexed,
        request_id=request.state.request_id,
    )
