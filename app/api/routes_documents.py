import time

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.api.dependencies import get_document_management_service, get_settings
from app.api.upload_utils import cleanup_temp_upload, save_upload_temporarily
from app.core.logging import get_logger, log_event
from app.models.api_models import (
    DocumentDetailResponse,
    DocumentSummaryResponse,
    DocumentVersionResponse,
)
from app.models.domain_models import DocumentRecord, DocumentVersionRecord
from app.services.document_management_service import DocumentManagementService

router = APIRouter(tags=["documents"])
logger = get_logger(__name__)


@router.post("/documents/ingest", response_model=DocumentDetailResponse)
async def ingest_document_managed(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    source_type: str | None = Form(default=None),
    settings=Depends(get_settings),
    document_management_service: DocumentManagementService = Depends(get_document_management_service),
) -> DocumentDetailResponse:
    safe_name, file_bytes, temp_dir, temp_path = await save_upload_temporarily(
        request_id=request.state.request_id,
        file=file,
        documents_dir=settings.documents_dir,
    )

    log_event(
        logger,
        "info",
        "document_ingest_started",
        source_name=safe_name,
        document_size=len(file_bytes),
    )
    started = time.perf_counter()
    try:
        operation = document_management_service.ingest_upload(
            file_path=temp_path,
            original_file_name=safe_name,
            title=title,
            source_type=source_type,
        )
    except Exception:
        cleanup_temp_upload(temp_path=temp_path, temp_dir=temp_dir)
        raise

    cleanup_temp_upload(temp_path=temp_path, temp_dir=temp_dir)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    log_event(
        logger,
        "info",
        "document_ingest_completed",
        source_name=safe_name,
        document_id=operation.document.document_id,
        document_version=operation.version.document_version,
        response_latency_ms=latency_ms,
    )
    return _build_detail_response(
        document=operation.document,
        versions=document_management_service.get_document_versions(operation.document.document_id),
    )


@router.get("/documents", response_model=list[DocumentSummaryResponse])
def list_documents(
    document_management_service: DocumentManagementService = Depends(get_document_management_service),
) -> list[DocumentSummaryResponse]:
    return [_build_summary_response(document) for document in document_management_service.list_documents()]


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: str,
    document_management_service: DocumentManagementService = Depends(get_document_management_service),
) -> DocumentDetailResponse:
    return _build_detail_response(
        document=document_management_service.get_document(document_id),
        versions=document_management_service.get_document_versions(document_id),
    )


@router.delete("/documents/{document_id}", response_model=DocumentDetailResponse)
def delete_document(
    document_id: str,
    document_management_service: DocumentManagementService = Depends(get_document_management_service),
) -> DocumentDetailResponse:
    document = document_management_service.delete_document(document_id)
    return _build_detail_response(
        document=document,
        versions=document_management_service.get_document_versions(document_id),
    )


@router.post("/documents/{document_id}/reindex", response_model=DocumentDetailResponse)
def reindex_document(
    document_id: str,
    document_management_service: DocumentManagementService = Depends(get_document_management_service),
) -> DocumentDetailResponse:
    operation = document_management_service.reindex_document(document_id)
    return _build_detail_response(
        document=operation.document,
        versions=document_management_service.get_document_versions(document_id),
    )


def _build_detail_response(
    document: DocumentRecord,
    versions: list[DocumentVersionRecord],
) -> DocumentDetailResponse:
    return DocumentDetailResponse(
        **_build_summary_response(document).model_dump(),
        versions=[DocumentVersionResponse(**version.model_dump()) for version in versions],
    )


def _build_summary_response(document: DocumentRecord) -> DocumentSummaryResponse:
    return DocumentSummaryResponse(**document.model_dump())
