from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re

from app.core.config import Settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.models.domain_models import (
    DocumentOperationResult,
    DocumentRecord,
    DocumentVersionRecord,
    IngestResult,
    SourceType,
)
from app.repositories.document_registry_repository import DocumentRegistryRepository
from app.repositories.qdrant_repository import QdrantRepository
from app.services.ingestion_service import IngestionService
from app.services.language_service import KAZAKH_CHARS, LanguageService
from app.utils.file_parsers import parse_document

SOURCE_TYPES = {"law", "faq", "policy", "manual", "press_release"}


class DocumentManagementService:
    def __init__(
        self,
        settings: Settings,
        registry_repository: DocumentRegistryRepository,
        ingestion_service: IngestionService,
        qdrant_repository: QdrantRepository,
    ):
        self.settings = settings
        self.registry_repository = registry_repository
        self.ingestion_service = ingestion_service
        self.qdrant_repository = qdrant_repository

    def ingest_upload(
        self,
        file_path: Path,
        original_file_name: str,
        title: str | None = None,
        source_type: str | None = None,
    ) -> DocumentOperationResult:
        safe_name = Path(original_file_name).name
        if not safe_name:
            raise BadRequestError("Файл атауы жарамсыз.")

        text, _ = parse_document(file_path)
        checksum = sha256(text.encode("utf-8")).hexdigest()
        document_id = IngestionService._build_document_id(safe_name)
        normalized_source_type = self._normalize_source_type(source_type, safe_name, text)
        normalized_title = self._normalize_title(title, safe_name, text)
        language = self._detect_document_language(text)
        uploaded_at = self._now()

        self.registry_repository.mark_uploaded(
            document_id=document_id,
            document_version=checksum,
            title=normalized_title,
            source_type=normalized_source_type,
            language=language,
            file_name=safe_name,
            checksum=checksum,
            uploaded_at=uploaded_at,
        )

        try:
            ingest_result = self.ingestion_service.ingest_file(file_path)
            indexed_at = self._now()
            version_record = self.registry_repository.get_version(document_id, checksum)
            chunk_count = version_record.chunk_count if ingest_result.status == "duplicate_skipped" and version_record else ingest_result.chunks_indexed
            self.registry_repository.mark_indexed(
                document_id=document_id,
                document_version=checksum,
                chunk_count=chunk_count,
                indexed_at=indexed_at,
            )
            self.registry_repository.set_active_version(
                document_id=document_id,
                document_version=checksum,
            )
            self._persist_source_file(file_path=file_path, safe_name=safe_name)
        except Exception as exc:
            error_detail = getattr(exc, "detail", str(exc))
            self.registry_repository.mark_failed(
                document_id=document_id,
                document_version=checksum,
                failed_reason=error_detail,
            )
            raise

        document = self.get_document(document_id)
        version = self._get_version_or_raise(document_id, checksum)
        return DocumentOperationResult(ingest=ingest_result, document=document, version=version)

    def list_documents(self) -> list[DocumentRecord]:
        return self.registry_repository.list_documents()

    def get_document(self, document_id: str) -> DocumentRecord:
        document = self.registry_repository.get_document(document_id)
        if document is None:
            raise NotFoundError("Құжат табылмады.")
        return document

    def get_document_versions(self, document_id: str) -> list[DocumentVersionRecord]:
        self.get_document(document_id)
        return self.registry_repository.list_versions(document_id)

    def delete_document(self, document_id: str) -> DocumentRecord:
        document = self.get_document(document_id)
        if document.status != "deleted":
            self.qdrant_repository.delete_by_document_id(document_id)
            file_path = self.settings.documents_dir / document.file_name
            file_path.unlink(missing_ok=True)
            self.registry_repository.mark_deleted(document_id=document_id, deleted_at=self._now())
        return self.get_document(document_id)

    def reindex_document(self, document_id: str) -> DocumentOperationResult:
        document = self.get_document(document_id)
        if document.status == "deleted":
            raise BadRequestError("Өшірілген құжатты қайта индекстеу мүмкін емес.")

        source_path = self.settings.documents_dir / document.file_name
        if not source_path.exists():
            raise NotFoundError("Қайта индекстеуге арналған файл табылмады.")

        return self.ingest_upload(
            file_path=source_path,
            original_file_name=document.file_name,
            title=document.title,
            source_type=document.source_type,
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _normalize_title(title: str | None, safe_name: str, text: str) -> str:
        if title and title.strip():
            return title.strip()

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        skip_patterns = (
            re.compile(r"^[ivxlcdmіўx]+\s+бөлім", re.IGNORECASE),
            re.compile(r"^\d+\s*-\s*бап", re.IGNORECASE),
            re.compile(r"^\d+\.", re.IGNORECASE),
        )
        for line in lines:
            if any(pattern.search(line) for pattern in skip_patterns):
                continue
            return line[:200]
        return Path(safe_name).stem.replace("_", " ").replace("-", " ").strip() or safe_name

    def _normalize_source_type(self, source_type: str | None, safe_name: str, text: str) -> SourceType:
        if source_type is not None:
            normalized = source_type.strip().lower()
            if normalized not in SOURCE_TYPES:
                raise BadRequestError("source_type жарамсыз.")
            return normalized  # type: ignore[return-value]

        filename = safe_name.lower()
        sample = text[:4000].lower()

        if any(marker in filename or marker in sample for marker in ("faq", "жиі қойылатын сұрақ")):
            return "faq"
        if any(marker in filename or marker in sample for marker in ("press", "баспасөз", "press_release")):
            return "press_release"
        if any(marker in filename or marker in sample for marker in ("policy", "саясат")):
            return "policy"
        if any(marker in filename or marker in sample for marker in ("manual", "guide", "нұсқаулық")):
            return "manual"
        if any(marker in filename or marker in sample for marker in ("constitution", "конституц", "заң", "law")):
            return "law"
        if re.search(r"\d+\s*-\s*бап", sample):
            return "law"
        return "manual"

    @staticmethod
    def _detect_document_language(text: str) -> str:
        sample = text[:5000]
        detected = LanguageService.detect_language(sample)
        if detected in {"kk", "kz"}:
            return "kk"
        if any(char in KAZAKH_CHARS for char in sample):
            return "kk"
        if detected == "unknown":
            return "kk"
        return detected

    def _persist_source_file(self, file_path: Path, safe_name: str) -> None:
        target_path = self.settings.documents_dir / safe_name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if file_path.resolve() == target_path.resolve():
            return
        file_path.replace(target_path)

    def _get_version_or_raise(self, document_id: str, document_version: str) -> DocumentVersionRecord:
        version = self.registry_repository.get_version(document_id, document_version)
        if version is None:
            raise NotFoundError("Құжат нұсқасы табылмады.")
        return version
