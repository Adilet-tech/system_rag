from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
import uuid

from app.core.config import Settings
from app.core.exceptions import EmptyDocumentError
from app.core.logging import get_logger, log_event
from app.models.domain_models import IngestResult, LeafChunk, ParentChunk, ParsedParentUnit
from app.repositories.qdrant_repository import QdrantRepository
from app.services.embedding_service import EmbeddingService
from app.services.legal_structure_parser import LegalStructureParser
from app.utils.file_parsers import parse_document

logger = get_logger(__name__)


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        repository: QdrantRepository,
        parser: LegalStructureParser | None = None,
    ):
        self.settings = settings
        self.embedding_service = embedding_service
        self.repository = repository
        self.parser = parser or LegalStructureParser()

    def ingest_file(self, path: Path) -> IngestResult:
        text, content_type = parse_document(path)
        if not text.strip():
            raise EmptyDocumentError("Құжат бос немесе мәтін оқылмады.")

        source_name = path.name
        document_id = self._build_document_id(source_name)
        document_version = sha256(text.encode("utf-8")).hexdigest()

        if self.repository.has_active_document_version(document_id, document_version):
            return IngestResult(
                status="duplicate_skipped",
                source=source_name,
                document_id=document_id,
                document_version=document_version,
                chunks_indexed=0,
            )

        parsed_document = self.parser.parse(text)
        if not parsed_document.parent_units:
            raise EmptyDocumentError("Құжат бос немесе мәтін оқылмады.")

        timestamp = datetime.now(timezone.utc).isoformat()
        content_hash = sha256(text.encode("utf-8")).hexdigest()
        parent_chunks, leaf_chunks = self._build_chunk_models(
            parsed_units=parsed_document.parent_units,
            document_id=document_id,
            document_version=document_version,
            source_name=source_name,
            content_type=content_type,
            content_hash=content_hash,
            ingested_at=timestamp,
        )

        leaf_vectors = self.embedding_service.embed_texts([chunk.text for chunk in leaf_chunks])
        parent_vectors = self._build_parent_vectors(parent_chunks=parent_chunks, leaf_vectors=leaf_vectors)

        self.repository.deactivate_document(document_id)
        self.repository.upsert_chunks(
            parent_chunks=parent_chunks,
            parent_vectors=parent_vectors,
            leaf_chunks=leaf_chunks,
            leaf_vectors=leaf_vectors,
        )
        log_event(
            logger,
            "info",
            "document_indexed",
            source_name=source_name,
            document_id=document_id,
            document_version=document_version,
            number_of_parent_chunks=len(parent_chunks),
            number_of_leaf_chunks=len(leaf_chunks),
        )

        return IngestResult(
            status="indexed",
            source=source_name,
            document_id=document_id,
            document_version=document_version,
            chunks_indexed=len(parent_chunks) + len(leaf_chunks),
        )

    @staticmethod
    def _build_document_id(filename: str) -> str:
        stem = Path(filename).stem.strip().lower()
        normalized = re.sub(r"[^a-z0-9а-яәіңғүұқөһ_-]+", "-", stem)
        normalized = normalized.strip("-")
        return normalized or "document"

    @staticmethod
    def _build_point_id(document_id: str, document_version: str, position_key: str) -> str:
        raw_id = f"{document_id}:{document_version}:{position_key}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))

    def _build_chunk_models(
        self,
        parsed_units: list[ParsedParentUnit],
        document_id: str,
        document_version: str,
        source_name: str,
        content_type: str,
        content_hash: str,
        ingested_at: str,
    ) -> tuple[list[ParentChunk], list[LeafChunk]]:
        parent_chunks: list[ParentChunk] = []
        leaf_chunks: list[LeafChunk] = []

        for parent_unit in parsed_units:
            parent_id = self._build_point_id(
                document_id=document_id,
                document_version=document_version,
                position_key=f"parent:{parent_unit.position_key}",
            )
            parent_chunks.append(
                ParentChunk(
                    point_id=parent_id,
                    parent_article_id=parent_id,
                    document_id=document_id,
                    document_version=document_version,
                    source_name=source_name,
                    content_type=content_type,
                    section_title=parent_unit.section_title,
                    article_number=parent_unit.article_number,
                    text=parent_unit.text,
                    content_hash=content_hash,
                    ingested_at=ingested_at,
                    is_active=True,
                )
            )

            for leaf_unit in parent_unit.leaf_units:
                leaf_chunks.append(
                    LeafChunk(
                        point_id=self._build_point_id(
                            document_id=document_id,
                            document_version=document_version,
                            position_key=f"leaf:{leaf_unit.position_key}",
                        ),
                        parent_article_id=parent_id,
                        document_id=document_id,
                        document_version=document_version,
                        source_name=source_name,
                        content_type=content_type,
                        section_title=parent_unit.section_title,
                        article_number=leaf_unit.article_number,
                        clause_number=leaf_unit.clause_number,
                        subclause_number=leaf_unit.subclause_number,
                        text=leaf_unit.text,
                        content_hash=content_hash,
                        ingested_at=ingested_at,
                        is_active=True,
                    )
                )

        return parent_chunks, leaf_chunks

    @staticmethod
    def _build_parent_vectors(
        parent_chunks: list[ParentChunk],
        leaf_vectors: list[list[float]],
    ) -> list[list[float]]:
        if not parent_chunks:
            return []
        if not leaf_vectors:
            raise EmptyDocumentError("Құжаттан индекстеуге жарамды тармақтар табылмады.")

        # Parent vectors are zero-filled on purpose. Stage 2 never runs semantic search against
        # the parent collection; parents are fetched only via metadata/id lookups for context
        # assembly. Vector dimensionality is derived from the first successful leaf embedding so
        # parent points always stay schema-compatible with the active embedding model.
        vector_size = len(leaf_vectors[0])
        return [[0.0] * vector_size for _ in parent_chunks]
