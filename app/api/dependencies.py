from functools import lru_cache

from app.core.config import Settings, get_settings
from app.repositories.document_registry_repository import DocumentRegistryRepository
from app.repositories.qdrant_repository import QdrantRepository
from app.services.document_management_service import DocumentManagementService
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import IngestionService
from app.services.query_analysis_service import QueryAnalysisService
from app.services.language_service import LanguageService
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService


@lru_cache
def get_language_service() -> LanguageService:
    return LanguageService(settings=get_settings())


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService(settings=get_settings())


@lru_cache
def get_llm_service() -> LLMService:
    return LLMService(settings=get_settings())


@lru_cache
def get_qdrant_repository() -> QdrantRepository:
    return QdrantRepository(settings=get_settings())


@lru_cache
def get_document_registry_repository() -> DocumentRegistryRepository:
    return DocumentRegistryRepository(settings=get_settings())


@lru_cache
def get_query_analysis_service() -> QueryAnalysisService:
    return QueryAnalysisService()


@lru_cache
def get_retrieval_service() -> RetrievalService:
    return RetrievalService(
        settings=get_settings(),
        embedding_service=get_embedding_service(),
        repository=get_qdrant_repository(),
        query_analysis_service=get_query_analysis_service(),
    )


@lru_cache
def get_ingestion_service() -> IngestionService:
    return IngestionService(
        settings=get_settings(),
        embedding_service=get_embedding_service(),
        repository=get_qdrant_repository(),
    )


@lru_cache
def get_document_management_service() -> DocumentManagementService:
    return DocumentManagementService(
        settings=get_settings(),
        registry_repository=get_document_registry_repository(),
        ingestion_service=get_ingestion_service(),
        qdrant_repository=get_qdrant_repository(),
    )


__all__ = [
    "Settings",
    "get_settings",
    "get_language_service",
    "get_embedding_service",
    "get_llm_service",
    "get_qdrant_repository",
    "get_document_registry_repository",
    "get_query_analysis_service",
    "get_retrieval_service",
    "get_ingestion_service",
    "get_document_management_service",
]
